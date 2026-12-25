// Training games on the card: every lane plays a game of its own by the rules of port/datagen.h (src/datagen.rs of the
// engine), and whole games go to disk in blocks while the run goes on. The records for the trainer are made from the
// file afterwards (port/dgconvert.cpp).
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <set>
#include <unistd.h>
#include "../port/datagen.h"

struct DataRun {
    std::string out, net_path, stop_file;
    u64 seed = 1;
    u32 first = 0, games = 0, nodes = 5000;
    int rand_plies = 8;
    double seconds = 0;   // hand out no new game after this long; the running ones are finished (0: no limit)
    double halt = 0;      // end after this long without waiting for the running games, which are lost (0: never)
    std::string windows;  // "1-5,5-15": these minutes are summed up at the end
    int threads = 1;
    bool drop = false;    // for timing: everything but the writing
};

// Would datagen.rs keep this position? Not in check, the best move quiet, no mate score (as port/dgconvert.cpp).
static bool usable(const BPos& p, u32 m, int score) {
    return m && std::abs(score) < dg::MATE_SCORE && mkind(m) != 5 && promo_kind(m) < 0 && !((occ_of(p) >> mto(m)) & 1) && !in_check(p);
}
static int play_datagen(Device& dev, const Cfg& g, const DataRun& r) {
    dg::FileHead head = {{'R', 'D', 'G', 'A', 'M', 'E', 'S', '1'}, r.seed, dg::file_sum(r.net_path.c_str()), r.nodes, (u32)r.rand_plies, 2048,
                         (u32)g.tt_bits, (u32)g.cont_bits, (u32)g.corr_bits, g.soft_limit, (u32)g.soft_rule, (u32)g.tt8, 0};
    dg::GameWriter w;
    std::set<u32> had;  // games of an earlier run into the same file
    if (!r.drop) {
        dg::FileHead old;
        long good = 0;
        if (FILE* f = fopen(r.out.c_str(), "rb")) {
            fclose(f);
            if (!dg::read_games(r.out.c_str(), old, good, [&](const dg::Stored& s) { had.insert(s.index); }) || memcmp(&old, &head, sizeof head)) {
                fprintf(stderr, "%s is there and is not a file of these settings\n", r.out.c_str());
                return 1;
            }
            w.f = fopen(r.out.c_str(), "r+b");
            if (!w.f || ftruncate(fileno(w.f), good) || fseek(w.f, good, SEEK_SET)) { fprintf(stderr, "cannot go on with %s\n", r.out.c_str()); return 1; }
            fprintf(stderr, "going on after %zu games in %s\n", had.size(), r.out.c_str());
        } else {
            w.f = fopen(r.out.c_str(), "wb");
            if (!w.f || fwrite(&head, sizeof head, 1, w.f) != 1 || fflush(w.f)) { fprintf(stderr, "cannot write %s\n", r.out.c_str()); return 1; }
        }
    }
    std::vector<dg::DataGame> seats;
    std::vector<Done> done;
    u64 next = r.first;
    const u64 end = (u64)r.first + r.games;
    const auto begin = RawClock::now();
    unsigned long long nodes = 0, moves = 0, probes = 0, over = 0, finished = 0, kept_moves = 0, good = 0;
    struct Sample { double t; unsigned long long nodes, moves, good, bytes; double host, writing; };
    std::vector<Sample> samples = {{0, 0, 0, 0, 0, 0, 0}};
    double host = 0, writing = 0, flushed = 0, full_until = 0;
    int playing = 0;
    bool closing = false, halted = false;
    auto ask = [&](int lane, Job& j) {  // the game's next search; false when it is over
        dg::DataGame& s = seats[lane];
        u32 want;
        if (!s.wants(r.nodes, want)) return false;
        j.root = s.pos; j.who = 0;
        const int have = (int)s.keys.size(), n = std::min(have, RG_GAME);
        memcpy(j.keys, s.keys.data() + have - n, n * sizeof(u64));
        j.nkeys = n; j.lane = lane; j.count = s.count;
        j.spent = r.nodes > want ? r.nodes - want : 0;  // a probe starts with the rest of its nodes spent
        return true;
    };
    auto fresh = [&](int lane) {
        while (next < end && had.count((u32)next)) next++;
        if (next >= end || closing) return false;
        dg::DataGame s(r.seed, (u32)next++, r.rand_plies);
        if (lane < (int)seats.size()) seats[lane] = std::move(s);
        else seats.push_back(std::move(s));
        return true;
    };
    if (r.nodes < dg::PROBE_NODES) { fprintf(stderr, "at least %u nodes a move, as many as the probe of an opening has\n", dg::PROBE_NODES); return 2; }
    Crew crew(r.threads);
    for (int l = 0; l < dev.count && fresh(l); l++) ask(l, dev.next_jobs()[playing++]);
    dev.count = playing;
    const int seats_n = playing, passes = dev.budget;
    int queued = playing;
    std::vector<char> was_probe, goes_on, is_good;
    struct Short { BPos pos; u32 game; int ply; bool probe; };
    std::vector<Short> short_of;
    auto report = [&](const char* what) {
        const double t = seconds_since(begin);
        fprintf(stderr, "%s%.0fs: %.3f M nodes/s, %.0f searched moves/s, %llu games done (%.0f/h), %d running, %.1f MB written, host %.1f%% of the time, writing %.2f%%\n",
                what, t, nodes / t / 1e6, moves / t, finished, finished * 3600.0 / t, playing, w.bytes / 1e6, 100 * host / t, 100 * writing / t);
    };
    while (playing) {
        dev.budget = playing * 3 < seats_n ? std::max(passes, 4) : passes;
        dev.run(queued, done);
        const auto t0 = RawClock::now();
        Job* jobs = dev.next_jobs();
        const int n = (int)done.size();
        was_probe.assign(n, 0); goes_on.assign(n, 0); is_good.assign(n, 0); short_of.resize(n);
        crew.each(n, [&](int i) {  // the games share nothing: any thread may take any
            dg::DataGame& s = seats[done[i].lane];
            was_probe[i] = s.probing;
            if (done[i].overflow == 1 || done[i].overflow == 2) short_of[i] = {s.pos, s.index, s.ply(), s.probing};  // before the move is played
            is_good[i] = !s.probing && usable(s.pos, done[i].r.move, done[i].r.score);
            s.answer(done[i].r.move, done[i].r.score);
            goes_on[i] = ask(done[i].lane, jobs[i]);
        });
        queued = 0;
        for (int i = 0; i < n; i++) {
            const Done& d = done[i];
            nodes += d.r.nodes - (was_probe[i] && r.nodes > dg::PROBE_NODES ? r.nodes - dg::PROBE_NODES : 0);
            (was_probe[i] ? probes : moves)++;
            good += is_good[i];
            if (d.overflow == 1 || d.overflow == 2) {  // stopped early, as if out of nodes: the move and score of the last finished depth
                over++;
                const Short& o = short_of[i];
                fprintf(stderr, "stopped early for lack of %s: game %u ply %d%s, nodes %u, depth finished %d, score %d, move %04x, position %016llx %016llx %016llx %016llx stm %d castle %d ep %d hm %d\n",
                        d.overflow == 1 ? "depth" : "room for moves", o.game, o.ply, o.probe ? " (opening probe)" : "", d.r.nodes, d.r.depth, d.r.score, d.r.move, (unsigned long long)o.pos.q0,
                        (unsigned long long)o.pos.q1, (unsigned long long)o.pos.q2, (unsigned long long)o.pos.blk, o.pos.stm, o.pos.castle, o.pos.ep, o.pos.hm);
            }
            if (!goes_on[i]) {
                const dg::DataGame& s = seats[d.lane];
                finished++;
                kept_moves += s.scores.size();
                if (!r.drop) w.add(s);
                if (!fresh(d.lane)) { playing--; continue; }
                ask(d.lane, jobs[i]);
            }
            if (queued != i) jobs[queued] = jobs[i];
            queued++;
        }
        const double now = seconds_since(begin);
        if (playing == seats_n) full_until = now;
        if (!r.drop && (w.games >= 256 || now - flushed > 30)) {
            const auto t1 = RawClock::now();
            if (!w.flush()) { fprintf(stderr, "writing %s failed\n", r.out.c_str()); return 1; }
            writing += seconds_since(t1);
            flushed = now;
        }
        if (now >= 60.0 * samples.size()) {
            samples.push_back({now, nodes, moves, good, (unsigned long long)w.bytes, host, writing});
            const Sample &a = samples[samples.size() - 2], &b = samples.back();
            const double t = b.t - a.t;
            fprintf(stderr, "minute %zu: %.2f M nodes/s, %.0f searched moves/s, %.2f M usable positions/h (%.1f%% kept); so far %llu games done, %d running, %.1f MB written, host %.1f%%, writing %.2f%%\n",
                    samples.size() - 1, (b.nodes - a.nodes) / t / 1e6, (b.moves - a.moves) / t, (b.good - a.good) / t * 3600 / 1e6, 100.0 * (b.good - a.good) / std::max(b.moves - a.moves, 1ull),
                    finished, playing, w.bytes / 1e6, 100 * host / now, 100 * writing / now);
        }
        if (r.halt && now > r.halt) { halted = true; break; }
        if (!closing && ((r.seconds && now > r.seconds) || (!r.stop_file.empty() && !access(r.stop_file.c_str(), F_OK)))) {
            closing = true;
            fprintf(stderr, "no new games from here; finishing %d\n", playing);
        }
        host += seconds_since(t0);
    }
    if (!r.drop && (!w.flush() || fclose(w.f))) { fprintf(stderr, "writing %s failed\n", r.out.c_str()); return 1; }
    if (halted) fprintf(stderr, "ended after %.0f s as asked: %d games were still running and are not in the file\n", r.halt, playing);
    report("done, ");
    for (size_t at = 0; at < r.windows.size();) {
        size_t end = r.windows.find(',', at);
        if (end == std::string::npos) end = r.windows.size();
        size_t from = 0, to = 0;
        if (sscanf(r.windows.substr(at, end - at).c_str(), "%zu-%zu", &from, &to) == 2 && from < to && to < samples.size()) {
            const Sample &a = samples[from], &b = samples[to];
            const double t = b.t - a.t;
            printf("MINUTES %zu to %zu: %.2f M nodes/s, %.0f searched moves/s, %llu of %llu moves usable (%.2f%%), %.2f M usable positions an hour, host %.1f%%, writing %.3f%%\n", from, to, (b.nodes - a.nodes) / t / 1e6,
                   (b.moves - a.moves) / t, b.good - a.good, b.moves - a.moves, 100.0 * (b.good - a.good) / std::max(b.moves - a.moves, 1ull), (b.good - a.good) / t * 3600 / 1e6, 100 * (b.host - a.host) / t, 100 * (b.writing - a.writing) / t);
        } else printf("MINUTES %s: not reached\n", r.windows.substr(at, end - at).c_str());
        at = end + 1;
    }
    {
        const double t = seconds_since(begin);
        printf("ALL %.0f s: %llu searched moves of finished and running games, %llu usable (%.2f%%), %.2f M usable positions an hour\n", t, moves, good, 100.0 * good / std::max(moves, 1ull), good / t * 3600 / 1e6);
    }
    printf("DATAGEN seed %llu games %u..%llu nodes %u lanes %d: %llu games finished, %llu searched moves, %llu probes, %.1f moves a game, %llu bytes (%.2f a move), "
           "%llu overflows; every lane busy for the first %.0fs\n", (unsigned long long)r.seed, r.first, (unsigned long long)next, r.nodes, seats_n, finished, moves, probes,
           (double)kept_moves / std::max(finished, 1ull), w.bytes, (double)w.bytes / std::max(kept_moves, 1ull), over, full_until);
    return 0;  // searches that stopped early are reported above; the file is sound
}
