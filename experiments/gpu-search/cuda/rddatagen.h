// Training games on the card: every lane plays a game of its own by the rules of port/datagen.h (src/datagen.rs of the
// engine), and whole games go to disk in blocks while the run goes on. The records for the trainer are made from the
// file afterwards (port/dgconvert.cpp).
#pragma once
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
    bool drop = false;    // for timing: everything but the writing
};

static int play_datagen(Device& dev, const Cfg& g, const DataRun& r) {
    dg::FileHead head = {{'R', 'D', 'G', 'A', 'M', 'E', 'S', '1'}, r.seed, dg::file_sum(r.net_path.c_str()), r.nodes, (u32)r.rand_plies, 2048,
                         (u32)g.tt_bits, (u32)g.cont_bits, (u32)g.corr_bits, {0, 0, 0, 0}};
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
    std::vector<Job> jobs;
    std::vector<Done> done;
    u64 next = r.first;
    const u64 end = (u64)r.first + r.games;
    const auto begin = std::chrono::steady_clock::now();
    unsigned long long nodes = 0, moves = 0, probes = 0, over = 0, finished = 0, kept_moves = 0;
    double host = 0, writing = 0, told = 0, flushed = 0, full_until = 0;
    int playing = 0;
    bool closing = false;
    auto ask = [&](int lane) {  // the game's next search; false when it is over
        dg::DataGame& s = seats[lane];
        u32 want;
        if (!s.wants(r.nodes, want)) return false;
        Job j;
        j.root = s.pos;
        const int have = (int)s.keys.size(), n = std::min(have, RG_GAME);
        for (int i = 0; i < n; i++) j.keys[i] = s.keys[have - n + i];
        j.nkeys = n; j.lane = lane; j.count = s.count;
        j.spent = r.nodes > want ? r.nodes - want : 0;  // a probe starts with the rest of its nodes spent
        jobs.push_back(j);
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
    for (int l = 0; l < dev.count && fresh(l); l++) { ask(l); playing++; }
    dev.count = playing;
    const int seats_n = playing, passes = dev.budget;
    auto report = [&](const char* what) {
        const double t = seconds_since(begin);
        fprintf(stderr, "%s%.0fs: %.3f M nodes/s, %.0f searched moves/s, %llu games done (%.0f/h), %d running, %.1f MB written, host %.1f%% of the time, writing %.2f%%\n",
                what, t, nodes / t / 1e6, moves / t, finished, finished * 3600.0 / t, playing, w.bytes / 1e6, 100 * host / t, 100 * writing / t);
    };
    while (playing) {
        dev.budget = playing * 3 < seats_n ? std::max(passes, 4) : passes;
        dev.run(jobs, done);
        const auto t0 = std::chrono::steady_clock::now();
        jobs.clear();
        for (const Done& d : done) {
            dg::DataGame& s = seats[d.lane];
            const bool probe = s.probing;
            const u32 spent = probe && r.nodes > dg::PROBE_NODES ? r.nodes - dg::PROBE_NODES : 0;
            nodes += d.r.nodes - spent;
            (probe ? probes : moves)++;
            over += d.overflow == 1 || d.overflow == 2;
            s.answer(d.r.move, d.r.score);
            if (ask(d.lane)) continue;
            finished++;
            kept_moves += s.scores.size();
            if (!r.drop) w.add(s);
            if (fresh(d.lane)) ask(d.lane);
            else playing--;
        }
        const double now = seconds_since(begin);
        if (playing == seats_n) full_until = now;
        if (!r.drop && (w.games >= 256 || now - flushed > 30)) {
            const auto t1 = std::chrono::steady_clock::now();
            if (!w.flush()) { fprintf(stderr, "writing %s failed\n", r.out.c_str()); return 1; }
            writing += seconds_since(t1);
            flushed = now;
        }
        if (now - told > 60) { told = now; report(""); }
        if (!closing && ((r.seconds && now > r.seconds) || (!r.stop_file.empty() && !access(r.stop_file.c_str(), F_OK)))) {
            closing = true;
            fprintf(stderr, "no new games from here; finishing %d\n", playing);
        }
        host += seconds_since(t0);
    }
    if (!r.drop && (!w.flush() || fclose(w.f))) { fprintf(stderr, "writing %s failed\n", r.out.c_str()); return 1; }
    report("done, ");
    printf("DATAGEN seed %llu games %u..%llu nodes %u lanes %d: %llu games finished, %llu searched moves, %llu probes, %.1f moves a game, %llu bytes (%.2f a move), "
           "%llu overflows; every lane busy for the first %.0fs\n", (unsigned long long)r.seed, r.first, (unsigned long long)next, r.nodes, seats_n, finished, moves, probes,
           (double)kept_moves / std::max(finished, 1ull), w.bytes, (double)w.bytes / std::max(kept_moves, 1ull), over, full_until);
    return over != 0;
}
