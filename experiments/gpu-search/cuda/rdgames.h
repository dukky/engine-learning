// Self-play for rdsearch.cu: every lane plays its own game, so no lane waits for another's move.
#pragma once

#include "../port/packed.h"
struct LaneGame {
    Game game;
    std::vector<u64> keys;  // Rustduck's keys of the positions before the current one
    int index;
    rg::BPos now;  // game.pos as the search has it
    LaneGame(const Pos& p, int index) : game(p), index(index), now(packed(p)) { game.adjudicate = true; }
};

// Games to go on with, for timings of the mix that whole games have (short runs from openings are 7-9% faster): `count`
// positions drawn evenly from all plies of the games in a dump, each with its history. The tables start empty.
static std::vector<LaneGame> resumed(const std::string& path, const std::vector<Pos>& starts, int count) {
    std::vector<LaneGame> out;
    FILE* f = fopen(path.c_str(), "rb");
    std::vector<std::vector<SearchResult>> traces;
    std::vector<std::pair<int, int>> at;  // every ply of every game
    u32 head[2];
    while (f && fread(head, sizeof head, 1, f) == 1) {
        std::vector<SearchResult> t(head[1]);
        if (fread(t.data(), sizeof(SearchResult), t.size(), f) != t.size()) break;
        for (int i = 0; i < (int)t.size(); i++) at.push_back({(int)traces.size(), i});
        traces.push_back(t);
    }
    if (f) fclose(f);
    if (at.empty()) { fprintf(stderr, "no games in %s\n", path.c_str()); exit(1); }
    std::vector<std::vector<int>> wanted(at.size());
    u64 seed = 1;
    for (int l = 0; l < count; l++) wanted[mix64(seed++) % at.size()].push_back(l);
    out.assign(count, LaneGame(starts[0], 0));
    LaneGame s(starts[0], 0);
    for (size_t i = 0; i < at.size(); i++) {
        if (!at[i].second) s = LaneGame(starts[at[i].first % starts.size()], 0);
        s.game.prepare(300);
        for (int l : wanted[i]) out[l] = s;
        s.keys.push_back(s.now.key);
        s.game.play(traces[at[i].first][at[i].second]);
        s.now = packed(s.game.pos);
    }
    return out;
}

static int play_games(Device& dev, const std::string& starts_path, const std::string& dump, int limit, double seconds, u32 nodes,
                      const std::string& resume = "", int threads = 1, double warm = 0) {  // warm: seconds before the timing begins
    auto starts = read_starts(starts_path.c_str());
    if (starts.empty()) { fprintf(stderr, "--ref or --starts is needed\n"); return 1; }
    std::vector<LaneGame> games;
    std::vector<Game> finished_games(limit ? limit : 0, Game(starts[0]));
    int next = 0;
    size_t finished = 0, playing = 0;
    unsigned long long total = 0, plies = 0, over = 0;
    int max_fp = 0, max_arena = 0;
    auto write_job = [&](int lane, Job& j) {
        const LaneGame& s = games[lane];
        j.root = s.now;
        const int have = (int)s.keys.size(), n = std::min(have, RG_GAME);
        memcpy(j.keys, s.keys.data() + have - n, n * sizeof(u64));
        j.nkeys = n; j.lane = lane; j.count = have + 1; j.who = 0; j.spent = 0;
    };
    // The lane's game goes on, or a new one takes its place; false when there is none left.
    auto submit = [&](int lane, Job& j) {
        for (;;) {
            LaneGame& s = games[lane];
            s.game.prepare(300);
            if (s.game.outcome == Playing) { write_job(lane, j); return true; }
            finished++;
            if (limit) finished_games[s.index] = s.game;
            if (limit && next >= limit) { playing--; return false; }
            s = LaneGame(starts[next % starts.size()], next);
            next++;
        }
    };
    if (limit) dev.count = std::min(dev.count, limit);
    if (!resume.empty()) games = resumed(resume, starts, dev.count);
    else for (int l = 0; l < dev.count; l++, next++) games.emplace_back(starts[next % starts.size()], next);
    playing = dev.count;
    Crew crew(threads);
    int queued = 0;
    for (int l = 0; l < dev.count; l++) queued += submit(l, dev.next_jobs()[queued]);
    std::vector<Done> done;
    std::vector<int> ended;
    std::vector<char> goes_on;
    auto begin = RawClock::now();
    double host = 0, t_each = 0;
    unsigned long long before = 0, served = 0, launched = 0;  // of the time that does not count
    while (playing && (!seconds || seconds_since(begin) < seconds)) {
        if (warm && seconds_since(begin) >= warm) {
            before = total + dev.open_nodes(); served = dev.served; launched = dev.launched;
            warm = host = t_each = 0; plies = 0;
            begin = RawClock::now();
        }
        dev.run(queued, done);
        auto t = RawClock::now();
        Job* jobs = dev.next_jobs();
        const int n = (int)done.size();
        goes_on.assign(n, 0);
        // Job i answers result i. The games share nothing, so it does not matter which thread takes which.
        crew.each(n, [&](int i) {
            const Done& d = done[i];
            LaneGame& s = games[d.lane];
            s.keys.push_back(s.now.key);
            s.game.play({unpacked(s.game.pos, d.r.move), d.r.score, d.r.nodes, d.r.depth});
            s.now = packed(s.game.pos);
            s.game.prepare(300);
            if (s.game.outcome == Playing) { write_job(d.lane, jobs[i]); goes_on[i] = 1; }
        });
        t_each += seconds_since(t);
        ended.clear();
        for (int i = 0; i < n; i++) {
            const Done& d = done[i];
            over += d.overflow == 1 || d.overflow == 2;
            max_fp = std::max(max_fp, d.max_fp); max_arena = std::max(max_arena, d.max_arena);
            total += d.r.nodes;
            plies++;
            if (!goes_on[i]) ended.push_back(i);
        }
        queued = n;
        for (int i : ended) goes_on[i] = submit(done[i].lane, jobs[i]);  // new games are dealt out one after another
        for (size_t k = ended.size(); k--;)  // from the last: what stands behind a gap goes on
            if (!goes_on[ended[k]]) { if (ended[k] != --queued) jobs[ended[k]] = jobs[queued]; }
        host += seconds_since(t);
    }
    total += dev.open_nodes() - before;  // waits for all that is queued
    double took = seconds_since(begin);
    printf("RESULT lanes=%d nodes=%u seconds=%.1f plies=%llu mnps=%.3f plies_s=%.1f games_done=%zu evals_node=%.2f fill=%.2f host=%.0f%% "
           "overflows=%llu frames=%d arena=%d\n", dev.count, nodes, took, plies, total / took / 1e6, total / took / nodes, finished,
           (double)(dev.served - served) / std::max(total, 1ull), (double)(dev.served - served) / (dev.launched - launched) / dev.count, 100 * host / took, over, max_fp, max_arena);
    printf("HOST threads=%d of the time: games %.1f%% (%.1f%% in the shared loop, %.2f us a move), orders to the card %.1f%%, results %.1f%%, waiting for the card %.1f%%",
           threads, 100 * host / took, 100 * t_each / took, 1e6 * host / std::max(plies, 1ull), 100 * dev.t_launch / took, 100 * dev.t_fetch / took, 100 * dev.t_wait / took);
    if (dev.gaps) printf("; the card stood still between chunks for %.2f%% of the time, %.1f ms a chunk", 100 * dev.card_idle / (dev.card_idle + dev.card_busy), 1e3 * dev.card_busy / std::max(dev.waited - 1, 1u));
    printf("\n");
    if (limit && !dump.empty()) write_games(dump.c_str(), finished_games);
    return 0;
}

// A against B: `pairs` openings, each played with both colours, every player with its own lane (and state) in a game.
static int play_match(Device& a, Device& b, const std::string& starts_path, int pairs, int skip) {
    auto starts = read_starts(starts_path.c_str());
    if ((int)starts.size() < pairs + skip || !pairs) { fprintf(stderr, "--games PAIRS and enough --starts are needed\n"); return 1; }
    struct Seat { Game game; std::vector<u64> keys; int index; int moves[2]; };
    std::vector<Seat> seats;
    std::vector<double> score(pairs * 2, -1);
    std::vector<Job> jobs[2];
    int next = 0, playing = 0;
    unsigned long long nodes[2] = {0, 0}, over = 0, plies = 0, depth[2] = {0, 0}, count[2] = {0, 0};
    auto fresh = [&](int index) {  // even: A is White
        Seat s{Game(starts[skip + index / 2]), {}, index, {0, 0}};
        s.game.adjudicate = true;
        return s;
    };
    auto submit = [&](int lane) {
        for (;;) {
            Seat& s = seats[lane];
            s.game.prepare(300);
            if (s.game.outcome == Playing) {
                int player = s.game.pos.stm ^ (s.index & 1);
                Job j;
                j.root = packed(s.game.pos);
                int have = (int)s.keys.size(), n = std::min(have, RG_GAME);
                for (int i = 0; i < n; i++) j.keys[i] = s.keys[have - n + i];
                j.nkeys = n; j.lane = lane; j.count = ++s.moves[player];
                jobs[player].push_back(j);
                return;
            }
            Outcome o = s.game.outcome;
            if (o != Illegal) score[s.index] = o == WhiteWin ? !(s.index & 1) : o == BlackWin ? s.index & 1 : 0.5;
            if (next >= pairs * 2) { playing--; return; }
            s = fresh(next++);
        }
    };
    int seats_n = std::min({a.count, b.count, pairs * 2});
    for (int l = 0; l < seats_n; l++) seats.push_back(fresh(next++));
    a.count = b.count = playing = seats_n;
    for (int l = 0; l < seats_n; l++) submit(l);
    auto begin = RawClock::now();
    std::vector<Done> done[2];
    const int passes = a.budget;
    while (playing) {
        // with few games left it is their own pace that counts, not the card's: more passes a launch
        a.budget = b.budget = playing * 3 < seats_n ? std::max(passes, 4) : passes;
        for (int side = 0; side < 2; side++) {
            (side ? b : a).run(jobs[side], done[side]);
            jobs[side].clear();
        }
        for (int side = 0; side < 2; side++)
            for (const Done& d : done[side]) {
                Seat& s = seats[d.lane];
                s.keys.push_back(packed(s.game.pos).key);
                s.game.play({unpacked(s.game.pos, d.r.move), d.r.score, d.r.nodes, d.r.depth});
                over += d.overflow == 1 || d.overflow == 2;
                nodes[side] += d.r.nodes; depth[side] += d.r.depth; count[side]++;
                plies++;
                submit(d.lane);
            }
    }
    double sum = 0, squares = 0;
    int n = 0, five[5] = {0, 0, 0, 0, 0};  // pairs by A's points: 0, 1/2, 1, 3/2, 2
    for (int i = 0; i < pairs; i++)
        if (score[2 * i] >= 0 && score[2 * i + 1] >= 0) { five[(int)(2 * (score[2 * i] + score[2 * i + 1]))]++; double s = (score[2 * i] + score[2 * i + 1]) / 2; sum += s; squares += s * s; n++; }
    auto elo = [](double s) { s = std::min(std::max(s, 0.002), 0.998); return -400 * std::log10(1 / s - 1); };
    double mean = sum / n, err = 1.96 * std::sqrt(std::max(squares / n - mean * mean, 0.0) / std::max(n - 1, 1));
    printf("MATCH A scores %.4f over %d pairs, Elo %+.2f (95%% %+.2f to %+.2f); depth %.2f v %.2f, %.0f plies a game, %llu overflows, %.0fs, pairs %d %d %d %d %d\n", mean, n,
           elo(mean), elo(mean - err), elo(mean + err), (double)depth[0] / count[0], (double)depth[1] / count[1], (double)plies / (2 * pairs), over,
           seconds_since(begin), five[0], five[1], five[2], five[3], five[4]);
    return 0;
}
#ifdef RG_DUEL
// The same match with every lane at work: the two players of a game share its lane, each with tables of its own.
static int play_duel(Device& dev, const std::string& starts_path, int pairs, int skip) {
    auto starts = read_starts(starts_path.c_str());
    if ((int)starts.size() < pairs + skip || !pairs) { fprintf(stderr, "--games PAIRS and enough --starts are needed\n"); return 1; }
    struct Seat { Game game; std::vector<u64> keys; int index; int moves[2]; };
    std::vector<Seat> seats;
    std::vector<double> score(pairs * 2, -1);
    std::vector<Job> jobs;
    int next = 0, playing = 0;
    unsigned long long over = 0, plies = 0, depth[2] = {0, 0}, count[2] = {0, 0};
    auto fresh = [&](int index) {  // even: A is White
        Seat s{Game(starts[skip + index / 2]), {}, index, {0, 0}};
        s.game.adjudicate = true;
        return s;
    };
    auto submit = [&](int lane) {
        for (;;) {
            Seat& s = seats[lane];
            s.game.prepare(300);
            if (s.game.outcome == Playing) {
                int player = s.game.pos.stm ^ (s.index & 1);
                Job j;
                j.root = packed(s.game.pos);
                int have = (int)s.keys.size(), n = std::min(have, RG_GAME);
                for (int i = 0; i < n; i++) j.keys[i] = s.keys[have - n + i];
                j.nkeys = n; j.lane = lane; j.count = ++s.moves[player]; j.who = player;
                jobs.push_back(j);
                return;
            }
            Outcome o = s.game.outcome;
            if (o != Illegal) score[s.index] = o == WhiteWin ? !(s.index & 1) : o == BlackWin ? s.index & 1 : 0.5;
            if (next >= pairs * 2) { playing--; return; }
            s = fresh(next++);
        }
    };
    int seats_n = std::min(dev.count, pairs * 2);
    for (int l = 0; l < seats_n; l++) seats.push_back(fresh(next++));
    dev.count = playing = seats_n;
    for (int l = 0; l < seats_n; l++) submit(l);
    auto begin = RawClock::now();
    std::vector<Done> done;
    const int passes = dev.budget;
    double told = 0, busy = 0;
    unsigned long long total = 0;
    while (playing) {
        // with few games left it is their own pace that counts, not the card's: more passes a launch
        dev.budget = playing * 3 < seats_n ? std::max(passes, 4) : passes;
        dev.run(jobs, done);
        jobs.clear();
        for (const Done& d : done) {
            Seat& s = seats[d.lane];
            const int side = s.game.pos.stm ^ (s.index & 1);
            s.keys.push_back(packed(s.game.pos).key);
            s.game.play({unpacked(s.game.pos, d.r.move), d.r.score, d.r.nodes, d.r.depth});
            over += d.overflow == 1 || d.overflow == 2;
            total += d.r.nodes; depth[side] += d.r.depth; count[side]++;
            plies++;
            submit(d.lane);
        }
        const double now = seconds_since(begin);
        if (playing == seats_n) busy = now;
        if (now - told > 60) { told = now; fprintf(stderr, "%.0fs: %.3f M nodes/s, %d of %d games handed out, %d running\n", now, total / now / 1e6, next, pairs * 2, playing); }
    }
    printf("%.3f M nodes/s over the whole match, %d games at a time, every lane busy for the first %.0fs\n", total / seconds_since(begin) / 1e6, seats_n, busy);
    double sum = 0, squares = 0;
    int n = 0, five[5] = {0, 0, 0, 0, 0};  // pairs by A's points: 0, 1/2, 1, 3/2, 2
    for (int i = 0; i < pairs; i++)
        if (score[2 * i] >= 0 && score[2 * i + 1] >= 0) { five[(int)(2 * (score[2 * i] + score[2 * i + 1]))]++; double s = (score[2 * i] + score[2 * i + 1]) / 2; sum += s; squares += s * s; n++; }
    auto elo = [](double s) { s = std::min(std::max(s, 0.002), 0.998); return -400 * std::log10(1 / s - 1); };
    double mean = sum / n, err = 1.96 * std::sqrt(std::max(squares / n - mean * mean, 0.0) / std::max(n - 1, 1));
    printf("MATCH A scores %.4f over %d pairs, Elo %+.2f (95%% %+.2f to %+.2f); depth %.2f v %.2f, %.0f plies a game, %llu overflows, %.0fs, pairs %d %d %d %d %d\n", mean, n,
           elo(mean), elo(mean - err), elo(mean + err), (double)depth[0] / count[0], (double)depth[1] / count[1], (double)plies / (2 * pairs), over,
           seconds_since(begin), five[0], five[1], five[2], five[3], five[4]);
    return 0;
}
#endif

#if defined(RG_MATCH) && !defined(RG_DUEL)
// Many matches net against net, one after another on the same lanes: when the last games of one are running, the
// lanes that are free play the next. A game keeps its lane whoever is to move, so no lane waits for the other side,
// and only the very end of the list runs with idle lanes. Every search is the one play_match would make: the two
// players of a game keep their own tables, and a lane forgets its accumulators at every change of net.
struct MatchJob {
    std::string name, net[2];
    int pairs, skip;
    u32 nodes[2] = {0, 0};  // a move, for each player; at most the program's limit (0: that)
};
static std::vector<MatchJob> read_matches(const std::string& path) {  // up to the first line that is not whole
    std::vector<MatchJob> list;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (in.eof()) break;  // still being written
        std::istringstream w(line);
        std::string x, y;
        MatchJob m;
        if (!(w >> x >> y >> m.pairs >> m.skip >> m.net[0] >> m.net[1])) { fprintf(stderr, "bad line: %s\n", line.c_str()); break; }
        w >> m.nodes[0] >> m.nodes[1];  // may be missing
        m.name = x + " v " + y;
        list.push_back(m);
    }
    return list;
}
#ifndef GPU_EMU
struct NetStore {  // the nets on the card; `prepare` reads the next ones in the background
    struct Slot { std::string spec; int users = 0; nf::Net net; std::vector<void*> memory; };
    Device& dev;
    std::vector<Slot> slots;
    std::map<std::string, std::future<Slot>> coming;
    explicit NetStore(Device& dev) : dev(dev), slots(MAX_NETS) {}
    static Slot read(const std::string& spec) {
        Slot s;
        s.spec = spec;
        const size_t c = spec.rfind(':');
        if (c == std::string::npos) { fprintf(stderr, "a net is FILE:LAYOUT here: %s\n", spec.c_str()); exit(2); }
        ng::HostNet h(spec.substr(0, c), spec.substr(c + 1));
        s.net = nf::make_net(h, [&](const void* data, size_t bytes) {
            void* d = nullptr;
            if (cudaMalloc(&d, bytes) != cudaSuccess) { fprintf(stderr, "out of GPU memory for a net\n"); exit(1); }
            cudaMemcpy(d, data, bytes, cudaMemcpyHostToDevice);
            s.memory.push_back(d);
            return d;
        });
        return s;
    }
    int find(const std::string& spec) const { for (int i = 0; i < (int)slots.size(); i++) if (slots[i].spec == spec) return i; return -1; }
    bool room(int wanted) const { int n = 0; for (const Slot& s : slots) n += !s.users; return n >= wanted; }
    void prepare(const std::string& spec) {
        if (find(spec) < 0 && !coming.count(spec)) coming[spec] = std::async(std::launch::async, read, spec);
    }
    int take(const std::string& spec) {  // call only with room
        int i = find(spec);
        if (i < 0) {
            for (i = 0; slots[i].users; i++) {}
            for (int k = 0; k < (int)slots.size(); k++) if (slots[k].spec.empty() && !slots[k].users) { i = k; break; }
            if (!slots[i].memory.empty()) { gpu_sync(); for (void* m : slots[i].memory) cudaFree(m); }
            prepare(spec);
            slots[i] = coming[spec].get();
            coming.erase(spec);
            dev.nets.n[i] = slots[i].net;
        }
        slots[i].users++;
        return i;
    }
    void leave(int i) {
        slots[i].users--;
        int idle = 0;
        for (const Slot& s : slots) idle += !s.users && !s.spec.empty();
        if (!slots[i].users && idle > 2) {  // two are kept: a net often plays the next match too
            gpu_sync();
            for (void* m : slots[i].memory) cudaFree(m);
            slots[i] = Slot();
        }
    }
};
#endif
static std::string elo_line(const std::vector<double>& score, int pairs) {
    double sum = 0, squares = 0;
    int n = 0, five[5] = {0, 0, 0, 0, 0};  // pairs by A's points: 0, 1/2, 1, 3/2, 2
    for (int i = 0; i < pairs; i++)
        if (score[2 * i] >= 0 && score[2 * i + 1] >= 0) { five[(int)(2 * (score[2 * i] + score[2 * i + 1]))]++; double s = (score[2 * i] + score[2 * i + 1]) / 2; sum += s; squares += s * s; n++; }
    auto elo = [](double s) { s = std::min(std::max(s, 0.002), 0.998); return -400 * std::log10(1 / s - 1); };
    const double mean = sum / n, err = 1.96 * std::sqrt(std::max(squares / n - mean * mean, 0.0) / std::max(n - 1, 1));
    char line[400];
    snprintf(line, sizeof line, "A scores %.4f over %d pairs, Elo %+.2f (95%% %+.2f to %+.2f); pairs %d %d %d %d %d", mean, n,
             elo(mean), elo(mean - err), elo(mean + err), five[0], five[1], five[2], five[3], five[4]);
    return line;
}
// Of a match that was cut short: the pairs before the first one that is not finished. What has finished so far is no fair sample, as short games
// end first; the first pairs dealt are one, whatever came of them.
static std::string first_pairs(const std::vector<double>& score) {
    int n = 0;
    while (2 * n + 1 < (int)score.size() && score[2 * n] >= 0 && score[2 * n + 1] >= 0) n++;
    return n > 1 ? "the first " + std::to_string(n) + " pairs dealt: " + elo_line(score, n) : "too few pairs";
}
#ifndef GPU_EMU
// list_path, if given, is read again whenever the last match has been dealt: lines added since are played on the lanes that fall free, so a queue
// kept filled never has idle lanes. A program that finds nothing new ends when its last game does.
static int play_many(Device& dev, std::vector<MatchJob> list, const std::string& starts_path, u32 nodes, const std::string& stop_file,
                     const std::string& dump = "", int dumped = 0, const std::string& list_path = "") {  // dump: the first `dumped` games of match k go to DUMP.k, for port/tunereplay.cpp
    auto starts = read_starts(starts_path.c_str());
    for (const MatchJob& m : list)
        if ((int)starts.size() < m.pairs + m.skip || m.pairs <= 0) { fprintf(stderr, "%s: not enough openings\n", m.name.c_str()); return 1; }
        else if (m.nodes[0] > nodes || m.nodes[1] > nodes) { fprintf(stderr, "%s: more nodes than the limit of %u\n", m.name.c_str(), nodes); return 1; }
    struct Live { std::vector<double> score; int net[2] = {-1, -1}, left = 0; double begin = 0; unsigned long long plies = 0, depth[2] = {0, 0}, count[2] = {0, 0}, spent[2] = {0, 0}, over[2] = {0, 0}; FILE* dump = nullptr; };
    struct Seat { Game game; std::vector<u64> keys; int match, index; int moves[2]; };
    std::vector<Live> live(list.size());
    std::vector<Seat> seats;
    std::vector<int> free_seats;
    std::vector<Job> jobs;
    NetStore store(dev);
    size_t at = 0;    // the match whose games are being handed out
    int next = 0, playing = 0;
    unsigned long long total = 0;
    const auto begin = RawClock::now();
    double asked = 0;
    auto more = [&]() {  // new lines of the list
        if (list_path.empty() || seconds_since(begin) - asked < 5) return;
        asked = seconds_since(begin);
        const std::vector<MatchJob> now = read_matches(list_path);
        for (size_t i = list.size(); i < now.size(); i++) {
            const MatchJob& m = now[i];
            if (m.pairs <= 0 || (int)starts.size() < m.pairs + m.skip || m.nodes[0] > nodes || m.nodes[1] > nodes) { fprintf(stderr, "%s: not enough openings or too many nodes; nothing after it is read\n", m.name.c_str()); return; }
            list.push_back(m);
            printf("ADDED %s after %.0fs\n", m.name.c_str(), seconds_since(begin));
        }
        live.resize(list.size());
        fflush(stdout);
    };
    auto open = [&]() {  // gets match `at` ready, if its nets fit beside those still in use
        Live& m = live[at];
        if (m.net[0] >= 0) return true;
        if (!store.room(2)) return false;
        for (int k = 0; k < 2; k++) m.net[k] = store.take(list[at].net[k]);
        m.score.assign(list[at].pairs * 2, -1);
        m.left = list[at].pairs * 2;
        m.begin = seconds_since(begin);
        if (!dump.empty()) m.dump = fopen((dump + "." + std::to_string(at)).c_str(), "wb");
        if (at + 1 < list.size()) for (int k = 0; k < 2; k++) store.prepare(list[at + 1].net[k]);
        return true;
    };
    auto deal = [&](int lane) {  // a new game for the lane, or none for now
        while (at < list.size() && next >= list[at].pairs * 2) { at++; next = 0; }
        if (at >= list.size()) more();
        if (at >= list.size() || !open()) return false;
        Seat s{Game(starts[list[at].skip + next / 2]), {}, (int)at, next, {0, 0}};
        s.game.adjudicate = true;
        next++;
        if (lane < (int)seats.size()) seats[lane] = std::move(s);
        else seats.push_back(std::move(s));
        return true;
    };
    auto submit = [&](int lane) {  // the game's next search; false when it is over
        Seat& s = seats[lane];
        Live& m = live[s.match];
        s.game.prepare(300);
        if (s.game.outcome == Playing) {
            const int player = s.game.pos.stm ^ (s.index & 1);  // even games: A is White
            Job j;
            j.root = packed(s.game.pos);
            const int have = (int)s.keys.size(), n = std::min(have, RG_GAME);
            for (int i = 0; i < n; i++) j.keys[i] = s.keys[have - n + i];
            j.nkeys = n; j.lane = lane; j.count = ++s.moves[player];
            j.who = player | m.net[player] << 1;
            j.spent = nodes - (list[s.match].nodes[player] ? list[s.match].nodes[player] : nodes);  // starts with the rest of the limit used up
            jobs.push_back(j);
            return true;
        }
        const Outcome o = s.game.outcome;
        end_study.add(s.game, s.index & 1);
        if (o != Illegal) m.score[s.index] = o == WhiteWin ? !(s.index & 1) : o == BlackWin ? s.index & 1 : 0.5;
        if (m.dump && s.index < dumped) {
            const u32 head[4] = {(u32)(list[s.match].skip + s.index / 2), (u32)s.index & 1, (u32)s.game.trace.size(), nodes};
            fwrite(&s.game.start, sizeof(Pos), 1, m.dump); fwrite(head, sizeof head, 1, m.dump);
            for (int k = 0; k < 2; k++) fwrite(TP_DEFAULT, sizeof TP_DEFAULT, 1, m.dump);
            fwrite(s.game.trace.data(), sizeof(SearchResult), s.game.trace.size(), m.dump);
        }
        if (!--m.left) {
            if (m.dump) fclose(m.dump);
            m.dump = nullptr;
            const MatchJob& l = list[s.match];
            printf("%s nodes %u v %u: MATCH %s; depth %.2f v %.2f, average nodes %.0f v %.0f, %.0f plies a game, overflows %llu v %llu, %.0fs from first game to last\n", l.name.c_str(), l.nodes[0] ? l.nodes[0] : nodes, l.nodes[1] ? l.nodes[1] : nodes, elo_line(m.score, l.pairs).c_str(),
                   (double)m.depth[0] / m.count[0], (double)m.depth[1] / m.count[1], (double)m.spent[0] / m.count[0], (double)m.spent[1] / m.count[1], (double)m.plies / (2 * l.pairs), m.over[0], m.over[1], seconds_since(begin) - m.begin);
            fflush(stdout);
            for (int k = 0; k < 2; k++) store.leave(m.net[k]);
        }
        return false;
    };
    for (int l = 0; l < dev.count && deal(l); l++) { submit(l); playing++; }
    dev.count = std::min(dev.count, (int)seats.size() + ((int)seats.size() < dev.count && at < list.size() ? dev.count - (int)seats.size() : 0));
    for (int l = dev.count - 1; l >= (int)seats.size(); l--) free_seats.push_back(l);
    const int full = playing, passes = dev.budget;
    std::vector<Done> done;
    double busy = 0, told = 0;
    while (playing) {
        dev.budget = playing * 3 < full ? std::max(passes, 4) : passes;  // the last games: their own pace counts, not the card's
        dev.run(jobs, done);
        jobs.clear();
        for (const Done& d : done) {
            Seat& s = seats[d.lane];
            Live& m = live[s.match];
            const int player = s.game.pos.stm ^ (s.index & 1);
            s.keys.push_back(packed(s.game.pos).key);
            const u32 used = d.r.nodes - (list[s.match].nodes[player] ? nodes - list[s.match].nodes[player] : 0);
            s.game.play({unpacked(s.game.pos, d.r.move), d.r.score, used, d.r.depth});
            m.over[player] += d.overflow == 1 || d.overflow == 2;
            m.depth[player] += d.r.depth; m.count[player]++; m.plies++; m.spent[player] += used;
            total += used;
            if (submit(d.lane)) continue;
            playing--;
            free_seats.push_back(d.lane);
        }
        while (!free_seats.empty()) {
            // a lane beyond the seats made so far can only be taken in order
            const int lane = free_seats.back();
            if (lane > (int)seats.size() || !deal(lane)) break;
            free_seats.pop_back();
            submit(lane);
            playing++;
        }
        const double now = seconds_since(begin);
        if (playing == full) busy = now;
        if (now - told > 60) {
            told = now;
            fprintf(stderr, "%.0fs: %.3f M nodes/s, %d games running, match %zu of %zu\n", now, total / now / 1e6, playing, at + 1, list.size());
            if (!stop_file.empty()) if (FILE* f = fopen(stop_file.c_str(), "r")) {
                fclose(f);
                printf("stopped by %s\n", stop_file.c_str());
                for (size_t k = 0; k < list.size(); k++) if (live[k].left) printf("%s NOT FINISHED: %s\n", list[k].name.c_str(), first_pairs(live[k].score).c_str());
                end_study.print();
                return 3;
            }
        }
    }
    const double took = seconds_since(begin);
    end_study.print();
    printf("ALL %zu matches: %llu nodes in %.0fs, %.3f M nodes/s; every lane busy for the first %.0fs\n", list.size(), total, took, total / took / 1e6, busy);
    return 0;
}
#endif
#endif

// The judge of search_main.mm on the card: every position of the first `limit` games searched afresh by `dev`'s player.
static int judge(Device& dev, const std::string& starts_path, const std::string& games_path, int limit) {
    auto starts = read_starts(starts_path.c_str());
    FILE* f = fopen(games_path.c_str(), "rb");
    if (starts.empty() || !f) { fprintf(stderr, "--judge FILE needs its --starts\n"); return 1; }
    std::vector<Pos> at;       // all positions, game after game
    std::vector<int> begins;   // each game's first
    u32 head[2];
    int decisive = 0;
    while ((!limit || (int)begins.size() < limit) && fread(head, sizeof head, 1, f) == 1) {
        Pos p = starts[begins.size() % starts.size()];
        begins.push_back((int)at.size());
        at.push_back(p);
        decisive += head[0] == WhiteWin || head[0] == BlackWin;
        for (u32 i = 0; i < head[1]; i++) {
            SearchResult r;
            if (fread(&r, sizeof r, 1, f) != 1) return 1;
            Pos next;
            make_move(p, (u16)r.move, next);
            at.push_back(p = next);
        }
    }
    fclose(f);
    begins.push_back((int)at.size());
    std::vector<double> value(at.size());
    std::vector<int> owner(dev.count);
    std::vector<Job> jobs;
    std::vector<Done> done;
    size_t next = 0, finished = 0;
    unsigned long long over = 0;
    auto give = [&](int lane) {
        if (next >= at.size()) return;
        Job j;
        j.root = packed(at[next]); j.nkeys = 0; j.count = 1; j.lane = lane;
        owner[lane] = (int)next++;
        jobs.push_back(j);
    };
    dev.count = (int)std::min((size_t)dev.count, at.size());
    for (int l = 0; l < dev.count; l++) give(l);
    while (finished < at.size()) {
        dev.run(jobs, done);
        jobs.clear();
        for (const Done& d : done) {
            value[owner[d.lane]] = d.r.move ? 1 / (1 + std::pow(10.0, -d.r.score / 400.0)) : d.r.score < 0 ? 0 : 0.5;
            over += d.overflow == 1 || d.overflow == 2;
            finished++;
            give(d.lane);
        }
    }
    double blunders = 0, mistakes = 0, lost = 0, moves = 0, games = begins.size() - 1.0;
    for (size_t g = 0; g + 1 < begins.size(); g++)
        for (int i = begins[g]; i + 1 < begins[g + 1]; i++) {
            double loss = std::max(0.0, value[i] - (1 - value[i + 1]));
            blunders += loss >= 0.2; mistakes += loss >= 0.1; lost += loss; moves++;
        }
    printf("JUDGED %.0f games, %.0f moves at %u nodes: %.2f blunders and %.2f mistakes a game, %.2f blunders per 100 moves, "
           "expected score lost %.4f a move; %.1f plies a game, %.1f%% decisive, %llu overflows\n", games, moves, dev.g.node_limit, blunders / games,
           mistakes / games, 100 * blunders / moves, lost / moves, moves / games, 100.0 * decisive / games, over);
    return 0;
}
