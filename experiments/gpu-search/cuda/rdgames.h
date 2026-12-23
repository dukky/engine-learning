// Self-play for rdsearch.cu: every lane plays its own game, so no lane waits for another's move.
#pragma once

// Rustduck's reduction table: its own logarithm, in double precision.
static double series_ln(int n) {
    double x = n, result = 0.0;
    while (x >= 2.0) { x /= 2.0; result += 0.6931471805599453; }
    double y = x - 1.0, term = y;
    for (int k = 1; k < 20; ++k) {
        if (k % 2 == 1) result += term / k;
        else result -= term / k;
        term *= y;
    }
    return result;
}
static void make_reductions(u8* out) {
    for (int d = 0; d < 64; d++)
        for (int m = 0; m < 64; m++) out[d * 64 + m] = d && m ? (u8)(int)(series_ln(d) * series_ln(m) / 1.882 + 0.5) : 0;
}

// The games use chess.h's position (rules, draws, adjudication); a search gets the packed one with Rustduck's key.
static rg::BPos packed(const Pos& p) {
    rg::BPos b = {};
    for (int k = 0; k < 6; k++)
        for (int c = 0; c < 2; c++)
            for (u64 s = p.bb[k] & p.col[c]; s; s &= s - 1) rg::place(b, c, k, CTZ(s));
    b.stm = p.stm; b.castle = p.castle; b.ep = 64; b.hm = p.hm;
    if (p.ep < 64 && rg::ep_capturable(b, p.stm == 0 ? p.ep - 8 : p.ep + 8, p.stm)) b.ep = p.ep;
    b.key = rg::full_hash(b);
    return b;
}
static u16 unpacked(const Pos& p, u32 m) {
    int from = rg::mfrom(m), to = rg::mto(m), kind = rg::mkind(m);
    bool capture = piece_at(p, to) != NOPIECE;
    int flag = kind >= 1 && kind <= 4 ? (capture ? 12 : 8) + kind - 1 : kind == 6 ? (to > from ? 2 : 3)
             : kind == 5 ? 5 : capture ? 4 : piece_at(p, from) == PAWN && std::abs(from - to) == 16 ? 1 : 0;
    return mk(from, to, flag);
}
struct LaneGame {
    Game game;
    std::vector<u64> keys;  // Rustduck's keys of the positions before the current one
    int index;
    LaneGame(const Pos& p, int index) : game(p), index(index) { game.adjudicate = true; }
};

static int play_games(Device& dev, const std::string& starts_path, const std::string& dump, int limit, double seconds, u32 nodes) {
    auto starts = read_starts(starts_path.c_str());
    if (starts.empty()) { fprintf(stderr, "--ref or --starts is needed\n"); return 1; }
    std::vector<LaneGame> games;
    std::vector<Game> finished_games(limit ? limit : 0, Game(starts[0]));
    std::vector<Job> jobs;
    int next = 0;
    size_t finished = 0, playing = 0;
    unsigned long long total = 0, plies = 0, over = 0, finished_plies = 0;
    int max_fp = 0, max_arena = 0;
    auto submit = [&](int lane) {  // the lane's game goes on, or a new one takes its place
        for (;;) {
            LaneGame& s = games[lane];
            s.game.prepare(300);
            if (s.game.outcome == Playing) {
                Job j;
                j.root = packed(s.game.pos);
                int have = (int)s.keys.size(), n = std::min(have, RG_GAME);
                for (int i = 0; i < n; i++) j.keys[i] = s.keys[have - n + i];
                j.nkeys = n;
                j.lane = lane;
                jobs.push_back(j);
                return;
            }
            finished++;
            finished_plies += s.game.trace.size();
            if (limit) finished_games[s.index] = s.game;
            if (limit && next >= limit) { playing--; return; }
            s = LaneGame(starts[next % starts.size()], next);
            next++;
        }
    };
    if (limit) dev.count = std::min(dev.count, limit);
    for (int l = 0; l < dev.count; l++, next++) games.emplace_back(starts[next % starts.size()], next);
    playing = dev.count;
    for (int l = 0; l < dev.count; l++) submit(l);
    std::vector<Done> done;
    auto begin = std::chrono::steady_clock::now();
    double host = 0;
    while (playing && (!seconds || seconds_since(begin) < seconds)) {
        dev.run(jobs, done);
        auto t = std::chrono::steady_clock::now();
        jobs.clear();
        for (const Done& d : done) {
            LaneGame& s = games[d.lane];
            s.keys.push_back(packed(s.game.pos).key);
            s.game.play({unpacked(s.game.pos, d.r.move), d.r.score, d.r.nodes, d.r.depth});
            over += d.overflow == 1 || d.overflow == 2;
            max_fp = std::max(max_fp, d.max_fp); max_arena = std::max(max_arena, d.max_arena);
            total += d.r.nodes;
            plies++;
            submit(d.lane);
        }
        host += seconds_since(t);
    }
    double took = seconds_since(begin);
    printf("RESULT lanes=%d nodes=%u seconds=%.1f plies=%llu mnps=%.3f plies_s=%.1f games_done=%zu evals_node=%.2f fill=%.2f host=%.0f%% "
           "overflows=%llu frames=%d arena=%d\n", dev.count, nodes, took, plies, total / took / 1e6, plies / took, finished,
           (double)dev.served / std::max(total, 1ull), (double)dev.served / dev.launched / dev.count, 100 * host / took, over, max_fp, max_arena);
    if (limit && !dump.empty()) write_games(dump.c_str(), finished_games);
    return 0;
}
