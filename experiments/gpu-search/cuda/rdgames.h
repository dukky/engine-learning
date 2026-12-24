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
        s.keys.push_back(packed(s.game.pos).key);
        s.game.play(traces[at[i].first][at[i].second]);
    }
    return out;
}

static int play_games(Device& dev, const std::string& starts_path, const std::string& dump, int limit, double seconds, u32 nodes,
                      const std::string& resume = "") {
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
                j.count = have + 1;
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
    if (!resume.empty()) games = resumed(resume, starts, dev.count);
    else for (int l = 0; l < dev.count; l++, next++) games.emplace_back(starts[next % starts.size()], next);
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
    total += dev.open_nodes();  // waits for all that is queued
    double took = seconds_since(begin);
    printf("RESULT lanes=%d nodes=%u seconds=%.1f plies=%llu mnps=%.3f plies_s=%.1f games_done=%zu evals_node=%.2f fill=%.2f host=%.0f%% "
           "overflows=%llu frames=%d arena=%d\n", dev.count, nodes, took, plies, total / took / 1e6, total / took / nodes, finished,
           (double)dev.served / std::max(total, 1ull), (double)dev.served / dev.launched / dev.count, 100 * host / took, over, max_fp, max_arena);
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
    auto begin = std::chrono::steady_clock::now();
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
