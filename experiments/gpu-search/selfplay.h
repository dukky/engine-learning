// Host game rules and bookkeeping. Each backend searches the same initial positions.
#pragma once

enum Outcome { Playing, WhiteWin, BlackWin, Stalemate, FiftyMove, Repetition, DeadMaterial, PlyCap, Illegal };

static u64 repetition_key(const Pos& p) {
    if (p.ep == 64) return p.key;
    u16 moves[256];
    int count = gen_moves(p, moves, true);
    for (int i = 0; i < count; ++i) {
        if (MV_FL(moves[i]) != 5) continue;
        Pos next;
        make_move(p, moves[i], next);
        if (legal_after(next, p.stm)) return p.key;
    }
    return p.key ^ zob_ep(p.ep);
}

static bool dead_material(const Pos& p) {
    if (p.bb[PAWN] | p.bb[ROOK] | p.bb[QUEEN]) return false;
    int knights = POPC(p.bb[KNIGHT]), bishops = POPC(p.bb[BISHOP]);
    if (knights + bishops <= 1) return true;
    constexpr u64 light = 0x55AA55AA55AA55AAull;
    return !knights && (!(p.bb[BISHOP] & light) || !(p.bb[BISHOP] & ~light));
}

struct Game {
    Pos pos;
    std::vector<u64> history;
    std::vector<u64> keys;  // raw keys of the positions before the current one, oldest first
    std::vector<u16> moves_played;
    Pos start;

    // the earlier positions a search can still repeat, newest first
    GameKeys past() const {
        GameKeys g = {};
        size_t reach = std::min({keys.size(), (size_t)pos.hm, (size_t)GHIST});
        for (size_t i = 0; i < reach; ++i) g.key[i] = keys[keys.size() - 1 - i];
        g.n = (u32)reach;
        return g;
    }
    std::vector<SearchResult> trace;
    std::vector<u16> legal;
    Outcome outcome = Playing;

    bool adjudicate = false;  // strength matches: decided and overlong games are scored

    // +1 / -1 when the last 8 scores, both sides', agree that White / Black is far ahead
    int decided() const {
        if (trace.size() < 8) return 0;
        int side = 0;
        for (size_t j = 1; j <= 8; ++j) {
            int score = trace[trace.size() - j].score * ((pos.stm ^ (int)(j & 1)) ? -1 : 1);
            int s = score >= 1200 ? 1 : score <= -1200 ? -1 : 0;
            if (!s || (side && s != side)) return 0;
            side = s;
        }
        return side;
    }

    explicit Game(const Pos& p) : start(p), pos(p), history{repetition_key(p)} {}

    void prepare(size_t max_plies) {
        if (outcome != Playing) return;
        u16 moves[256];
        int count = gen_moves(pos, moves, false);
        legal.clear();
        for (int i = 0; i < count; ++i) {
            Pos next;
            make_move(pos, moves[i], next);
            if (legal_after(next, pos.stm)) legal.push_back(moves[i]);
        }
        if (legal.empty()) outcome = !in_check(pos) ? Stalemate : pos.stm ? WhiteWin : BlackWin;
        else if (pos.hm >= 100) outcome = FiftyMove;
        else if (dead_material(pos)) outcome = DeadMaterial;
        else {
            size_t start = history.size() - std::min(history.size(), (size_t)pos.hm + 1);
            if (std::count(history.begin() + start, history.end(), history.back()) >= 3) outcome = Repetition;
            else if (adjudicate && decided()) outcome = decided() > 0 ? WhiteWin : BlackWin;
            else if (trace.size() >= max_plies) outcome = adjudicate ? DeadMaterial : PlyCap;
        }
    }

    void play(const SearchResult& result) {
        trace.push_back(result);
        if (result.move > 0xffff || std::find(legal.begin(), legal.end(), result.move) == legal.end()) {
            outcome = Illegal;
            return;
        }
        Pos next;
        make_move(pos, (u16)result.move, next);
        keys.push_back(pos.key);
        moves_played.push_back((u16)result.move);
        pos = next;
        history.push_back(repetition_key(pos));
    }
};

static bool same_search(const SearchResult& a, const SearchResult& b) {
    return a.move == b.move && a.score == b.score && a.nodes == b.nodes && a.depth == b.depth;
}

static bool same_game(const Game& a, const Game& b) {
    return a.outcome == b.outcome && a.history == b.history && a.trace.size() == b.trace.size() &&
        std::equal(a.trace.begin(), a.trace.end(), b.trace.begin(), same_search);
}

static bool report_games(const char* backend, const std::vector<Game>& games, double elapsed) {
    int counts[Illegal + 1] = {};
    u64 plies = 0, nodes = 0, depth = 0, fallbacks = 0;
    for (const auto& game : games) {
        ++counts[game.outcome];
        plies += game.trace.size();
        for (const auto& move : game.trace) {
            nodes += move.nodes;
            depth += move.depth;
            fallbacks += move.depth == 0;
        }
    }
    int draws = counts[Stalemate] + counts[FiftyMove] + counts[Repetition] + counts[DeadMaterial];
    int completed = counts[WhiteWin] + counts[BlackWin] + draws;
    printf("%s selfplay: %zu starts, %d completed (%d white wins, %d black wins, %d draws), "
           "%d capped, %d illegal, %llu plies, %llu nodes, %.3fs\n",
           backend, games.size(), completed, counts[WhiteWin], counts[BlackWin], draws,
           counts[PlyCap], counts[Illegal], (unsigned long long)plies, (unsigned long long)nodes, elapsed);
    printf("  draws: %d stalemate, %d fifty-move, %d repetition, %d dead material; "
           "mean depth %.2f, %llu legal fallbacks; %.0f completed games/hour, %.1f plies/s (indicative)\n",
           counts[Stalemate], counts[FiftyMove], counts[Repetition], counts[DeadMaterial],
           plies ? (double)depth / plies : 0, (unsigned long long)fallbacks,
           completed * 3600.0 / elapsed, plies / elapsed);
    return counts[Illegal] == 0 && counts[Playing] == 0;
}

static std::vector<Game> make_games(const std::vector<Pos>& starts) {
    std::vector<Game> games;
    games.reserve(starts.size());
    for (const auto& start : starts) games.emplace_back(start);
    return games;
}

// Start positions and finished games as files, so that another machine's program can play the same games.
static inline std::vector<Pos> read_starts(const char* path) {
    std::vector<Pos> starts;
    FILE* f = fopen(path, "rb");
    Pos p;
    while (f && fread(&p, sizeof p, 1, f) == 1) starts.push_back(p);
    if (f) fclose(f);
    return starts;
}
static inline void write_starts(const char* path, const std::vector<Pos>& starts) {
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fwrite(starts.data(), sizeof(Pos), starts.size(), f);
    fclose(f);
}
// per game: outcome, plies, then move, score, nodes, depth of every ply
static inline void write_games(const char* path, const std::vector<Game>& games) {
    FILE* f = fopen(path, "wb");
    if (!f) return;
    for (const auto& game : games) {
        u32 head[2] = {(u32)game.outcome, (u32)game.trace.size()};
        fwrite(head, sizeof head, 1, f);
        fwrite(game.trace.data(), sizeof(SearchResult), game.trace.size(), f);
    }
    fclose(f);
}
// How many of `games` equal the same-numbered game in a file written by write_games.
static inline size_t same_as_file(const char* path, const std::vector<Game>& games) {
    FILE* f = fopen(path, "rb");
    size_t same = 0;
    for (const auto& game : games) {
        u32 head[2];
        if (!f || fread(head, sizeof head, 1, f) != 1) break;
        std::vector<SearchResult> trace(head[1]);
        if (fread(trace.data(), sizeof(SearchResult), head[1], f) != head[1]) break;
        same += head[0] == (u32)game.outcome && head[1] == game.trace.size() &&
                std::equal(trace.begin(), trace.end(), game.trace.begin(), same_search);
    }
    if (f) fclose(f);
    return same;
}
