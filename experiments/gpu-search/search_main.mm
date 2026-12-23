// CPU vs GPU alpha-beta on random positions and fixed-node self-play.
// usage: search [--n N] [--nodes L] [--cpu T]... [--gpu] [--chunk N] [--tg N] [--seed S] [--show]
#include <algorithm>
#include <dlfcn.h>
#include <exception>
#include <memory>
#include <mutex>
#include "common.h"
#include "rustduck_cpu.h"
#include "search.h"

#include "gpu_batch.h"
#include "selfplay.h"
#include "positions.h"
static u32 parse_features(const std::string& list) {
    const char* names[] = {"tt", "order", "null", "lmr", "rfp", "qsee", "asp", "lmp", "fut", "seep",
                           "hist", "imp", "iir", "seel", "delta",
                           "hlmr", "hp", "corr", "qkeep", "part", "keep", "cont"};
    u32 bits = 0;
    size_t at = 0;
    while (at <= list.size()) {
        size_t end = list.find(',', at);
        if (end == std::string::npos) end = list.size();
        std::string name = list.substr(at, end - at);
        bool found = name == "none";
        if (name == "all") { bits = 1023; found = true; }
        for (int i = 0; i < 22; ++i)
            if (name == names[i]) { bits |= 1u << i; found = true; }
        if (!found) throw std::runtime_error("unknown feature " + name);
        at = end + 1;
    }
    return bits;
}
static std::string mvstr(u32 m) {
    char b[8] = {(char)('a' + (m & 7)), (char)('1' + ((m & 63) >> 3)), (char)('a' + ((m >> 6) & 7)), (char)('1' + (((m >> 6) & 63) >> 3)), 0, 0};
    int fl = m >> 12; if (fl >= 8) b[4] = "nbrq"[fl & 3]; return b;
}
static bool game_rule_checks() {
    Pos p;
    pos_from_fen("4k1n1/8/8/8/8/8/P7/4K1N1 w - - 0 1", p);
    Game g(p);
    const u16 cycle[] = {mk(6, 21, 0), mk(62, 45, 0), mk(21, 6, 0), mk(45, 62, 0)};
    for (int i = 0; i < 8; ++i) {
        g.prepare(100);
        if (g.outcome != Playing) return false;
        g.play({cycle[i % 4], 0, 1, 1});
    }
    g.prepare(8);
    if (g.outcome != Repetition) return false;

    const char* fens[] = {
        "7k/6Q1/6K1/8/8/8/8/8 b - - 100 1",   // mate outranks the fifty-move claim
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",     // stalemate
        "4k3/8/8/8/8/8/R7/4K3 w - - 100 1",  // fifty-move claim
        "4k3/8/8/8/8/8/8/4K1N1 w - - 0 1",    // dead material
        "4k3/8/8/8/8/8/R7/4K3 w - - 0 1",     // unfinished at an explicit cap
    };
    Outcome expected[] = {WhiteWin, Stalemate, FiftyMove, DeadMaterial, PlyCap};
    for (size_t i = 0; i < sizeof(expected) / sizeof(*expected); ++i) {
        pos_from_fen(fens[i], p);
        Game terminal(p);
        terminal.prepare(0);
        if (terminal.outcome != expected[i]) return false;
    }
    pos_from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", p);
    if (repetition_key(p) != p.key) return false;
    pos_from_fen("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", p);
    return repetition_key(p) == (p.key ^ zob_ep(p.ep));  // pinned pawn cannot capture en passant
}

enum class CpuMode { Plain, RustduckEval, RustduckFull };

static const char* mode_name(CpuMode mode) {
    if (mode == CpuMode::RustduckEval) return "rustduck-eval";
    if (mode == CpuMode::RustduckFull) return "rustduck-full";
    return "plain";
}

static std::vector<short> load_weights(const std::string& path, size_t count) {
    FILE* file = fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("cannot read net " + path);
    std::vector<short> weights(count);
    bool ok = fread(weights.data(), 2, count, file) == count && fgetc(file) == EOF;
    fclose(file);
    if (!ok) throw std::runtime_error("net " + path + " does not have " + std::to_string(count) + " weights");
    return weights;
}

// A side of a match given as "library,net,nodes" (player.mm built at the net's width), or "full,nodes"
// for Rustduck's full search.
struct Player {
    void (*go)(const Pos*, u32, int, const short*, u32, const GameKeys*, SearchResult*) = nullptr;
    std::vector<short> weights;
    u32 nodes = 0;
    bool is_full = false;
    explicit Player(const std::string& spec) {
        if (spec.rfind("full,", 0) == 0) {
            is_full = true;
            nodes = std::stoul(spec.substr(5));
            return;
        }
        size_t a = spec.find(','), b = spec.rfind(',');
        if (a == std::string::npos || a == b) throw std::runtime_error("a player is library,net,nodes");
        void* handle = dlopen(spec.substr(0, a).c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error(dlerror());
        go = (decltype(go))dlsym(handle, "player_go");
        auto count = (int (*)())dlsym(handle, "player_weights");
        if (!go || !count) throw std::runtime_error("not a player library: " + spec);
        weights = load_weights(spec.substr(a + 1, b - a - 1), count());
        nodes = std::stoul(spec.substr(b + 1));
    }
};
static const Player* players[2];  // set for a match between two player libraries

class CpuSearch {
    const short* weights;
    std::unique_ptr<CpuEval> evaluator;
    std::unique_ptr<FullRustduck> full;
    u32 features;
    bool fresh = true;  // no search yet in this game
public:
    const Player* player = nullptr;
    CpuSearch(CpuMode mode, const RustduckApi* api, const short* weights, u32 hash, bool verify, u32 features = 0)
        : weights(weights), features(features) {
        if (mode == CpuMode::RustduckEval) evaluator = std::make_unique<CpuEval>(*api, verify);
        if (mode == CpuMode::RustduckFull) full = std::make_unique<FullRustduck>(*api, hash);
    }
    void reset(const Pos& p) { fresh = true; if (full) full->reset(p); }
    void play(u16 move) { if (full) full->play(move); }
    SearchResult go(const Pos& p, u32 nodes, int depth, const GameKeys* game = nullptr) {
        if (player && player->is_full) return full->go(player->nodes, depth);
        // F_KEEP needs this thread to run one game at a time, which it does
        u32 bits = fresh ? features & ~(u32)F_KEEP : features;
        fresh = false;
        if (player) {
            SearchResult result;
            player->go(&p, player->nodes, depth, player->weights.data(), bits, game, &result);
            return result;
        }
        if (full) return full->go(nodes, depth);
        return search_run(p, nodes, depth, weights, evaluator.get(), bits, game);
    }
};

template <class Work>
static void parallel_items(size_t count, int threads, Work work) {
    if (threads == 1) {
        for (size_t i = 0; i < count; ++i) work(i, 0);
        return;
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    std::mutex error_mutex;
    std::exception_ptr error;
    for (int t = 0; t < threads; ++t) pool.emplace_back([&, t] {
        try {
            for (;;) {
                size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                work(i, t);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error) error = std::current_exception();
            next.store(count, std::memory_order_relaxed);
        }
    });
    for (auto& thread : pool) thread.join();
    if (error) std::rethrow_exception(error);
}

static std::vector<std::unique_ptr<CpuSearch>> cpu_workers(
    int threads, CpuMode mode, const RustduckApi* api, const short* weights, u32 hash, bool verify,
    u32 features = 0) {
    std::vector<std::unique_ptr<CpuSearch>> workers;
    for (int t = 0; t < threads; ++t)
        workers.push_back(std::make_unique<CpuSearch>(mode, api, weights, hash, verify, features));
    return workers;
}

static std::vector<Game> cpu_games(const std::vector<Pos>& starts, int threads, int max_plies,
                                   u32 nodes, int max_depth, const short* weights, CpuMode mode,
                                   const RustduckApi* api, u32 hash, bool verify, bool paired,
                                   CpuMode opponent, u32 opp_nodes,
                                   u32 features, u32 opp_features, bool adjudicate) {
    auto games = make_games(starts);
    for (auto& game : games) game.adjudicate = adjudicate;
    if (players[0] && players[0]->is_full) mode = CpuMode::RustduckFull;
    if (players[1]) opponent = players[1]->is_full ? CpuMode::RustduckFull : CpuMode::Plain;
    auto workers = cpu_workers(threads, mode, api, weights, hash, verify, features);
    auto opponents = paired ? cpu_workers(threads, opponent, api, weights, hash, false, opp_features)
                            : std::vector<std::unique_ptr<CpuSearch>>{};
    for (auto& w : workers) w->player = players[0];
    for (auto& w : opponents) w->player = players[1];
    parallel_items(games.size(), threads, [&](size_t i, int t) {
        auto& game = games[i];
        auto& backend = *workers[t];
        backend.reset(game.pos);
        if (paired) opponents[t]->reset(game.pos);
        for (;;) {
            game.prepare(max_plies);
            if (game.outcome != Playing) break;
            bool other = paired && game.pos.stm != (i & 1);
            auto& to_move = other ? *opponents[t] : backend;
            GameKeys past = game.past();
            SearchResult result = to_move.go(game.pos, other && opp_nodes ? opp_nodes : nodes, max_depth, &past);
            game.play(result);
            if (game.outcome == Illegal) break;
            backend.play((u16)result.move);
            if (paired) opponents[t]->play((u16)result.move);
        }
    });
    return games;
}

static void report_pairing(const std::vector<Game>& games, CpuMode mode, CpuMode opponent) {
    int wins = 0, losses = 0, draws = 0, skipped = 0;
    double sum = 0, squares = 0;
    int pairs = 0;
    for (size_t i = 0; i < games.size(); i += 2) {
        // Only colour pairs with two completed games contribute to the score.
        auto a = games[i].outcome, b = games[i + 1].outcome;
        if (a < WhiteWin || a > DeadMaterial || b < WhiteWin || b > DeadMaterial) {
            ++skipped;
            continue;
        }
        wins += (a == WhiteWin) + (b == BlackWin);
        losses += (a == BlackWin) + (b == WhiteWin);
        draws += (a >= Stalemate) + (b >= Stalemate);
        double score = ((a == WhiteWin) + (b == BlackWin) + 0.5 * ((a >= Stalemate) + (b >= Stalemate))) / 2;
        sum += score; squares += score * score; ++pairs;
    }
    if (pairs > 1) {
        auto elo = [](double s) { s = std::min(std::max(s, 0.002), 0.998); return -400 * std::log10(1 / s - 1); };
        double mean = sum / pairs, error = 1.96 * std::sqrt(std::max(squares / pairs - mean * mean, 0.0) / (pairs - 1));
        printf("score %.3f over %d pairs, Elo %+.0f (95%% %+.0f to %+.0f)\n", mean, pairs, elo(mean),
               elo(mean - error), elo(mean + error));
    }
    printf("%s vs %s: %d wins, %d draws, %d losses in completed colour pairs; %d unfinished pairs\n",
           mode_name(mode), mode_name(opponent), wins, draws, losses, skipped);
}

// How useful finished games are as training data. Every position of the first `limit` games is scored by
// Rustduck's full search at `nodes` nodes (cold); a blunder is a move losing 0.2 or more in expected score
// by those values, a mistake 0.1 or more.
static void judge_games(const std::vector<Game>& games, const RustduckApi& api, u32 nodes, size_t limit,
                        int threads) {
    std::vector<u64> whole, opening, seen;
    size_t decisive = 0, total_plies = 0;
    for (const auto& game : games) {
        u64 h = game.start.key, early = game.start.key;
        for (size_t i = 0; i < game.moves_played.size(); ++i) {
            h = mix64(h ^ game.moves_played[i]);
            if (i < 16) early = i < game.keys.size() ? game.keys[i] : early;
        }
        whole.push_back(h);
        opening.push_back(early);
        seen.insert(seen.end(), game.keys.begin(), game.keys.end());
        decisive += game.outcome == WhiteWin || game.outcome == BlackWin;
        total_plies += game.moves_played.size();
    }
    auto distinct = [](std::vector<u64> v) {
        std::sort(v.begin(), v.end());
        return (size_t)(std::unique(v.begin(), v.end()) - v.begin());
    };
    printf("data: %zu games, %.1f%% decisive, %.1f plies a game, %.2f%% duplicate games, %.2f%% repeat the "
           "position after 16 plies, %.1f%% of positions distinct\n",
           games.size(), 100.0 * decisive / games.size(), (double)total_plies / games.size(),
           100.0 - 100.0 * distinct(whole) / games.size(), 100.0 - 100.0 * distinct(opening) / games.size(),
           total_plies ? 100.0 * distinct(seen) / total_plies : 0.0);
    limit = std::min(limit, games.size());
    std::vector<int> blunders(limit), mistakes(limit), plies(limit);
    std::vector<double> lost(limit);
    std::vector<std::unique_ptr<FullRustduck>> judges;
    for (int t = 0; t < threads; ++t) judges.push_back(std::make_unique<FullRustduck>(api, 16));
    parallel_items(limit, threads, [&](size_t g, int t) {
        const Game& game = games[g];
        std::vector<double> value;  // expected score of the side to move, one per position
        Pos p = game.start;
        for (size_t i = 0; i <= game.moves_played.size(); ++i) {
            judges[t]->reset(p);
            SearchResult r = judges[t]->go(nodes, 40);
            double v = 1 / (1 + std::pow(10.0, -r.score / 400.0));
            if (!r.move) v = r.score < 0 ? 0 : 0.5;
            value.push_back(v);
            if (i < game.moves_played.size()) {
                Pos next;
                make_move(p, game.moves_played[i], next);
                p = next;
            }
        }
        for (size_t i = 0; i + 1 < value.size(); ++i) {
            double loss = std::max(0.0, value[i] - (1 - value[i + 1]));
            blunders[g] += loss >= 0.2;
            mistakes[g] += loss >= 0.1;
            lost[g] += loss;
            ++plies[g];
        }
    });
    double b = 0, m = 0, l = 0, n = 0;
    for (size_t g = 0; g < limit; ++g) b += blunders[g], m += mistakes[g], l += lost[g], n += plies[g];
    printf("judged: %zu games, %.0f positions at %u nodes: %.2f blunders and %.2f mistakes a game, "
           "%.2f blunders per 100 moves, mean expected score lost %.4f a move\n",
           limit, n, nodes, b / limit, m / limit, 100 * b / n, l / n);
}

static void check_rustduck_eval(const RustduckApi& api) {
    CpuEval evaluation(api, true);
    struct Fixture { const char* fen; u16 move; };
    const Fixture fixtures[] = {
        {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", mk(4, 6, 2)},
        {"r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", mk(60, 58, 3)},
        {"4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", mk(36, 43, 5)},
        {"4k2r/6P1/8/8/8/8/8/4K3 w - - 0 1", mk(54, 63, 12)},
        {"4k3/P7/8/8/8/8/8/4K3 w - - 0 1", mk(48, 56, 11)},
        {"4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", mk(12, 28, 1)},
    };
    for (auto fixture : fixtures) {
        Pos root, child;
        pos_from_fen(fixture.fen, root);
        evaluation.reset(root);
        evaluation.check(root);
        make_move(root, fixture.move, child);
        evaluation.push(fixture.move, child);
        evaluation.pop(root);
    }
    puts("Rustduck incremental eval matched fresh eval on special-move make/undo fixtures");
}

static std::vector<Game> metal_games(const std::vector<Pos>& starts, GpuBatch& batch, int max_plies,
                                     u32 nodes, int max_depth, u32 slice, double target, bool adjudicate) {
    auto games = make_games(starts);
    for (auto& game : games) game.adjudicate = adjudicate;
    std::vector<size_t> active;
    std::vector<Pos> positions;
    std::vector<GameKeys> histories;
    for (;;) {
        active.clear();
        positions.clear();
        histories.clear();
        for (size_t i = 0; i < games.size(); ++i) {
            games[i].prepare(max_plies);
            if (games[i].outcome == Playing) {
                active.push_back(i);
                positions.push_back(games[i].pos);
                histories.push_back(games[i].past());
                histories.back().slot = (u32)i | (games[i].trace.empty() ? SLOT_FRESH : 0);
            }
        }
        if (active.empty()) break;
        auto results = batch.run(positions, nodes, max_depth, slice, target, &histories);
        for (size_t i = 0; i < active.size(); ++i) games[active[i]].play(results[i]);
    }
    return games;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            int n = 512, tg = 32, lanes = 8192, maxd = 40, nodes = 1000, slice = 8;
            int max_plies = 250, hash_mb = 16;
            std::string bridge_path, net_path, spec_a, spec_b, starts_path, save_starts, dump_path;
            std::vector<Pos> explicit_positions;
            double target = 18;
            bool split = false;
            int eval_k = 1, opp_nodes = 0, open_plies = 0;
            u32 features = 0, opp_features = 0;
            bool adjudicate = false;
            u32 judge_nodes = 0;
            size_t judge_limit = 200;
            std::vector<int> cpus;
            bool gpu = false, selfplay = false, check = false, show = false;
            bool rd_eval = false, rd_full = false, verify_eval = false, paired = false, plain = false;
            CpuMode opponent = CpuMode::Plain;
            for (int i = 1; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--gpu") gpu = true;
                else if (a == "--selfplay") selfplay = true;
                else if (a == "--check") check = true;
                else if (a == "--show") show = true;
                else if (a == "--rustduck-eval") rd_eval = true;
                else if (a == "--rustduck-full") rd_full = true;
                else if (a == "--verify-eval") verify_eval = true;
                else if (a == "--paired") paired = true;
                else if (a == "--plain") plain = true;
                else if (a == "--split") split = true;
                else if (a == "--adjudicate") adjudicate = true;
                else if (a == "--against-eval") opponent = CpuMode::RustduckEval;
                else {
                    if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                    const char* value = argv[++i];
                    if (a == "--bridge") bridge_path = value;
                    else if (a == "--net") net_path = value;
                    else if (a == "--a") spec_a = value;
                    else if (a == "--starts") starts_path = value;
                    else if (a == "--save-starts") save_starts = value;
                    else if (a == "--dump") dump_path = value;
                    else if (a == "--b") spec_b = value;
                    else if (a == "--features") features = parse_features(value);
                    else if (a == "--opp-features") opp_features = parse_features(value);
                    else if (a == "--fen") {
                        Pos position;
                        if (!pos_from_fen(value, position) || POPC(position.bb[KING] & position.col[0]) != 1 ||
                            POPC(position.bb[KING] & position.col[1]) != 1)
                            throw std::runtime_error("--fen requires a position with both kings");
                        explicit_positions.push_back(position);
                    } else if (a == "--target") {
                        target = std::stod(value);
                        if (!(target > 0 && target <= 1000)) throw std::runtime_error("invalid --target");
                    } else if (a == "--seed") rng_s ^= (u64)std::stoull(value) * 0x9E3779B97F4A7C15ull;
                    else {
                        int number = std::stoi(value);
                        if (number <= 0) throw std::runtime_error(a + " must be positive");
                        if (a == "--n") n = number;
                        else if (a == "--cpu") cpus.push_back(number);
                        else if (a == "--nodes") nodes = number;
                        else if (a == "--lanes") lanes = number;
                        else if (a == "--tg") tg = number;
                        else if (a == "--slice") { slice = number; target = 0; }
                        else if (a == "--maxd") maxd = number;
                        else if (a == "--plies") max_plies = number;
                        else if (a == "--eval-k") eval_k = number;
                        else if (a == "--opp-nodes") opp_nodes = number;
                        else if (a == "--open-plies") open_plies = number;
                        else if (a == "--judge") judge_nodes = number;
                        else if (a == "--judge-games") judge_limit = number;
                        else if (a == "--hash") hash_mb = number;
                        else throw std::runtime_error("unknown option " + a);
                    }
                }
            }
            bool use_rustduck = rd_eval || rd_full;
            bool match = !spec_a.empty() || !spec_b.empty();
            std::unique_ptr<Player> player_a, player_b;
            if (match) {
                if (!selfplay || !paired || spec_a.empty() || spec_b.empty() || use_rustduck || gpu)
                    throw std::runtime_error("--a and --b need --selfplay --paired and no other mode");
                player_a = std::make_unique<Player>(spec_a);
                player_b = std::make_unique<Player>(spec_b);
                players[0] = player_a.get();
                players[1] = player_b.get();
            }
            if (eval_k != 1 && eval_k != 32) throw std::runtime_error("--eval-k must be 1 or 32");
            if (opp_nodes && !paired) throw std::runtime_error("--opp-nodes needs --paired");
            if (paired && !match && (!selfplay || !use_rustduck || gpu))
                throw std::runtime_error("--paired needs --selfplay and a Rustduck CPU mode");
            if (opponent == CpuMode::RustduckEval && (!paired || rd_full == rd_eval || plain))
                throw std::runtime_error("--against-eval needs a paired match with one of --rustduck-full or --rustduck-eval");
            if (paired && plain) throw std::runtime_error("--plain is implicit as the default paired opponent");
            if (verify_eval && !rd_eval) throw std::runtime_error("--verify-eval needs --rustduck-eval");
            if (hash_mb > 2048) throw std::runtime_error("--hash must be at most 2048 MB");
            if (NETW > 0 && use_rustduck) throw std::runtime_error("use search_w0 for the real Rustduck net");
            if (cpus.empty() && (!gpu || use_rustduck)) cpus.push_back(1);
            std::unique_ptr<RustduckApi> api;
            if (use_rustduck || match || open_plies || judge_nodes) {
                if (bridge_path.empty()) bridge_path = src_dir() + "/bin/librustduck_bridge.dylib";
                api = std::make_unique<RustduckApi>(bridge_path.c_str());
            }
#ifdef REAL_NET
            auto weights = net_path.empty() ? std::vector<short>(NET_WSIZE, 0) : load_weights(net_path, NET_WSIZE);
            if (net_path.empty() && !match) throw std::runtime_error("this build needs --net");
#elif NETW > 0
            auto weights = make_weights();
#else
            std::vector<short> weights(8, 0);
#endif
            std::vector<Pos> pos;
            if (check) {
                if (!game_rule_checks()) throw std::runtime_error("game rule check failed");
                const char* fixtures[] = {
                    "7k/5Q2/6K1/8/8/8/8/8 w - - 99 1",   // Qg7# or Qf8# at the fifty-move boundary
                    "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",    // mate at the root
                    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",    // stalemate at the root
                    "4k3/8/8/8/8/8/8/R3K3 w - - 0 1",    // checking move permits quiet evasions
                };
                for (auto fen : fixtures) {
                    Pos p;
                    pos_from_fen(fen, p);
                    pos.push_back(p);
                }
                maxd = 1;
                Pos checking;
                pos_from_fen("7k/8/8/8/8/8/8/K6R b - - 0 1", checking);
                LaneMem quiet_evasion{};
                std::vector<short> accum(NET_ACC_STRIDE);
                search_init(&quiet_evasion, checking, 1000, 1, 0, weights.data(), accum.data());
                quiet_evasion.F[0].dep = 0;  // enter quiescence directly
                quiet_evasion.F[0].beta = -10000;  // stand pat would cut off immediately
                search_step(&quiet_evasion, 1000, weights.data(), accum.data(), 0, 0, true, nullptr);
                if (!quiet_evasion.res.move || quiet_evasion.res.nodes <= 1)
                    throw std::runtime_error("checked quiescence did not search a quiet evasion");
                auto limited = search_run(pos[3], 1, maxd, weights.data());
                if (!limited.move || limited.nodes != 1 || limited.depth != 0)
                    throw std::runtime_error("single-node budget or legal fallback failed");
                auto mate = search_run(pos[0], nodes, maxd, weights.data());
                auto terminal = search_run(pos[1], nodes, maxd, weights.data());
                auto stale = search_run(pos[2], nodes, maxd, weights.data());
                auto escape = search_run(pos[3], nodes, maxd, weights.data());
                if (mate.score != S_MATE - 1 || !mate.move || terminal.score != -S_MATE ||
                    terminal.move || stale.score || stale.move || abs(escape.score) >= S_MATE - S_MAXPLY)
                    throw std::runtime_error("alpha-beta mate, stalemate or quiet evasion check failed");
                puts("game rules and alpha-beta boundary fixtures passed");
                if (rd_eval) check_rustduck_eval(*api);
            } else if (!starts_path.empty()) {
                pos = read_starts(starts_path.c_str());
                if (pos.size() < (size_t)n) throw std::runtime_error("not enough positions in --starts");
                pos.resize(n);
            } else if (!explicit_positions.empty()) pos = std::move(explicit_positions);
            else if (open_plies) {
                // balanced openings: a few random plies, kept if Rustduck's net calls them near level
                if (!api) throw std::runtime_error("--open-plies needs a Rustduck mode");
                CpuEval judge(*api);
                while ((int)pos.size() < n) {
                    Pos p = make_positions(1, open_plies)[0];
                    judge.reset(p);
                    if (std::abs(judge.score()) <= 80) pos.push_back(p);
                }
            }
            else pos = make_positions(n);
            if (!save_starts.empty()) write_starts(save_starts.c_str(), pos);
            if (paired) {
                std::vector<Pos> both;
                for (const auto& p : pos) { both.push_back(p); both.push_back(p); }
                pos = std::move(both);
            }
            if (getenv("SAME")) for (auto& x : pos) x = pos.front();
            printf("%zu %s, %d nodes per search\n", pos.size(), selfplay ? "game starts" : "positions", nodes);

            std::vector<SearchResult> ref;
            std::vector<Game> game_ref;
            bool ok = true;
            std::vector<CpuMode> modes;
            if (!use_rustduck || gpu || plain) modes.push_back(CpuMode::Plain);  // a match is played in this mode
            if (rd_eval) modes.push_back(CpuMode::RustduckEval);
            if (rd_full) modes.push_back(CpuMode::RustduckFull);
            for (CpuMode mode : modes) for (int threads : cpus) {
                double start = now_s();
                std::string name = mode == CpuMode::Plain ? "cpu" : mode_name(mode);
                name += " x" + std::to_string(threads);
                if (selfplay) {
                    auto games = cpu_games(pos, threads, max_plies, nodes, maxd, weights.data(),
                                           mode, api.get(), hash_mb, verify_eval, paired, opponent, opp_nodes,
                                           features, opp_features, adjudicate);
                    ok &= report_games(name.c_str(), games, now_s() - start);
                    if (paired) report_pairing(games, mode, opponent);
                    if (!dump_path.empty()) write_games(dump_path.c_str(), games);
                    else if (judge_nodes) judge_games(games, *api, judge_nodes, judge_limit, threads);
                    if (mode == CpuMode::Plain && game_ref.empty()) game_ref = std::move(games);
                    continue;
                }
                auto workers = cpu_workers(threads, mode, api.get(), weights.data(), hash_mb, verify_eval, features);
                std::vector<SearchResult> results(pos.size());
                parallel_items(pos.size(), threads, [&](size_t i, int t) {
                    workers[t]->reset(pos[i]);
                    results[i] = workers[t]->go(pos[i], nodes, maxd);
                });
                double elapsed = now_s() - start;
                u64 total = 0;
                double depth = 0;
                size_t fallbacks = 0;
                for (const auto& r : results) {
                    total += r.nodes;
                    depth += r.depth;
                    fallbacks += r.depth == 0 && r.move != 0;
                }
                printf("%s: %llu nodes %.3fs %.3f Mnodes/s, mean depth %.2f, %zu fallbacks\n",
                       name.c_str(), (unsigned long long)total, elapsed, total / elapsed / 1e6,
                       depth / pos.size(), fallbacks);
                if (show)
                    for (size_t i = 0; i < results.size(); ++i) {
                        const auto& r = results[i];
                        printf("  %zu %s score %d nodes %u depth %d\n", i,
                               r.move ? mvstr(r.move).c_str() : "0000", r.score, r.nodes, r.depth);
                    }
                if (mode == CpuMode::Plain && ref.empty()) ref = std::move(results);
            }
            if (!gpu) return ok ? 0 : 1;
            GpuBatch batch(pos.size(), lanes, tg, weights, split, eval_k);
            batch.describe();
            batch.features = features;
            if (features & F_KEEP) {
                if (!selfplay) throw std::runtime_error("keep needs --selfplay");
                batch.enable_keep();
            }
            // Compile and run the first dispatch before measuring either Metal workload.
            std::vector<Pos> warm(pos.begin(), pos.begin() + std::min(pos.size(), size_t{64}));
            batch.features &= ~(u32)F_KEEP;
            batch.run(warm, std::min(nodes, 256), maxd, slice, target);
            batch.features = features;
            double start = now_s();
            if (selfplay) {
                auto games = metal_games(pos, batch, max_plies, nodes, maxd, slice, target, adjudicate);
                ok &= report_games("gpu", games, now_s() - start);
                if (!game_ref.empty()) {
                    size_t same = 0;
                    for (size_t i = 0; i < games.size(); ++i) same += same_game(game_ref[i], games[i]);
                    printf("game parity: %zu of %zu identical (moves, search results, outcome)\n", same, games.size());
                    ok &= same == games.size();
                }
            } else {
                auto results = batch.run(pos, nodes, maxd, slice, target);
                double elapsed = now_s() - start;
                const auto& timing = batch.timing;
                u64 total = 0;
                for (const auto& r : results) total += r.nodes;
                printf("gpu: %llu nodes %.3fs %.3f Mnodes/s (%d command buffers, longest %.0f ms, "
                       "%d over 30 ms, mean %.1f ms, final slice %u)\n",
                       (unsigned long long)total, elapsed, total / elapsed / 1e6, timing.buffers,
                       timing.longest * 1e3, timing.over_30ms, timing.total / timing.buffers * 1e3,
                       timing.last_slice);
                if (!ref.empty()) {
                    size_t bad = 0;
                    double depth = 0;
                    for (size_t i = 0; i < results.size(); ++i) {
                        const auto& a = ref[i];
                        const auto& b = results[i];
                        depth += a.depth;
                        if (!same_search(a, b) && bad++ < 5)
                            printf("MISMATCH %zu: cpu %s %d n%u d%d  gpu %s %d n%u d%d\n", i,
                                   mvstr(a.move).c_str(), a.score, a.nodes, a.depth,
                                   mvstr(b.move).c_str(), b.score, b.nodes, b.depth);
                    }
                    printf("parity: %zu of %zu identical (move, score, nodes, depth)\n",
                           results.size() - bad, results.size());
                    printf("mean depth reached %.2f\n", depth / results.size());
                    ok &= bad == 0;
                }
            }
            return ok ? 0 : 1;
        } catch (const std::exception& error) {
            fprintf(stderr, "search: %s\n", error.what());
            return 1;
        }
    }
}
