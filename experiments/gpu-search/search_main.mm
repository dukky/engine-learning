// CPU vs GPU alpha-beta on random positions and fixed-node self-play.
// usage: search [--n N] [--nodes L] [--cpu T]... [--gpu] [--chunk N] [--tg N] [--seed S] [--show]
#include <algorithm>
#include "common.h"
#include "search.h"

#include "gpu_batch.h"
#include "selfplay.h"
static u64 rng_s = 88172645463325252ull;
static u64 rnd() { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17; return rng_s; }

static std::vector<Pos> make_positions(int count) {
    std::vector<Pos> v;
    while ((int)v.size() < count) {
        Pos p; pos_from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", p);
        int plies = 6 + rnd() % 70; bool ok = true;
        for (int i = 0; i < plies && ok; i++) {
            u16 mv[256]; int n = gen_moves(p, mv, false); u16 lg[256]; int k = 0; Pos d;
            for (int j = 0; j < n; j++) { make_move(p, mv[j], d); if (legal_after(d, p.stm)) lg[k++] = mv[j]; }
            if (!k) ok = false; else { make_move(p, lg[rnd() % k], d); p = d; }
        }
        if (!ok || p.hm >= 90) continue;
        u16 mv[256]; int n = gen_moves(p, mv, false), k = 0; Pos d;
        for (int j = 0; j < n; j++) { make_move(p, mv[j], d); if (legal_after(d, p.stm)) k++; }
        if (k) v.push_back(p);
    }
    return v;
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

template <class Work>
static void parallel_items(size_t count, int threads, Work work) {
    if (threads == 1) {
        for (size_t i = 0; i < count; ++i) work(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back([&] {
        for (;;) {
            size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            work(i);
        }
    });
    for (auto& thread : pool) thread.join();
}

static std::vector<Game> cpu_games(const std::vector<Pos>& starts, int threads, int max_plies,
                                   u32 nodes, int max_depth, const short* weights) {
    auto games = make_games(starts);
    parallel_items(games.size(), threads, [&](size_t i) {
        auto& game = games[i];
        for (;;) {
            game.prepare(max_plies);
            if (game.outcome != Playing) break;
            game.play(search_run(game.pos, nodes, max_depth, weights));
        }
    });
    return games;
}

static std::vector<Game> metal_games(const std::vector<Pos>& starts, GpuBatch& batch, int max_plies,
                                     u32 nodes, int max_depth, u32 slice, double target) {
    auto games = make_games(starts);
    std::vector<size_t> active;
    std::vector<Pos> positions;
    for (;;) {
        active.clear();
        positions.clear();
        for (size_t i = 0; i < games.size(); ++i) {
            games[i].prepare(max_plies);
            if (games[i].outcome == Playing) {
                active.push_back(i);
                positions.push_back(games[i].pos);
            }
        }
        if (active.empty()) break;
        auto results = batch.run(positions, nodes, max_depth, slice, target);
        for (size_t i = 0; i < active.size(); ++i) games[active[i]].play(results[i]);
    }
    return games;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            int n = 512, tg = 32, lanes = 8192, maxd = 40, nodes = 1000, slice = 8;
            int max_plies = 250;
            double target = 18;
            std::vector<int> cpus;
            bool gpu = false, selfplay = false, check = false;
            for (int i = 1; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--gpu") gpu = true;
                else if (a == "--selfplay") selfplay = true;
                else if (a == "--check") check = true;
                else if (a == "--show") continue;  // accepted for older benchmark invocations
                else {
                    if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                    const char* value = argv[++i];
                    if (a == "--target") {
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
                        else throw std::runtime_error("unknown option " + a);
                    }
                }
            }
            if (cpus.empty() && !gpu) cpus.push_back(1);
#if NETW > 0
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
                search_init(&quiet_evasion, checking, 1000, 1, weights.data(), accum.data());
                quiet_evasion.F[0].dep = 0;  // enter quiescence directly
                quiet_evasion.F[0].beta = -10000;  // stand pat would cut off immediately
                search_step(&quiet_evasion, 1000, weights.data(), accum.data(), 0, 0, true);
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
            } else pos = make_positions(n);
            if (getenv("SAME")) for (auto& x : pos) x = pos.front();
            printf("%zu %s, %d nodes per search\n", pos.size(), selfplay ? "game starts" : "positions", nodes);

            std::vector<SearchResult> ref;
            std::vector<Game> game_ref;
            bool ok = true;
            for (int threads : cpus) {
                double start = now_s();
                if (selfplay) {
                    auto games = cpu_games(pos, threads, max_plies, nodes, maxd, weights.data());
                    ok &= report_games(("cpu x" + std::to_string(threads)).c_str(), games, now_s() - start);
                    if (game_ref.empty()) game_ref = std::move(games);
                    continue;
                }
                std::vector<SearchResult> results(pos.size());
                parallel_items(pos.size(), threads, [&](size_t i) {
                    results[i] = search_run(pos[i], nodes, maxd, weights.data());
                });
                double elapsed = now_s() - start;
                u64 total = 0;
                for (const auto& r : results) total += r.nodes;
                printf("cpu x%d: %llu nodes %.3fs %.3f Mnodes/s\n",
                       threads, (unsigned long long)total, elapsed, total / elapsed / 1e6);
                if (ref.empty()) ref = std::move(results);
            }
            if (!gpu) return ok ? 0 : 1;
            GpuBatch batch(pos.size(), lanes, tg, weights);
            batch.describe();
            // Compile and run the first dispatch before measuring either Metal workload.
            std::vector<Pos> warm(pos.begin(), pos.begin() + std::min(pos.size(), size_t{64}));
            batch.run(warm, std::min(nodes, 256), maxd, slice, target);
            double start = now_s();
            if (selfplay) {
                auto games = metal_games(pos, batch, max_plies, nodes, maxd, slice, target);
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
