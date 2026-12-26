// How much less does chance weigh when a change in one output bucket is judged by the part of the game it acts in? (LASTLAYER.md)
//   critic DUMP...      games of two equal players: the variance, a pair, of the result, and of value(after the bucket) - value(before it)
// The value of a position is 1 / (1 + exp(-score / K)), K fitted to the results; the end of the game counts as its result.
#include <memory>
#include <string>
#include "../chess.h"
#include "rd_board.h"
#include "rd_lane.h"
#include "tune_sets.h"
#include "../rustduck_cpu.h"
#include "../search.h"
#include "../selfplay.h"
#include "rd_net.h"
#include "../cuda/netgen.h"
#include "lastlayer.h"
struct One { double result; int first[9]; std::vector<float> white; std::vector<char> bucket; int opening, black; };
int main(int argc, char** argv) {
    std::vector<One> games;
    int plies_in[8] = {};
    for (int a = 1; a < argc; a++) {
        ll::Dump d(argv[a]);
        for (ll::DumpGame g; d.next(g);) {
            Game t(g.start); t.adjudicate = true; Game::rule().draw = 20;
            One o; o.opening = (int)g.head[0] + 1000000 * a; o.black = (int)g.head[1];
            t.prepare(300);
            for (const SearchResult& r : g.trace) { o.white.push_back((float)(t.pos.stm ? -r.score : r.score)); o.bucket.push_back((char)ll::bucket_of(t.pos)); plies_in[(int)o.bucket.back()]++; t.play(r); t.prepare(300); }
            if (t.outcome == Playing || t.outcome == Illegal) { printf("a game does not end as it did\n"); return 1; }
            o.result = t.outcome == WhiteWin ? 1 : t.outcome == BlackWin ? 0 : 0.5;
            games.push_back(o);
        }
    }
    double best = 1e9, K = 0;
    for (double k = 60; k < 400; k += 10) { double e = 0, n = 0; for (auto& g : games) for (size_t i = 0; i < g.white.size(); i += 3) { const double v = 1 / (1 + std::exp(-g.white[i] / k)) - g.result; e += v * v; n++; } if (e / n < best) best = e / n, K = k; }
    printf("%zu games, K %.0f, mean square of result against value %.4f\n", games.size(), K, best);
    // for each bucket b: value when the game first stands below b, minus value at the last position above b (above the bucket before, with `wide`)
    auto value = [&](const One& g, size_t i) { return i >= g.white.size() ? g.result : 1 / (1 + std::exp(-g.white[i] / K)); };
    auto below = [&](const One& g, int b) { size_t i = 0; while (i < g.bucket.size() && g.bucket[i] >= b) i++; return i; };  // first ply below bucket b
    auto part = [&](const One& g, int b, int wide) { const size_t in = below(g, b + 1 + wide), out = below(g, b); return in == out ? 0.0 : value(g, out) - (in >= g.white.size() ? g.result : value(g, in)); };
    // pairs: the same opening with colours changed; from A's view
    std::sort(games.begin(), games.end(), [](const One& a, const One& b) { return a.opening != b.opening ? a.opening < b.opening : a.black < b.black; });
    auto spread = [&](auto f) { double s = 0, q = 0; int n = 0; for (size_t i = 0; i + 1 < games.size(); i++) if (games[i].opening == games[i + 1].opening) { const double x = (f(games[i]) - f(games[i + 1])) / 2; s += x; q += x * x; n++; i++; } s /= n; return q / n - s * s; };
    const double whole = spread([&](const One& g) { return g.result - 0.5; });
    auto elo = [](double var) { return std::sqrt(var) / 0.00144 / std::sqrt(2.0) * std::sqrt(2.0) * std::sqrt(1 / 5000.0); };
    printf("result: sd of a pair's mean %.3f, 5,000 pairs are good to %.2f Elo (one standard error)\n", std::sqrt(whole), elo(whole));
    for (int b = 7; b >= 0; b--) {
        int in = 0; for (auto& g : games) in += below(g, b + 1) != below(g, b);
        const double v0 = spread([&](const One& g) { return part(g, b, 0); }), v1 = spread([&](const One& g) { return part(g, b, 1); }), rest = spread([&](const One& g) { return g.result - value(g, below(g, b + 1)); });
        printf("bucket %d: %.0f%% of games, %.1f plies a game; variance, share of the result's: the bucket alone %.3f, with the one before %.3f, from the bucket to the end %.3f\n", b, 100.0 * in / games.size(), (double)plies_in[b] / games.size(), v0 / whole, v1 / whole, rest / whole);
    }
}
