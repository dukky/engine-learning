// The last layer of the net's head (w3[32], b3 for each of 8 output buckets: 264 numbers), for tuning it on game results (LASTLAYER.md).
//   lastlayer stats NET:LAYOUT OUT.dirs DUMP...     how the layer's inputs spread over positions of games (rdsearch --tune ..dump=), and tuning directions from it
//   lastlayer read  NET:LAYOUT                      the 264 numbers, as 16-bit words of the file, one bucket a line
//   lastlayer fens  STARTS.bin                      openings as text, for the engine's own runner (rustduck src/lastgames.rs)
// Positions: every 5th ply of the games, and a random legal move from it, since a search evaluates more than the positions played.
#include <memory>
#include <random>
#include <string>
#include "../chess.h"
#include "rd_board.h"
#include "rd_lane.h"
#include "tune_sets.h"
#include "packed.h"
#include "../rustduck_cpu.h"
#include "../search.h"
#include "../selfplay.h"
#include "rd_net.h"
#include "../cuda/netgen.h"
#include "lastlayer.h"
int main(int argc, char** argv) {
    const std::string what = argc > 2 ? argv[1] : "";
    if (what == "fens") { for (const Pos& p : read_starts(argv[2])) printf("%s\n", fen_of(p).c_str()); return 0; }
    if (what != "stats" && what != "read") return 2;
    const std::string spec = argv[2];
    const size_t c = spec.rfind(':');
    ng::HostNet net(spec.substr(0, c), spec.substr(c + 1));
    if (what == "read") {
        for (int b = 0; b < rn::OUT; b++) { for (int i = 0; i < 33; i++) printf("%s%d", i ? " " : "", (int)std::lround(net.tail[(size_t)b * rn::TAIL + rn::TAIL - 33 + i] * 8192)); printf("\n"); }
        return 0;
    }
    std::mt19937_64 rng(1226);
    struct Row { float x[33], straight; int eval; double w; };  // w: how open the game is, 1 at an even score; what the eval says of a decided position hardly matters
    std::vector<Row> rows[rn::OUT];
    for (int a = 4; a < argc; a++) {
        ll::Dump d(argv[a]);
        for (ll::DumpGame g; d.next(g);) {
            Pos p = g.start;
            for (size_t i = 0; i < g.trace.size(); i++) {
                if (i % 5 == 2) {
                    std::vector<Pos> at{p};
                    u16 mv[256]; const int n = gen_moves(p, mv, false);
                    for (int t = 0; t < 20 && n; t++) { Pos q; make_move(p, mv[rng() % n], q); if (legal_after(q, p.stm)) { at.push_back(q); break; } }
                    for (const Pos& q : at) { Row r; const int b = ll::inputs(net, q, r.x, r.straight, r.eval); const double v = 1 / (1 + std::exp(-r.eval / 160.0)); r.w = 4 * v * (1 - v); rows[b].push_back(r); }
                }
                Pos q; make_move(p, (u16)g.trace[i].move, q); p = q;
            }
        }
    }
    FILE* f = fopen(argv[3], "w");
    const double E = 200;  // engine units (after its halving) for 1.0 of the net's output
    for (int b = 0; b < rn::OUT; b++) {
        const auto& R = rows[b];
        double n = 0; for (const Row& r : R) n += r.w;
        const float* w = &net.tail[(size_t)b * rn::TAIL + rn::TAIL - 33];
        double mean[33] = {}, cov[33][33] = {}, se = 0, see = 0, sl = 0, sll = 0, ss = 0, sss = 0, sls = 0;
        for (const Row& r : R) for (int i = 0; i < 33; i++) mean[i] += r.w * r.x[i] / n;
        for (const Row& r : R) {
            for (int i = 0; i < 33; i++) for (int j = 0; j < 33; j++) cov[i][j] += r.w * (r.x[i] - mean[i]) * (r.x[j] - mean[j]) / n;
            double l = 0; for (int i = 0; i < 33; i++) l += w[i] * r.x[i];
            const double e = l + r.straight;
            const double u = r.w / n; se += e * u; see += e * e * u; sl += l * u; sll += l * l * u; ss += r.straight * u; sss += r.straight * r.straight * u; sls += l * r.straight * u;
        }
        const double vl = sll - sl * sl, vs = sss - ss * ss;
        int live = 0; for (int i = 0; i < 32; i++) live += cov[i][i] > 1e-8;
        printf("bucket %d: %zu positions; eval mean %+.0f sd %.0f; last layer mean %+.0f sd %.0f; straight mean %+.0f sd %.0f, correlation %.2f; live inputs %d; bias %+.0f\n", b, R.size(), E * se, E * std::sqrt(see - se * se),
               E * sl, E * std::sqrt(vl), E * ss, E * std::sqrt(vs), (sls - sl * ss) / std::sqrt(vl * vs), live, E * w[32]);
        // directions: 0 the bias; 1 all of the layer larger; then the main axes of what the inputs do to the eval (weights times inputs), without direction 1
        std::vector<std::vector<double>> dirs;
        std::vector<double> bias(33, 0.0), scale(w, w + 33);
        bias[32] = 1;
        dirs.push_back(bias); dirs.push_back(scale);
        double m[33][33], v[33][33];
        for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) m[i][j] = w[i] * cov[i][j] * w[j];
        std::vector<int> order = ll::jacobi(m, v, 32);
        printf("   main axes, sd of each in engine units:");
        for (int k = 0; k < 10; k++) printf(" %.1f", E * std::sqrt(std::max(m[order[k]][order[k]], 0.0)));
        printf("\n");
        for (int k = 0; k < 6; k++) { std::vector<double> d(33, 0.0); for (int i = 0; i < 32; i++) d[i] = v[i][order[k]] * w[i]; dirs.push_back(d); }
        // Beside the bias nothing moves the mean, and no direction repeats an earlier one: their effects on the eval are uncorrelated over the positions.
        auto together = [&](const std::vector<double>& p, const std::vector<double>& q) { double t = 0; for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) t += p[i] * cov[i][j] * q[j]; return t; };
        for (size_t k = 0; k < dirs.size(); k++) {  // scaled so that one step changes the eval of this bucket's positions by 1 engine unit, root mean square
            auto& d = dirs[k];
            if (k) {
                for (size_t e = 1; e < k; e++) { const double t = together(d, dirs[e]) / together(dirs[e], dirs[e]); for (int i = 0; i < 32; i++) d[i] -= t * dirs[e][i]; }
                double mm = 0; for (int i = 0; i < 32; i++) mm += d[i] * mean[i]; d[32] = -mm;
            }
            double q = 0;
            for (const Row& r : R) { double s = 0; for (int i = 0; i < 33; i++) s += d[i] * r.x[i]; q += r.w * s * s / n; }
            const double u = 1 / (E * std::sqrt(q));
            fprintf(f, "%d %zu", b, k);
            for (double& x : d) { x *= u; fprintf(f, " %.8g", x); }
            fprintf(f, "\n");
        }
    }
    fclose(f);
}
