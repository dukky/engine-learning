// Is there anything left to win in the head's layers before the last one? Offline: how much of (score of a 25,000-node search - static eval) can a small change
// of each group of numbers explain, on games it was not fitted to (LASTLAYER.md). One output bucket apart from the others; the change is taken to first order.
//   w2probe NET:LAYOUT THREADS OUT DUMP...
// Groups: A the last layer (33); S the whole eval larger (1); B the layer before, W2 and b2 (15 x 32 + 32); C b1 (15). OUT: the fitted steps, for later use.
#include <fstream>
#include <map>
#include <sstream>
#include <memory>
#include <random>
#include <string>
#include <thread>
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
constexpr int NA = 33, NS = 1, NB = 512, NC = 15, NF = NA + NS + NB + NC;
struct Obs { float f[NF]; float res, w, value, result; int game; };
// normal equations of a part of the games
struct Sums { std::vector<double> xx, xy; double yy = 0, n = 0; Sums() : xx(NF * NF, 0.0), xy(NF, 0.0) {} };
static bool cholesky(std::vector<double>& a, int n) {
    for (int j = 0; j < n; j++) {
        for (int k = 0; k < j; k++) { const double l = a[j * n + k]; if (l) for (int i = j; i < n; i++) a[i * n + j] -= a[i * n + k] * l; }
        if (a[j * n + j] <= 0) return false;
        const double d = std::sqrt(a[j * n + j]); for (int i = j; i < n; i++) a[i * n + j] /= d;
    }
    return true;
}
static std::vector<double> fit(const Sums& s, const std::vector<int>& use, double ridge) {  // ridge: prior variance 1/ridge units^2 for the whole change
    const int n = (int)use.size(); std::vector<double> a(n * n), b(n), out(NF, 0.0);
    double tr = 0; for (int i : use) tr += s.xx[i * NF + i];
    std::vector<double> sc(n); for (int i = 0; i < n; i++) sc[i] = 1 / std::sqrt(s.xx[use[i] * NF + use[i]] + 1e-9 * tr + 1e-12);
    for (int i = 0; i < n; i++) { for (int j = 0; j < n; j++) a[i * n + j] = s.xx[use[i] * NF + use[j]] * sc[i] * sc[j]; a[i * n + i] += ridge; b[i] = s.xy[use[i]] * sc[i]; }
    if (!cholesky(a, n)) return out;
    for (int i = 0; i < n; i++) { for (int k = 0; k < i; k++) b[i] -= a[i * n + k] * b[k]; b[i] /= a[i * n + i]; }
    for (int i = n; i--;) { for (int k = i + 1; k < n; k++) b[i] -= a[k * n + i] * b[k]; b[i] /= a[i * n + i]; }
    for (int i = 0; i < n; i++) out[use[i]] = b[i] * sc[i];
    return out;
}
int main(int argc, char** argv) {
    const std::string spec = argv[1]; const size_t c = spec.rfind(':'); const int T = atoi(argv[2]);
    ng::HostNet net(spec.substr(0, c), spec.substr(c + 1));
    std::vector<ll::DumpGame> games;
    for (int a = 4; a < argc; a++) { ll::Dump d(argv[a]); for (ll::DumpGame g; d.next(g);) games.push_back(g); }
    std::vector<std::vector<Obs>> obs(8);
    std::vector<std::vector<std::vector<Obs>>> part(T, std::vector<std::vector<Obs>>(8));
    Game::rule().draw = 20;
    auto work = [&](int t) {
        for (size_t gi = t; gi < games.size(); gi += T) {
            auto& g = games[gi];
            Game play(g.start); play.adjudicate = true; play.prepare(300);
            std::vector<std::pair<int, Obs>> mine;
            for (size_t i = 0; i < g.trace.size(); i++) {
                const Pos& p = play.pos; const auto& r = g.trace[i];
                const bool noisy = piece_at(p, r.move >> 6 & 63) != NOPIECE || (r.move >> 12) >= 5;
                if (i % 2 == (gi & 1) && !in_check(p) && !noisy && std::abs(r.score) < 800) {
                    float x[33], straight; int ev; Obs o; std::vector<float> z(rn::H1), z2(rn::H2);
                    const int b = ll::inputs(net, p, x, straight, ev, z.data(), z2.data());
                    const float *tail = &net.tail[(size_t)b * rn::TAIL], *w2 = tail + rn::H1, *w3 = w2 + rn::H1 * rn::H2 + rn::H2;
                    for (int k = 0; k < 33; k++) o.f[k] = 200 * x[k];
                    o.f[33] = (float)ev;
                    float back[32]; for (int m = 0; m < 32; m++) { const float q = z2[m]; back[m] = q > 0 && q < 1 ? 200 * w3[m] * 2 * q : 0; }
                    for (int k = 0; k < 15; k++) { const float q = std::min(std::max(z[k], 0.0f), 1.0f); for (int m = 0; m < 32; m++) o.f[34 + k * 32 + m] = back[m] * q * q; }
                    for (int m = 0; m < 32; m++) o.f[34 + 480 + m] = back[m];
                    for (int k = 0; k < 15; k++) { double q = 0; if (z[k] > 0 && z[k] < 1) for (int m = 0; m < 32; m++) q += back[m] * w2[k * 32 + m] * 2 * z[k]; o.f[34 + 512 + k] = (float)q; }
                    o.res = (float)r.score - ev; const double v = 1 / (1 + std::exp(-ev / 160.0)); o.value = v; o.w = 4 * v * (1 - v); o.game = (int)gi; o.result = p.stm;
                    mine.push_back({b, o});
                }
                play.play(r); play.prepare(300);
            }
            const float white = play.outcome == WhiteWin ? 1 : play.outcome == BlackWin ? 0 : 0.5;
            for (auto& [b, o] : mine) { o.result = o.result ? 1 - white : white; part[t][b].push_back(o); }
        }
    };
    { std::vector<std::thread> h; for (int t = 0; t < T; t++) h.emplace_back(work, t); for (auto& x : h) x.join(); }
    for (int b = 0; b < 8; b++) for (int t = 0; t < T; t++) { obs[b].insert(obs[b].end(), part[t][b].begin(), part[t][b].end()); part[t][b].clear(); part[t][b].shrink_to_fit(); }
    auto range = [](int a, int n) { std::vector<int> v; for (int i = 0; i < n; i++) v.push_back(a + i); return v; };
    auto join = [](std::vector<int> a, const std::vector<int>& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
    const auto A = range(0, 33), S = range(33, 1), B = range(34, 512), C = range(546, 15);
    const std::vector<std::pair<std::string, std::vector<int>>> sets = {{"A", A}, {"A+S", join(A, S)}, {"A+B", join(A, B)}, {"A+B+C+S", join(join(join(A, S), B), C)}};
    FILE* out = fopen(argv[3], "w");
    const double ridges[] = {0.0003, 0.003, 0.03, 0.3};
    double all[2][4] = {}, more[2] = {}, mvar[2] = {};
    for (int target = 0; target < 2; target++) {  // 0: the search's score; 1: the game's result, as a residual of value turned into units
        printf("== target: %s. Explained on games not fitted, units squared (mean over both halves), +- one standard error by games\n", target ? "game result" : "search score");
        for (int b = 0; b < 8; b++) {
            // folds by game (pairs of games side by side stay together): 0..3; fit on two, choose the ridge on the third, read the fourth; all four turns
            const int F = 4; std::vector<Sums> s(F);
            auto y = [&](const Obs& o) { return target ? (o.result - o.value) * 160 / std::max(o.value * (1 - o.value), 0.03f) : o.res; };
            auto fold = [&](const Obs& o) { return (o.game / 2 % 1000003 * 7919 >> 3) % F; };
            std::vector<std::thread> h;
            for (int f = 0; f < F; f++) h.emplace_back([&, f] {
                std::vector<float> xx(NF * NF, 0.0f); int held = 0;
                auto flush = [&] { for (int i = 0; i < NF * NF; i++) s[f].xx[i] += xx[i], xx[i] = 0; held = 0; };
                for (const Obs& o : obs[b]) if (fold(o) == f) {
                    const float yy = y(o); s[f].n += o.w; s[f].yy += o.w * yy * yy;
                    for (int i = 0; i < NF; i++) { const float q = o.w * o.f[i]; if (!q) continue; s[f].xy[i] += (double)q * yy; float* row = &xx[i * NF]; for (int j = 0; j < NF; j++) row[j] += q * o.f[j]; }
                    if (++held == 2000) flush();
                }
                flush();
            });
            for (auto& x : h) x.join();
            double n = 0, yy = 0; for (auto& q : s) n += q.n, yy += q.yy;
            printf("bucket %d %7zu positions, residual rms %5.1f:", b, obs[b].size(), std::sqrt(yy / n));
            for (size_t k = 0; k < sets.size(); k++) {
                std::map<int, std::pair<double, double>> by; double gain = 0, moved = 0; std::vector<double> last;
                std::vector<std::vector<double>> steps(F);
                std::vector<std::thread> hh;
                for (int turn = 0; turn < F; turn++) hh.emplace_back([&, turn] {
                    Sums tr; const int v = (turn + 1) % F;
                    auto add = [&](const Sums& q) { for (int i = 0; i < NF * NF; i++) tr.xx[i] += q.xx[i]; for (int i = 0; i < NF; i++) tr.xy[i] += q.xy[i]; };
                    for (int f = 0; f < F; f++) if (f != turn && f != v) add(s[f]);
                    double best = -1e18, ridge = 0;
                    for (double r : ridges) { auto t = fit(tr, sets[k].second, r); double e = 0; for (int i = 0; i < NF; i++) if (t[i]) { double q = 0; for (int j = 0; j < NF; j++) q += s[v].xx[i * NF + j] * t[j]; e += t[i] * (2 * s[v].xy[i] - q); } if (e > best) best = e, ridge = r; }
                    add(s[v]); steps[turn] = best > 0 ? fit(tr, sets[k].second, ridge) : std::vector<double>(NF, 0.0);
                });
                for (auto& x : hh) x.join();
                for (const Obs& o : obs[b]) { const auto& t = steps[fold(o)]; double d = 0; for (int i : sets[k].second) d += t[i] * o.f[i]; const double yv = y(o); const double e = o.w * (2 * yv * d - d * d); gain += e; moved += o.w * d * d; auto& q = by[o.game / 2]; q.first += e; q.second += o.w; }
                gain /= n; double var = 0; for (auto& [g, q] : by) var += (q.first - gain * q.second) * (q.first - gain * q.second);
                printf("  %s %.2f+-%.2f (moves %.1f)", sets[k].first.c_str(), gain, std::sqrt(var) / n, std::sqrt(moved / n));
                all[target][k] += gain;
                fprintf(out, "%d %d %zu", target, b, k); for (int i = 0; i < NF; i++) { double m = 0; for (auto& t : steps) m += t[i] / F; fprintf(out, " %.8g", m); } fprintf(out, "\n");
            }
            printf("\n");
            // step by step: the last layer and the size first, then the layers before it on what is left, held back more or less; the same three folds fit, the fourth is read
            {
                const double strong[] = {0.03, 0.3, 3, 30, 300};
                const auto BC = join(B, C); std::vector<std::vector<double>> one(F), two(F); std::vector<double> pick(F, 0.0);
                std::vector<std::thread> hh;
                for (int turn = 0; turn < F; turn++) hh.emplace_back([&, turn] {
                    const int v = (turn + 1) % F; Sums tr;
                    auto add = [&](const Sums& q) { for (int i = 0; i < NF * NF; i++) tr.xx[i] += q.xx[i]; for (int i = 0; i < NF; i++) tr.xy[i] += q.xy[i]; };
                    auto left = [&](Sums q, const std::vector<double>& t) { for (int i = 0; i < NF; i++) for (int j = 0; j < NF; j++) q.xy[i] -= q.xx[i * NF + j] * t[j]; return q; };
                    for (int f = 0; f < F; f++) if (f != turn && f != v) add(s[f]);
                    auto a = fit(tr, sets[1].second, 0.003); const Sums rt = left(tr, a), rv = left(s[v], a);
                    double best = 0, ridge = 0;
                    for (double r : strong) { auto t = fit(rt, BC, r); double e = 0; for (int i = 0; i < NF; i++) if (t[i]) { double q = 0; for (int j = 0; j < NF; j++) q += rv.xx[i * NF + j] * t[j]; e += t[i] * (2 * rv.xy[i] - q); } if (e > best) best = e, ridge = r; }
                    add(s[v]); one[turn] = fit(tr, sets[1].second, 0.003); pick[turn] = ridge;
                    two[turn] = ridge ? fit(left(tr, one[turn]), BC, ridge) : std::vector<double>(NF, 0.0);
                });
                for (auto& x : hh) x.join();
                std::map<int, std::pair<double, double>> by; double g1 = 0, gain = 0, moved = 0;
                for (const Obs& o : obs[b]) { const auto &t = one[fold(o)], &u = two[fold(o)]; double d = 0, q = 0; for (int i = 0; i < NF; i++) d += t[i] * o.f[i], q += u[i] * o.f[i]; const double r = y(o) - d, e = o.w * (2 * r * q - q * q); g1 += o.w * (2 * y(o) * d - d * d); gain += e; moved += o.w * q * q; auto& z = by[o.game / 2]; z.first += e; z.second += o.w; }
                g1 /= n; gain /= n; double var = 0; for (auto& [g, q] : by) var += (q.first - gain * q.second) * (q.first - gain * q.second);
                printf("   in steps: last layer and size %.1f, layers before it on top %.2f+-%.2f (moves %.1f; held back %g %g %g %g)\n", g1, gain, std::sqrt(var) / n, std::sqrt(moved / n), pick[0], pick[1], pick[2], pick[3]);
                more[target] += gain; mvar[target] += var / n / n;
            }
            if (getenv("DIRS")) {  // what the offline fit asks of the directions that were tuned in games
                std::ifstream in(getenv("DIRS"));
                for (std::string line; std::getline(in, line);) {
                    std::istringstream w(line); int db, dk; double d[33]; w >> db >> dk; for (double& x : d) w >> x;
                    if (db != b || dk > 3) continue;
                    std::map<int, std::pair<double, double>> by; double xy = 0, xx = 0;
                    for (const Obs& o : obs[b]) { double e = 0; for (int i = 0; i < 33; i++) e += d[i] * o.f[i]; const double u = o.w * e * y(o), v = o.w * e * e; xy += u; xx += v; auto& q = by[o.game / 2]; q.first += u; q.second += v; }
                    double var = 0; for (auto& [g, q] : by) var += (q.first - xy / xx * q.second) * (q.first - xy / xx * q.second);
                    printf("WANT %d %d %d %.3f %.3f\n", target, b, dk, xy / xx, std::sqrt(var) / xx);
                }
            }
            if (!target) {  // how many directions of B and C carry the effect of equal changes to all their numbers, beyond what the last layer can do
                const int nb = NB + NC; std::vector<double> k(nb * nb);
                Sums a; for (auto& q : s) for (int i = 0; i < NF * NF; i++) a.xx[i] += q.xx[i] / n;
                std::vector<double> l(34 * 34), z(34 * nb);
                for (int i = 0; i < 34; i++) { for (int j = 0; j < 34; j++) l[i * 34 + j] = a.xx[i * NF + j]; l[i * 35] = l[i * 35] * (1 + 1e-6) + 1e-6; }
                cholesky(l, 34);
                for (int q = 0; q < nb; q++) for (int i = 0; i < 34; i++) { double x = a.xx[i * NF + 34 + q]; for (int m = 0; m < i; m++) x -= l[i * 34 + m] * z[m * nb + q]; z[i * nb + q] = x / l[i * 35]; }
                double before = 0, trace = 0;
                for (int i = 0; i < nb; i++) for (int j = 0; j < nb; j++) { double x = a.xx[(34 + i) * NF + 34 + j]; if (i == j) before += x; for (int m = 0; m < 34; m++) x -= z[m * nb + i] * z[m * nb + j]; k[i * nb + j] = x; if (i == j) trace += x; }
                std::mt19937 rg(1); std::normal_distribution<double> nd; const int R = 24; std::vector<std::vector<double>> v(R, std::vector<double>(nb)); std::vector<double> ev(R);
                for (auto& x : v) for (double& y : x) y = nd(rg);
                for (int it = 0; it < 60; it++) for (int r = 0; r < R; r++) { std::vector<double> u(nb, 0.0); for (int i = 0; i < nb; i++) for (int j = 0; j < nb; j++) u[i] += k[i * nb + j] * v[r][j]; for (int e = 0; e < r; e++) { double d = 0; for (int i = 0; i < nb; i++) d += u[i] * v[e][i]; for (int i = 0; i < nb; i++) u[i] -= d * v[e][i]; } double d = 0; for (double y : u) d += y * y; d = std::sqrt(d); for (int i = 0; i < nb; i++) v[r][i] = u[i] / d; ev[r] = d; }
                double c = 0; printf("   effect left after removing the last layer's: %.0f%%; carried by the first", 100 * trace / before); for (int r = 0; r < R; r++) { c += ev[r]; if (r == 0 || r == 1 || r == 3 || r == 7 || r == 15 || r == 23) printf(" %d: %.0f%%", r + 1, 100 * c / trace); } printf("\n");
            }
            fflush(stdout);
        }
        printf("layers before the last on top, sum over buckets: %.1f +- %.1f\n", more[target], std::sqrt(mvar[target]));
        printf("sum over buckets:"); for (size_t k = 0; k < sets.size(); k++) printf("  %s %.2f", sets[k].first.c_str(), all[target][k]); printf("\n");
    }
    fclose(out);
}
