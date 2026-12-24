// Could a card teach the net THIS game while it is played? For each position: search it, take positions from that tree,
// label them with searches of their own (the card's work), and fit a linear correction on the head's 1,536 inputs.
// Then play two plies, search again, and see on positions of the NEW tree how much closer the corrected evaluation is to
// their labels, beside what Rustduck's correction history achieves.   adapt NET POSITIONS first last step [search] [label] [train]
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>
#include "../gpu-search/chess.h"
#define RG_PLY 100
#define RG_FRAMES 110
#include "../gpu-search/port/rd_board.h"
namespace rg { struct Lane; struct Frame; struct Cfg; void note(const Lane*, const Cfg&, const Frame&, const BPos&, int, u64); }
#define TREE_RECORD note
#include "tree_lane.h"
#include "../gpu-search/port/rd_net.h"
#include "fastnet.h"
using namespace rg;
#include "common_sim.h"
struct Sample { BPos p; u16 prev; };
static std::vector<Sample> pool;
static size_t want_n, seen_n;
static u64 rng = 88172645463325252ull;
static u64 rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
void rg::note(const Lane*, const Cfg&, const Frame& f, const BPos& cur, int, u64) {  // a fair sample of the main search's nodes
    if (f.known || f.ex) return;
    seen_n++;
    if (pool.size() < want_n) pool.push_back({cur, f.prev});
    else if (const size_t k = rnd() % seen_n; k < want_n) pool[k] = {cur, f.prev};
}
static Cfg g;
static FastNet* net;
static std::vector<EvalPair> evals;
static Acc acc[8];
static int turn;
static Result search(Lane* L, Slot* tt, short* w, const BPos& root, const std::vector<u64>& keys, u32 nodes, bool record) {
    g.node_limit = nodes;
    lane_start(L, root, keys.data(), (int)keys.size(), 1);
    L->t.record = record;
    while (lane_step(L, g, tt, w - g.o_hist, 64) != 1)
        if (L->rq) {
            const BPos& q = L->P[L->rq_ply];
            const int v = net->eval(acc, nullptr, 4, turn, q);
            eval_store(evals.data(), g.eval_mask, q.key, v);
            L->ev_key[L->ev_at & 1] = q.key; L->ev[L->ev_at++ & 1] = v;
            L->rq = 0;
        }
    return L->res;
}
constexpr int F = rn::H + 1;
struct Set { std::vector<float> x, raw, corr, y; int n = 0; };
static float cap(float v) { return std::min(300.0f, std::max(-300.0f, v)); }
static std::vector<float> ridge(const Set& s, const std::vector<float>& t, int n, float lambda) {
    std::vector<float> w(F, 0), r(F, 0), p, q(F);
    auto normal = [&](const std::vector<float>& v, std::vector<float>& out) {
        for (int j = 0; j < F; j++) out[j] = lambda * v[j];
        for (int i = 0; i < n; i++) {
            const float* x = &s.x[(size_t)i * F];
            float d = 0;
            for (int j = 0; j < F; j++) d += x[j] * v[j];
            for (int j = 0; j < F; j++) out[j] += d * x[j];
        }
    };
    for (int i = 0; i < n; i++) for (int j = 0; j < F; j++) r[j] += s.x[(size_t)i * F + j] * t[i];
    p = r;
    double rr = 0;
    for (float v : r) rr += (double)v * v;
    const double first = rr;
    for (int k = 0; k < 150 && rr > 1e-7 * first; k++) {
        normal(p, q);
        double pq = 0;
        for (int j = 0; j < F; j++) pq += (double)p[j] * q[j];
        const float a = (float)(rr / pq);
        double next = 0;
        for (int j = 0; j < F; j++) { w[j] += a * p[j]; r[j] -= a * q[j]; next += (double)r[j] * r[j]; }
        const float b = (float)(next / rr);
        for (int j = 0; j < F; j++) p[j] = r[j] + b * p[j];
        rr = next;
    }
    return w;
}
static double loss(const Set& s, const std::vector<float>& base, const std::vector<float>* w, int from, int to) {
    double sum = 0;
    for (int i = from; i < to; i++) {
        float e = base[i];
        if (w) for (int j = 0; j < F; j++) e += (*w)[j] * s.x[(size_t)i * F + j];
        const double d = cap(s.y[i] - e);
        sum += d * d;
    }
    return sum / (to - from);
}
int main(int argc, char** argv) {
    const int first = atoi(argv[3]), last = atoi(argv[4]), step = atoi(argv[5]);
    const u32 big = argc > 6 ? atoi(argv[6]) : 1000000, label = argc > 7 ? atoi(argv[7]) : 1500;
    const int train_n = argc > 8 ? atoi(argv[8]) : 5000, test_n = 2000;
    const u32 test_label = argc > 9 ? atoi(argv[9]) : label;
    const bool curve = argc > 10 && !strcmp(argv[10], "curve");  // how the gain grows with the number of labels and their nodes
    const char* out = argc > 10 && !curve ? argv[10] : nullptr;  // only fit on everything and write the 1,537 weights there
    AnyNet host(argv[1]);
    net = new FastNet(host);
    std::vector<std::string> lines;
    { FILE* f = fopen(argv[2], "r"); char b[8192]; while (f && fgets(b, sizeof b, f)) lines.push_back(b); fclose(f); }
    g.max_depth = 60; g.tt_bits = 18; g.cont_bits = -1; g.corr_bits = 14; g.counter = g.capture = g.threat = g.singular = g.probcut = 1; g.eval_bits = 22;
    cfg_layout(g);
    auto cycles = build_cycles(g.cycles.mul_a, g.cycles.mul_b);
    g.cycles.slot = cycles.data();
    auto filter = cycle_filter(cycles);
    g.cycles.filter = filter.data();
    std::vector<u8> lmr(4096);
    for (int d = 1; d < 64; d++) for (int m = 1; m < 64; m++) lmr[d * 64 + m] = (u8)(int)(ln(d) * ln(m) / 1.882 + 0.5);
    g.lmr = lmr.data();
    evals.resize((size_t)g.eval_mask + 1); g.evals = evals.data();
    int free_lanes = 0; g.free_lanes = &free_lanes; g.reserve = 0;
    const size_t words = g.o_eval - g.o_hist;
    std::vector<Slot> tt((size_t)4 << 18), tt2((size_t)4 << 18);
    std::vector<short> w(words), w2(words);
    Lane* L = (Lane*)calloc(1, sizeof(Lane));
    std::vector<Set> all_tr, all_te;
    std::vector<int> names;
    double tot[6] = {0};
    int cnt = 0;
    for (int at = first; at < last && at < (int)lines.size(); at += step) {
        const std::string& line = lines[at];
        const size_t semi = line.find(';');
        BPos root = parse_fen(line.substr(0, semi));
        std::vector<u64> keys;
        auto play = [&](u32 m) { BPos d; make(root, m, d); keys.push_back(root.key); root = d; };
        for (size_t i = semi + 1; semi != std::string::npos && i < line.size();) {
            size_t e = line.find_first_of(" \n", i);
            if (e == std::string::npos) e = line.size();
            if (e > i) {
                u16 buf[256];
                const int n = gen(root, false, 0, buf);
                for (int k = 0; k < n; k++) if (uci(buf[k]) == line.substr(i, e - i)) { play(buf[k]); break; }
            }
            i = e + 1;
        }
        memset((void*)tt.data(), 0, tt.size() * 16); memset((void*)tt2.data(), 0, tt2.size() * 16);
        std::fill(w.begin(), w.end(), 0); std::fill(w2.begin(), w2.end(), 0);
        memset((void*)evals.data(), 0, evals.size() * sizeof(EvalPair));
        for (Acc& a : acc) a.ok = false;
        std::unordered_set<u64> used;
        const bool quiet = getenv("QUIET");
        auto make_set = [&](int n, Set& s, u32 label) {
            for (const Sample& q : pool) {
                if (s.n >= n) break;
                if (!used.insert(q.p.key).second) continue;
                s.x.resize((size_t)(s.n + 1) * F);
                net->feat = &s.x[(size_t)s.n * F];
                const int raw = net->eval(acc, nullptr, 4, turn, q.p);
                net->feat = nullptr;
                s.x[(size_t)s.n * F + F - 1] = 1;
                one_score(&s.x[(size_t)s.n * F]);
                CorrAt c;
                corr_index(g, q.p, q.prev, c);
                const int co = corr_apply(g, w.data() - g.o_hist, c, q.p.stm, raw);
                const Result r = search(L, tt2.data(), w2.data(), q.p, {}, label, false);
                if (!r.depth || (quiet && s.n < n && is_capture(q.p, r.move)) || iabs(r.score) > 1500 || iabs(raw) > 1500) { s.x.resize((size_t)s.n * F); continue; }
                s.raw.push_back((float)raw); s.corr.push_back((float)co); s.y.push_back((float)r.score);
                s.n++;
            }
        };
        if (curve) {
            const bool small = getenv("SMALL");  // labels a CPU could afford by the thousand
            const u32 sizes[3] = {small ? 20u : 300u, small ? 60u : 1000u, small ? 200u : 5000u};
            const int most = small ? 10000 : 30000, most_deep = small ? 10000 : 3000;
            want_n = most * 5 / 4; seen_n = 0; pool.clear();
            Result r = search(L, tt.data(), w.data(), root, keys, big, true);
            const std::vector<Sample> train_pool = pool;
            play(r.move);
            r = search(L, tt.data(), w.data(), root, keys, big / 4, false);
            if (!r.move) continue;
            play(r.move);
            std::vector<short> at_start = w;
            want_n = test_n * 3 / 2; seen_n = 0; pool.clear();
            search(L, tt.data(), w.data(), root, keys, big, true);
            w.swap(at_start);
            const std::vector<Sample> test_pool = pool;
            Set te;
            pool = train_pool;
            for (const Sample& q : pool) used.insert(q.p.key);  // a position of the first tree is no test
            pool = test_pool;
            memset((void*)tt2.data(), 0, tt2.size() * 16);
            make_set(test_n, te, test_label);
            const double raw = loss(te, te.raw, nullptr, 0, te.n), corr = loss(te, te.corr, nullptr, 0, te.n);
            printf("%d test %d net %.0f corr %.0f", at, te.n, raw, corr);
            for (int k = 0; k < 3; k++) {
                used.clear();
                pool = train_pool;
                memset((void*)tt2.data(), 0, tt2.size() * 16); std::fill(w2.begin(), w2.end(), 0);
                Set tr;
                make_set(k == 2 ? most_deep : most, tr, sizes[k]);
                for (int n : {300, 1000, 3000, 10000, 30000}) {
                    if (n > tr.n && n > most_deep && tr.n < n * 2 / 3) continue;
                    n = std::min(n, tr.n);
                    std::vector<float> t(n);
                    for (int i = 0; i < n; i++) t[i] = cap(tr.y[i] - tr.corr[i]);
                    double best = 1e18;
                    float best_l = 0;
                    for (float l : {10.0f, 30.0f, 100.0f, 300.0f, 1000.0f}) {
                        const auto v = ridge(tr, t, n * 4 / 5, l);
                        const double e = loss(tr, tr.corr, &v, n * 4 / 5, n);
                        if (e < best) best = e, best_l = l;
                    }
                    const auto v = ridge(tr, t, n, best_l);
                    double sx = 0, sy = 0, sxx = 0, sxy = 0;
                    for (int i = 0; i < n; i++) { const double x = tr.corr[i], y = t[i]; sx += x; sy += y; sxx += x * x; sxy += x * y; }
                    const double b = (sxy - sx * sy / n) / (sxx - sx * sx / n + 1), a = (sy - b * sx) / n;
                    std::vector<float> line_fit(te.n);
                    for (int i = 0; i < te.n; i++) line_fit[i] = (float)(te.corr[i] + a + b * te.corr[i]);
                    printf(" | %u x %d: %.0f line %.0f b %.2f", sizes[k], n, loss(te, te.corr, &v, 0, te.n), loss(te, line_fit, nullptr, 0, te.n), b);
                    fflush(stdout);
                }
            }
            printf("\n");
            continue;
        }
        want_n = train_n * 5 / 4; seen_n = 0; pool.clear();
        Result r = search(L, tt.data(), w.data(), root, keys, big, true);
        Set tr, te;
        make_set(train_n, tr, label);
        if (out) { all_tr.push_back(std::move(tr)); fprintf(stderr, "%d ", at); continue; }
        play(r.move);
        r = search(L, tt.data(), w.data(), root, keys, big / 4, false);
        if (!r.move) continue;
        play(r.move);
        // the correction history as the engine would have it at the start of the next move, tested on that move's tree
        std::vector<short> at_start = w;
        want_n = test_n * 3 / 2; seen_n = 0; pool.clear();
        r = search(L, tt.data(), w.data(), root, keys, big, true);
        w.swap(at_start);
        make_set(test_n, te, test_label);
        if (tr.n < 500 || te.n < 300) continue;
        all_tr.push_back(tr); all_te.push_back(te); names.push_back(at);
        fprintf(stderr, "%d ", at);
    }
    if (out) {
        Set all;
        for (const Set& q : all_tr) {
            all.x.insert(all.x.end(), q.x.begin(), q.x.end()); all.corr.insert(all.corr.end(), q.raw.begin(), q.raw.end());
            all.y.insert(all.y.end(), q.y.begin(), q.y.end()); all.n += q.n;
        }
        std::vector<float> t(all.n);
        for (int i = 0; i < all.n; i++) t[i] = cap(all.y[i] - all.corr[i]);
        const auto v = ridge(all, t, all.n, 1000);
        FILE* f = fopen(out, "wb"); fwrite(v.data(), 4, F, f); fclose(f);
        printf("%d positions: %.0f -> %.0f\n", all.n, loss(all, all.corr, nullptr, 0, all.n), loss(all, all.corr, &v, 0, all.n));
        return 0;
    }
    // each game's test positions: its own fit, a fit on all the other games, both, and only an offset and a scale
    for (size_t k = 0; k < all_tr.size(); k++) {
        const int at = names[k];
        Set &tr = all_tr[k], &te = all_te[k];
        Set others;
        for (size_t o = 0; o < all_tr.size(); o++) if (o != k) {
            const Set& q = all_tr[o];
            const int n = std::min(q.n, 12000 / (int)(all_tr.size() - 1));
            others.x.insert(others.x.end(), q.x.begin(), q.x.begin() + (size_t)n * F);
            others.corr.insert(others.corr.end(), q.corr.begin(), q.corr.begin() + n);
            others.y.insert(others.y.end(), q.y.begin(), q.y.begin() + n);
            others.n += n;
        }
        std::vector<float> ot(others.n);
        for (int i = 0; i < others.n; i++) ot[i] = cap(others.y[i] - others.corr[i]);
        const auto ow = ridge(others, ot, others.n, 300);
        const double general = others.n ? loss(te, te.corr, &ow, 0, te.n) : 0;
        Set both = tr;  // the game's own fit on top of the general one
        for (int i = 0; i < both.n; i++) for (int j = 0; j < F; j++) both.corr[i] += ow[j] * both.x[(size_t)i * F + j];
        Set tb = te;
        for (int i = 0; i < tb.n; i++) for (int j = 0; j < F; j++) tb.corr[i] += ow[j] * tb.x[(size_t)i * F + j];
        std::vector<float> bt(both.n);
        for (int i = 0; i < both.n; i++) bt[i] = cap(both.y[i] - both.corr[i]);
        const auto bw = ridge(both, bt, both.n, 100);
        const double on_top = loss(tb, tb.corr, &bw, 0, tb.n);
        double a = 0, b = 0, sxx = 0, sx = 0, sy = 0, sxy = 0;
        for (int i = 0; i < tr.n; i++) { const double x = tr.corr[i], y = cap(tr.y[i] - tr.corr[i]); sx += x; sy += y; sxx += x * x; sxy += x * y; }
        b = (sxy - sx * sy / tr.n) / (sxx - sx * sx / tr.n + 1); a = (sy - b * sx) / tr.n;
        std::vector<float> line_fit(te.n);
        for (int i = 0; i < te.n; i++) line_fit[i] = (float)(te.corr[i] + a + b * te.corr[i]);
        const double simple = loss(te, line_fit, nullptr, 0, te.n);
        std::vector<float> best_w;
        double best = 1e18;
        float best_l = 0;
        std::vector<float> t(tr.n);
        for (int i = 0; i < tr.n; i++) t[i] = cap(tr.y[i] - tr.corr[i]);
        for (float l : {30.0f, 100.0f, 300.0f, 1000.0f, 3000.0f, 10000.0f}) {
            auto v = ridge(tr, t, tr.n * 4 / 5, l);
            const double e = loss(tr, tr.corr, &v, tr.n * 4 / 5, tr.n);
            if (e < best) best = e, best_l = l;
        }
        best_w = ridge(tr, t, tr.n, best_l);
        const double raw = loss(te, te.raw, nullptr, 0, te.n), corr = loss(te, te.corr, nullptr, 0, te.n), fit = loss(te, te.corr, &best_w, 0, te.n);
        printf("%d: train %d test %d; squared error to the label: net %.0f, correction history %.0f (%+.1f%%), and the fit %.0f (%+.1f%%), lambda %.0f; offset and scale only %.0f (%+.1f%%); fit on other games %.0f (%+.1f%%), own fit on top %.0f (%+.1f%%)\n", at, tr.n, te.n,
               raw, corr, 100 * (corr / raw - 1), fit, 100 * (fit / raw - 1), best_l, simple, 100 * (simple / raw - 1), general, 100 * (general / raw - 1), on_top, 100 * (on_top / raw - 1));
        fflush(stdout);
        tot[0] += log(corr / raw); tot[1] += log(fit / raw); tot[2] += log(simple / raw); tot[3] += log(general / raw); tot[4] += log(on_top / raw); cnt++;
    }
    if (curve) return 0;
    printf("mean of %d against the net alone:", cnt);
    const char* what[5] = {"correction history", "own fit", "offset and scale", "fit on other games", "own fit on top of that"};
    for (int k = 0; k < 5; k++) printf(" %s %+.1f%%%s", what[k], 100 * (exp(tot[k] / cnt) - 1), k < 4 ? "," : "\n");
}
