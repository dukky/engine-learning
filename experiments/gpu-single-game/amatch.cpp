// Matches at equal nodes between the plain search and the same search whose evaluation gets a linear correction of the
// head's 1,536 inputs: a fixed one from a file, or one fitted while the game goes on to labels a card would make
// (small searches of positions from the last search tree). The labels' nodes are not counted: they are the card's.
//   amatch NET BOOK name=value...     kind=1 the file's weights, 2 fitted to this game, 3 both (the fit starts from the file's)
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>
#include <algorithm>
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
#define ARGS(x) else if (a == #x) x = (decltype(x))v;
constexpr int F = rn::H + 1;
struct Sample { BPos p; u16 prev; };
static std::vector<Sample> pool;
static size_t want_n, seen_n;
static u64 rng = 88172645463325252ull;
static u64 rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
void rg::note(const Lane*, const Cfg&, const Frame& f, const BPos& cur, int, u64) {
    if (f.known || f.ex) return;
    seen_n++;
    if (pool.size() < want_n) pool.push_back({cur, f.prev});
    else if (const size_t k = rnd() % seen_n; k < want_n) pool[k] = {cur, f.prev};
}
static FastNet* net;
static float limit = 200;
struct Player {
    Cfg g;
    std::vector<Slot> tt;
    std::vector<short> w;
    std::vector<EvalPair> evals;
    Acc acc[8];
    int turn = 0;
    bool fitted = false;
    std::vector<float> fit = std::vector<float>(F, 0.0f);
    Player(const Cfg& c, int tt_bits, int eval_bits) : g(c) {
        g.tt_bits = tt_bits; g.eval_bits = eval_bits; g.eval_mask = (1u << eval_bits) / 2 - 1;
        tt.resize((size_t)4 << tt_bits); w.resize(g.o_eval - g.o_hist); evals.resize((size_t)g.eval_mask + 1);
        g.evals = evals.data();
    }
    void clear() {
        memset((void*)tt.data(), 0, tt.size() * 16); std::fill(w.begin(), w.end(), 0);
        forget();
        for (Acc& a : acc) a.ok = false;
    }
    void forget() { memset((void*)evals.data(), 0, evals.size() * sizeof(EvalPair)); }
    int eval(const BPos& q) {
        if (!fitted) return net->eval(acc, nullptr, 4, turn, q);
        float x[F];
        net->feat = x;
        const int v = net->eval(acc, nullptr, 4, turn, q);
        net->feat = nullptr;
        x[F - 1] = 1;
        one_score(x);
        float d = 0;
        for (int j = 0; j < F; j++) d += x[j] * fit[j];
        return v + (int)std::min(limit, std::max(-limit, d));
    }
    Result search(Lane* L, const BPos& root, const std::vector<u64>& keys, u32 nodes, bool record, int count) {
        g.node_limit = nodes;
        if (count > 1 && count % 4 == 0) {  // Rustduck halves its histories now and then
            const size_t counters = g.o_counter - g.o_hist, cont = g.o_cont - g.o_hist, corr = g.o_corr - g.o_hist;
            for (size_t i = 0; i < corr; i++) if (i < counters || i >= cont) w[i] /= 2;
        }
        lane_start(L, root, keys.data(), (int)keys.size(), count);
        L->t.record = record;
        while (lane_step(L, g, tt.data(), w.data() - g.o_hist, 64) != 1)
            if (L->rq) {
                const BPos& q = L->P[L->rq_ply];
                const int v = eval(q);
                eval_store(evals.data(), g.eval_mask, q.key, v);
                L->ev_key[L->ev_at & 1] = q.key; L->ev[L->ev_at++ & 1] = v;
                L->rq = 0;
            }
        return L->res;
    }
};
int main(int argc, char** argv) {
    int joint = 0, quiet = 0, pairs = 100, nodes = 20000, kind = 1, samples = 300, label = 300, keep = 6000, seed = 1, tt = 15, skip = 0;
    float lambda = 100;
    std::string weights;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        const size_t e = a.find('=');
        const std::string text = a.substr(e + 1);
        const double v = atof(text.c_str());
        a = a.substr(0, e);
        if (a == "weights") weights = text;
        ARGS(pairs) ARGS(quiet) ARGS(joint) ARGS(nodes) ARGS(kind) ARGS(samples) ARGS(label) ARGS(keep) ARGS(seed) ARGS(tt) ARGS(lambda) ARGS(limit) ARGS(skip)
        else return 2;
    }
    AnyNet host(argv[1]);
    net = new FastNet(host);
    std::vector<std::string> book;
    { FILE* f = fopen(argv[2], "r"); char b[1024]; while (f && fgets(b, sizeof b, f)) book.push_back(b); fclose(f); }
    Cfg g = {};
    g.max_depth = 60; g.tt_bits = tt; g.cont_bits = -1; g.corr_bits = 14; g.counter = g.capture = g.threat = g.singular = g.probcut = 1; g.eval_bits = 16;
    cfg_layout(g);
    auto cycles = build_cycles(g.cycles.mul_a, g.cycles.mul_b);
    g.cycles.slot = cycles.data();
    auto filter = cycle_filter(cycles);
    g.cycles.filter = filter.data();
    std::vector<u8> lmr(4096);
    for (int d = 1; d < 64; d++) for (int m = 1; m < 64; m++) lmr[d * 64 + m] = (u8)(int)(ln(d) * ln(m) / 1.882 + 0.5);
    g.lmr = lmr.data();
    int none = 0;
    g.free_lanes = &none;
    std::vector<float> file(F, 0.0f);
    if (kind & 1) { FILE* f = fopen(weights.c_str(), "rb"); if (!f || fread(file.data(), 4, F, f) != (size_t)F) return 2; fclose(f); }
    Player P[2] = {{g, tt, 16}, {g, tt, 16}}, labeller(g, 14, 16);
    Lane* L = (Lane*)calloc(1, sizeof(Lane));
    rng ^= (u64)seed * 0x9E3779B97F4A7C15ull;
    int count[5] = {0}, wdl[3] = {0};
    std::vector<Sample> at_pos;
    std::vector<float> X, y;  // this game's labels: residuals against the plain net
    for (int pair = skip; pair < skip + pairs; pair++) {
        std::string fen = book[(size_t)((u64)(pair * 7919 + 13) * 2654435761u % book.size())];
        fen = fen.substr(0, fen.find(';'));
        int points = 0;
        for (int colour = 0; colour < 2; colour++) {  // the corrected player has this colour
            BPos p = parse_fen(fen + " 0 1");
            std::vector<u64> keys;
            for (Player& q : P) q.clear();
            labeller.clear();
            P[1].fitted = kind & 1; P[1].fit = file;
            X.clear(); y.clear(); at_pos.clear();
            int moves[2] = {0, 0}, high = 0, flat = 0, result = 1;  // 2 White wins, 0 Black
            for (int ply = 0; ply < 300; ply++) {
                u16 buf[256];
                if (!gen(p, false, 0, buf)) { result = in_check(p) ? (p.stm ? 2 : 0) : 1; break; }
                if (p.hm >= 100 || insufficient(p) || std::count(keys.begin(), keys.end(), p.key) >= 2) break;
                const int who = p.stm == colour;
                Player& q = P[who];
                const bool learn = who && (kind & 2);
                if (learn) { pool.clear(); want_n = samples * 5 / 4; seen_n = 0; }
                const Result r = q.search(L, p, keys, nodes, learn, ++moves[who]);
                const int white = p.stm ? -r.score : r.score;
                high = iabs(white) >= 1000 ? high + 1 : 0;
                flat = iabs(white) <= 10 && ply > 70 ? flat + 1 : 0;
                if (high >= 6) { result = white > 0 ? 2 : 0; break; }
                if (flat >= 10) break;
                if (learn) {
                    int got = 0;
                    for (const Sample& sample : pool) {
                        const BPos& s = sample.p;
                        if (got >= samples) break;
                        const size_t at = X.size();
                        X.resize(at + F);
                        net->feat = &X[at];
                        const int raw = net->eval(labeller.acc, nullptr, 4, labeller.turn, s);
                        net->feat = nullptr;
                        X[at + F - 1] = 1;
                        one_score(&X[at]);
                        const Result t = labeller.search(L, s, {}, label, false, 1);
                        if (!t.depth || (quiet && is_capture(s, t.move)) || iabs(t.score) > 1500 || iabs(raw) > 1500) { X.resize(at); continue; }
                        y.push_back((float)(t.score - raw));
                        at_pos.push_back(sample);
                        got++;
                    }
                    if ((int)y.size() > keep) { const size_t cut = y.size() - keep; y.erase(y.begin(), y.begin() + cut); X.erase(X.begin(), X.begin() + cut * F); at_pos.erase(at_pos.begin(), at_pos.begin() + cut); }
                    // ridge towards the file's weights by conjugate gradients, from the last fit
                    const int n = (int)y.size();
                    if (n >= 200) {
                        std::vector<float> aim(n);
                        for (int i = 0; i < n; i++) {  // joint: what the player's correction history, as it stands now, already adds is not learned again
                            float have = 0;
                            if (joint) {
                                CorrAt c;
                                corr_index(q.g, at_pos[i].p, at_pos[i].prev, c);
                                have = (float)corr_apply(q.g, q.w.data() - q.g.o_hist, c, at_pos[i].p.stm, 0);
                            }
                            aim[i] = std::min(300.0f, std::max(-300.0f, y[i] - have));
                        }
                        std::vector<float> r0(F), d, h(F);
                        auto normal = [&](const std::vector<float>& v, std::vector<float>& out) {
                            for (int j = 0; j < F; j++) out[j] = lambda * v[j];
                            for (int i = 0; i < n; i++) {
                                const float* x = &X[(size_t)i * F];
                                float s = 0;
                                for (int j = 0; j < F; j++) s += x[j] * v[j];
                                for (int j = 0; j < F; j++) out[j] += s * x[j];
                            }
                        };
                        std::vector<float> b(F);
                        for (int j = 0; j < F; j++) b[j] = lambda * file[j];
                        for (int i = 0; i < n; i++) for (int j = 0; j < F; j++) b[j] += X[(size_t)i * F + j] * aim[i];
                        normal(q.fit, h);
                        double rr = 0;
                        for (int j = 0; j < F; j++) { r0[j] = b[j] - h[j]; rr += (double)r0[j] * r0[j]; }
                        d = r0;
                        for (int k = 0; k < 15 && rr > 1; k++) {
                            normal(d, h);
                            double dh = 0, next = 0;
                            for (int j = 0; j < F; j++) dh += (double)d[j] * h[j];
                            const float a = (float)(rr / dh);
                            for (int j = 0; j < F; j++) { q.fit[j] += a * d[j]; r0[j] -= a * h[j]; next += (double)r0[j] * r0[j]; }
                            const float c = (float)(next / rr);
                            for (int j = 0; j < F; j++) d[j] = r0[j] + c * d[j];
                            rr = next;
                        }
                        q.fitted = true;
                        q.forget();
                    }
                }
                BPos next;
                make(p, r.move, next);
                keys.push_back(p.key);
                p = next;
            }
            const int mine = colour == 0 ? result : 2 - result;  // 2 a win of the corrected player
            points += mine; wdl[2 - mine]++;
        }
        count[points]++;
        const int n = pair - skip + 1;
        double mean = 0, var = 0;
        for (int k = 0; k < 5; k++) mean += count[k] * k / 4.0 / n;
        for (int k = 0; k < 5; k++) var += count[k] * (k / 4.0 - mean) * (k / 4.0 - mean) / n;
        const double se = sqrt(var / n);
        auto elo = [](double s) { s = std::min(0.999, std::max(0.001, s)); return -400 * log10(1 / s - 1); };
        printf("%d pairs [%d %d %d %d %d] +%d =%d -%d  Elo %+.1f [%+.1f, %+.1f]\n", n, count[0], count[1], count[2], count[3], count[4], wdl[0], wdl[1], wdl[2], elo(mean), elo(mean - 1.96 * se), elo(mean + 1.96 * se));
        fflush(stdout);
    }
}
