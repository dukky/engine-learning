// The label server against the same search on the CPU: positions along random games, move and score must be equal.
//   labelcheck NET count nodes      with LABEL_IN and LABEL_OUT
#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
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
#define ARGS(x) else if (a == #x) x = (decltype(x))v;
constexpr int F = rn::HALF;
struct Sample { BPos p; u16 prev; };
static thread_local std::vector<Sample> pool;
static thread_local size_t want_n, seen_n;
static thread_local u64 rng = 88172645463325252ull;
static u64 rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
void rg::note(const Lane*, const Cfg&, const Frame& f, const BPos& cur, int, u64) {
    if (f.known || f.ex) return;
    seen_n++;
    if (pool.size() < want_n) pool.push_back({cur, f.prev});
    else if (const size_t k = rnd() % seen_n; k < want_n) pool[k] = {cur, f.prev};
}
static thread_local FastNet* net;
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
        float x[rn::H + 1];
        net->feat = x;
        const int v = net->eval(acc, nullptr, 4, turn, q);
        net->feat = nullptr;
        float d = 0;
        for (int j = 0; j < F; j++) d += (x[j] - x[j + F]) * fit[j];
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
    AnyNet host(argv[1]);
    const int count = atoi(argv[2]), nodes = atoi(argv[3]);
    net = new FastNet(host);
    Cfg g = {};
    g.max_depth = 40; g.tt_bits = 9; g.cont_bits = 0; g.corr_bits = 10; g.counter = g.capture = g.threat = g.singular = g.probcut = 1; g.eval_bits = 11;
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
    std::vector<BPos> ask;
    while ((int)ask.size() < count) {
        BPos p = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        for (int ply = 0; ply < 80 && (int)ask.size() < count; ply++) {
            u16 buf[256];
            const int n = gen(p, false, 0, buf);
            if (!n || insufficient(p)) break;
            BPos d;
            make(p, buf[rnd() % n], d);
            p = d;
            if (ply > 6 && rnd() % 8 == 0 && gen(p, false, 0, buf)) ask.push_back(p);
        }
    }
    FILE *to = fopen(getenv("LABEL_IN"), "wb"), *from = fopen(getenv("LABEL_OUT"), "rb");
    const u32 n = (u32)count, end = 0;
    std::vector<int> answer(2 * (size_t)n);
    fwrite(&n, 4, 1, to); fwrite(ask.data(), sizeof(BPos), n, to); fflush(to);
    if (fread(answer.data(), 4, answer.size(), from) != answer.size()) return 1;
    fwrite(&end, 4, 1, to); fflush(to);
    Player q(g, 9, 11);
    Lane* L = (Lane*)calloc(1, sizeof(Lane));
    int same = 0;
    for (u32 i = 0; i < n; i++) {
        q.clear();
        const Result r = q.search(L, ask[i], {}, nodes, false, 1);
        const int score = r.depth ? r.score : 32000;
        const bool ok = score == answer[2 * i] && (int)r.move == answer[2 * i + 1];
        same += ok;
        if (!ok && i - same < 3) printf("%u: cpu %s %d, server %s %d\n", i, uci(r.move).c_str(), score, uci(answer[2 * i + 1]).c_str(), answer[2 * i]);
    }
    printf("%d of %u labels equal\n", same, n);
}
