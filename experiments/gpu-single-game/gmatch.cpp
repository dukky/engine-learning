// Many games at once, plain search against the same search with a correction fitted to its game (as amatch.cpp, kind=2
// quiet=1 joint=1), so that a card can make the labels of all of them together. All games advance a ply, then the card
// gets every new position, then the fits are made. The main searches run on the CPU.
//   gmatch NET BOOK name=value...     LABEL_IN and LABEL_OUT: the pipes of the label server; without them the CPU labels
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
struct Label { BPos p; u16 prev; short raw; float score; };
struct Game {
    std::unique_ptr<Player> side[2];  // 0 plain, 1 corrected
    BPos p;
    std::vector<u64> keys;
    int pair, colour, moves[2] = {0, 0}, high = 0, flat = 0, result = 1, ply = 0;
    bool over = false, learnt = false;
    std::vector<Label> labels;
    std::vector<int8_t> x;       // F numbers a label
    std::vector<Label> fresh;    // waiting for their scores
    std::vector<int8_t> fresh_x;
};
int main(int argc, char** argv) {
    int pairs = 10, nodes = 20000, samples = 3000, label = 300, keep = 9000, seed = 1, tt = 14, skip = 0, threads = 2, steps = 8, at_least = 200;
    float lambda = 100;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        const size_t e = a.find('=');
        const double v = atof(a.c_str() + e + 1);
        a = a.substr(0, e);
        if (a.empty()) return 2;
        ARGS(pairs) ARGS(nodes) ARGS(samples) ARGS(label) ARGS(keep) ARGS(seed) ARGS(tt) ARGS(lambda) ARGS(limit) ARGS(skip) ARGS(threads) ARGS(steps) ARGS(at_least)
        else return 2;
    }
    AnyNet host(argv[1]);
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
    FILE *to = nullptr, *from = nullptr;
    if (getenv("LABEL_IN")) {
        to = fopen(getenv("LABEL_IN"), "wb"); from = fopen(getenv("LABEL_OUT"), "rb");
        if (!to || !from) return 1;
    }
    std::vector<Game> games(2 * (size_t)pairs);
    for (size_t i = 0; i < games.size(); i++) {
        Game& m = games[i];
        m.pair = skip + (int)i / 2; m.colour = i & 1;
        std::string fen = book[(size_t)((u64)(m.pair * 7919 + 13) * 2654435761u % book.size())];
        m.p = parse_fen(fen.substr(0, fen.find(';')) + " 0 1");
        for (auto& s : m.side) { s = std::make_unique<Player>(g, tt, 16); s->clear(); }
    }
    struct Worker { std::unique_ptr<FastNet> net; Lane* L; std::unique_ptr<Player> labeller; };
    std::vector<Worker> W(threads);
    for (Worker& w : W) {
        w.net = std::make_unique<FastNet>(host);
        w.L = (Lane*)calloc(1, sizeof(Lane));
        w.labeller = std::make_unique<Player>(g, 14, 16);
        w.labeller->clear();
    }
    auto each = [&](auto what) {  // for all games still running, spread over the threads
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool_;
        for (int t = 0; t < threads; t++)
            pool_.emplace_back([&, t] {
                net = W[t].net.get();
                rng = 88172645463325252ull ^ (u64)(seed * 64 + t + 1) * 0x9E3779B97F4A7C15ull ^ next.load() << 32;
                for (size_t i; (i = next++) < games.size();) if (!games[i].over) what(games[i], W[t]);
            });
        for (auto& t : pool_) t.join();
    };
    double spent[3] = {0};
    auto clock_ = [] { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec + 1e-9 * t.tv_nsec; };
    unsigned long long total_labels = 0, fits = 0;
    for (int round = 0;; round++) {
        double t0 = clock_();
        each([&](Game& m, Worker& w) {
            u16 buf[256];
            BPos& p = m.p;
            if (!gen(p, false, 0, buf)) { m.result = in_check(p) ? (p.stm ? 2 : 0) : 1; m.over = true; return; }
            if (m.ply >= 300 || p.hm >= 100 || insufficient(p) || std::count(m.keys.begin(), m.keys.end(), p.key) >= 2) { m.over = true; return; }
            const int who = p.stm == m.colour;
            Player& q = *m.side[who];
            rng ^= p.key; if (!rng) rng = 1;
            pool.clear(); want_n = samples * 5 / 4; seen_n = 0;
            const Result r = q.search(w.L, p, m.keys, nodes, who, ++m.moves[who]);
            const int white = p.stm ? -r.score : r.score;
            m.high = iabs(white) >= 1000 ? m.high + 1 : 0;
            m.flat = iabs(white) <= 10 && m.ply > 70 ? m.flat + 1 : 0;
            if (m.high >= 6) { m.result = white > 0 ? 2 : 0; m.over = true; return; }
            if (m.flat >= 10) { m.over = true; return; }
            m.fresh.clear(); m.fresh_x.clear();
            if (who) for (const Sample& s : pool) {
                if ((int)m.fresh.size() >= samples) break;
                float x[rn::H + 1];
                net->feat = x;
                const int raw = net->eval(w.labeller->acc, nullptr, 4, w.labeller->turn, s.p);
                net->feat = nullptr;
                if (iabs(raw) > 1500) continue;
                m.fresh.push_back({s.p, s.prev, (short)raw, 0});
                for (int j = 0; j < F; j++) m.fresh_x.push_back((int8_t)lrintf((x[j] - x[j + F]) * 127.0f));
            }
            BPos next;
            make(p, r.move, next);
            m.keys.push_back(p.key);
            p = next;
            m.ply++;
        });
        double t1 = clock_();
        // labels
        std::vector<BPos> ask;
        for (Game& m : games) if (!m.over) for (const Label& l : m.fresh) ask.push_back(l.p);
        std::vector<int> answer(2 * ask.size());
        if (to && !ask.empty()) {
            const u32 n = (u32)ask.size();
            if (fwrite(&n, 4, 1, to) != 1 || fwrite(ask.data(), sizeof(BPos), n, to) != n || fflush(to) ||
                fread(answer.data(), 4, answer.size(), from) != answer.size()) { fprintf(stderr, "the label server is gone\n"); return 1; }
        } else if (!ask.empty()) {
            std::atomic<size_t> next{0};
            std::vector<std::thread> pool_;
            for (int t = 0; t < threads; t++) pool_.emplace_back([&, t] {
                net = W[t].net.get();
                for (size_t i; (i = next++) < ask.size();) {
                    const Result r = W[t].labeller->search(W[t].L, ask[i], {}, label, false, 1);
                    answer[2 * i] = r.depth ? r.score : 32000; answer[2 * i + 1] = (int)r.move;
                }
            });
            for (auto& t : pool_) t.join();
        }
        total_labels += ask.size();
        size_t at = 0;
        for (Game& m : games) if (!m.over) for (Label& l : m.fresh) { l.score = (float)answer[2 * at]; if (is_capture(l.p, answer[2 * at + 1])) l.score = 32000; at++; }
        double t2 = clock_();
        each([&](Game& m, Worker&) {
            if (m.fresh.empty()) return;
            for (size_t i = 0; i < m.fresh.size(); i++) {
                if (std::fabs(m.fresh[i].score) > 1500) continue;
                m.labels.push_back(m.fresh[i]);
                m.x.insert(m.x.end(), m.fresh_x.begin() + i * F, m.fresh_x.begin() + (i + 1) * F);
            }
            m.fresh.clear(); m.fresh_x.clear();
            if ((int)m.labels.size() > keep) {
                const size_t cut = m.labels.size() - keep;
                m.labels.erase(m.labels.begin(), m.labels.begin() + cut); m.x.erase(m.x.begin(), m.x.begin() + cut * F);
            }
            const int n = (int)m.labels.size();
            if (n < at_least) return;
            Player& q = *m.side[1];
            // ridge by conjugate gradients from the last fit; what the correction history already adds is taken off first
            const float unit = 1.0f / 127.0f;
            auto normal = [&](const float* v, float* out) {
                for (int j = 0; j < F; j++) out[j] = lambda * v[j];
                for (int i = 0; i < n; i++) {
                    const int8_t* x = &m.x[(size_t)i * F];
                    float s = 0;
                    for (int j = 0; j < F; j++) s += (float)x[j] * v[j];
                    s *= unit * unit;
                    for (int j = 0; j < F; j++) out[j] += s * (float)x[j];
                }
            };
            std::vector<float> r0(F, 0.0f), d, h(F);
            for (int i = 0; i < n; i++) {
                const Label& l = m.labels[i];
                CorrAt c;
                corr_index(q.g, l.p, l.prev, c);
                const float have = (float)corr_apply(q.g, q.w.data() - q.g.o_hist, c, l.p.stm, 0);
                const float aim = std::min(300.0f, std::max(-300.0f, l.score - l.raw - have)) * unit;
                const int8_t* x = &m.x[(size_t)i * F];
                for (int j = 0; j < F; j++) r0[j] += (float)x[j] * aim;
            }
            normal(q.fit.data(), h.data());
            double rr = 0;
            for (int j = 0; j < F; j++) { r0[j] -= h[j]; rr += (double)r0[j] * r0[j]; }
            d = r0;
            for (int k = 0; k < steps && rr > 1; k++) {
                normal(d.data(), h.data());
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
        });
        const double t3 = clock_();
        spent[0] += t1 - t0; spent[1] += t2 - t1; spent[2] += t3 - t2;
        int count[5] = {0}, wdl[3] = {0}, n = 0, open = 0;
        for (size_t i = 0; i < games.size(); i += 2) {
            open += !games[i].over + !games[i + 1].over;
            if (!games[i].over || !games[i + 1].over) continue;
            // colour 0: the corrected player is White (stm 0)
            const int a = games[i].result, b = 2 - games[i + 1].result;
            count[a + b]++; n++; wdl[2 - a]++; wdl[2 - b]++;
        }
        for (Game& m : games) if (m.over && m.side[0]) { m.side[0].reset(); m.side[1].reset(); std::vector<int8_t>().swap(m.x); std::vector<Label>().swap(m.labels); }
        if (round % 10 && open) continue;
        double mean = 0, var = 0;
        for (int k = 0; k < 5; k++) mean += count[k] * k / 4.0 / std::max(n, 1);
        for (int k = 0; k < 5; k++) var += count[k] * (k / 4.0 - mean) * (k / 4.0 - mean) / std::max(n, 1);
        const double se = sqrt(var / std::max(n, 1));
        auto elo = [](double s) { s = std::min(0.999, std::max(0.001, s)); return -400 * log10(1 / s - 1); };
        printf("ply %d, %d games open; %d pairs [%d %d %d %d %d] +%d =%d -%d  Elo %+.1f [%+.1f, %+.1f]; %llu labels; seconds: searches %.0f, labels %.0f, fits %.0f\n", round, open, n, count[0], count[1],
               count[2], count[3], count[4], wdl[0], wdl[1], wdl[2], elo(mean), elo(mean - 1.96 * se), elo(mean + 1.96 * se), total_labels, spent[0], spent[1], spent[2]);
        fflush(stdout);
        if (!open) break;
    }
    if (to) { const u32 n = 0; fwrite(&n, 4, 1, to); fflush(to); }
}
