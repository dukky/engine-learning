// One game's search on a simulated card: the real search (tree_lane.h) and the real net, in lanes that all take one
// pass a round. A round costs t0 + t1 * (lanes at work) microseconds, the card's own law. Everything a lane learns
// goes into one shared hash table; histories are shared or private.
//   sim NET POSITIONS [name=value ...]     prints a JSON line a position
#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "../gpu-search/chess.h"
#define RG_PLY 100
#define RG_FRAMES 110
#include "../gpu-search/port/rd_board.h"
#include "tree_lane.h"
#include "../gpu-search/port/rd_net.h"
#include "fastnet.h"
using namespace rg;

static BPos parse_fen(const std::string& fen) {
    BPos p = {};
    size_t i = 0;
    int r = 7, f = 0;
    for (; fen[i] != ' '; i++) {
        const char c = fen[i];
        if (c == '/') { r--; f = 0; }
        else if (c >= '1' && c <= '8') f += c - '0';
        else { const char* at = strchr("PNBRQKpnbrqk", c); const int k = (int)(at - "PNBRQKpnbrqk"); place(p, k / 6, k % 6, r * 8 + f++); }
    }
    p.stm = fen[++i] == 'b'; i += 2;
    for (; fen[i] != ' '; i++) if (fen[i] != '-') p.castle |= 1 << (strchr("KQkq", fen[i]) - "KQkq");
    p.ep = 64; i++;
    if (fen[i] != '-') {
        const int ep = (fen[i] - 'a') + 8 * (fen[i + 1] - '1');
        if (ep_capturable(p, p.stm ? ep + 8 : ep - 8, p.stm)) p.ep = (u8)ep;
        i++;
    }
    p.hm = (u8)atoi(fen.c_str() + i + 1);
    p.key = full_hash(p);
    return p;
}
static std::string uci(u32 m) {
    if (!m) return "0000";
    std::string s;
    for (int q : {mfrom(m), mto(m)}) { s += char('a' + q % 8); s += char('1' + q / 8); }
    if (promo_kind(m) >= 0) s += "pnbrq"[promo_kind(m)];
    return s;
}
static double ln(int n) {  // as Rustduck computes its reductions
    double x = n, result = 0.0;
    while (x >= 2.0) { x /= 2.0; result += 0.6931471805599453; }
    double y = x - 1.0, term = y;
    for (int k = 1; k < 20; ++k) { result += (k % 2 == 1 ? 1 : -1) * term / k; term *= y; }
    return result;
}

int main(int argc, char** argv) {
    int lanes = 4096, first = 0, last = 1000000, step = 1, tt = 20, split = 0, cutk = 1, eager = 0, mark = 0, rotate = 1, lazy = 0, shared = 1, stagger = 4, maxd = 60, slots = 4;
    double t0 = 134, t1 = 0.0456, limit = 1.0, max_nodes = 1e12;
    bool check = false;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        const size_t e = a.find('=');
        const double v = atof(a.c_str() + e + 1);
        a = a.substr(0, e);
#define ARG(x) else if (a == #x) x = (decltype(x))v;
        if (a == "check") check = v != 0;
        ARG(lanes) ARG(first) ARG(last) ARG(step) ARG(tt) ARG(split) ARG(cutk) ARG(eager) ARG(mark) ARG(rotate) ARG(lazy) ARG(shared) ARG(stagger) ARG(maxd) ARG(slots)
        ARG(t0) ARG(t1) ARG(limit) ARG(max_nodes)
        else { fprintf(stderr, "what is %s?\n", argv[i]); return 2; }
    }
    rn::HostNet host(argv[1]);
    FastNet net(host.net);
    std::vector<std::string> lines;
    { FILE* f = fopen(argv[2], "r"); char b[8192]; while (f && fgets(b, sizeof b, f)) lines.push_back(b); fclose(f); }

    Cfg g = {};
    g.node_limit = 0xffffffffu; g.max_depth = maxd;
    g.tt_bits = tt; g.cont_bits = -1; g.corr_bits = 14; g.counter = g.capture = g.threat = g.singular = g.probcut = 1;
    g.eval_bits = 22;
    cfg_layout(g);
    g.split = split; g.cutk = cutk; g.eager = eager; g.mark = mark;
    std::vector<u32> marks(MARKS);
    g.marks = marks.data();
    int done = 0;
    if (lazy) g.done_depth = &done;
    auto cycles = build_cycles(g.cycles.mul_a, g.cycles.mul_b);
    g.cycles.slot = cycles.data();
    auto filter = cycle_filter(cycles);
    g.cycles.filter = filter.data();
    std::vector<u8> lmr(4096);
    for (int d = 1; d < 64; d++) for (int m = 1; m < 64; m++) lmr[d * 64 + m] = (u8)(int)(ln(d) * ln(m) / 1.882 + 0.5);
    g.lmr = lmr.data();
    std::vector<EvalPair> evals((size_t)g.eval_mask + 1);
    g.evals = evals.data();
    const size_t hist_words = g.o_eval - g.o_hist;
    std::vector<Slot> block((size_t)4 << tt);
    std::vector<short> hist(hist_words * (shared ? 1 : lanes));
    Lane* L = (Lane*)aligned_alloc(16384, (sizeof(Lane) * lanes + 16383) & ~(size_t)16383);
    memset((void*)L, 0, sizeof(Lane) * lanes);
    Acc* acc = (Acc*)aligned_alloc(16384, (sizeof(Acc) * lanes * slots * 2 + 16383) & ~(size_t)16383);
    std::vector<int> turn(lanes);

    for (int at = first; at < (int)lines.size() && at < last; at += step) {
        const std::string& line = lines[at];
        const size_t semi = line.find(';');
        BPos root = parse_fen(line.substr(0, semi));
        std::vector<u64> keys;
        for (size_t i = semi + 1; semi != std::string::npos && i < line.size();) {
            size_t e = line.find_first_of(" \n", i);
            if (e == std::string::npos) e = line.size();
            if (e > i) {
                const std::string want = line.substr(i, e - i);
                u16 buf[256];
                const int n = gen(root, false, 0, buf);
                bool found = false;
                for (int k = 0; k < n && !found; k++)
                    if (uci(buf[k]) == want) { BPos d; make(root, buf[k], d); keys.push_back(root.key); root = d; found = true; }
                if (!found) { fprintf(stderr, "bad move %s in line %d\n", want.c_str(), at); return 1; }
            }
            i = e + 1;
        }
        memset((void*)block.data(), 0, block.size() * sizeof(Slot));
        std::fill(hist.begin(), hist.end(), 0);
        std::fill(marks.begin(), marks.end(), 0);
        memset((void*)evals.data(), 0, evals.size() * sizeof(EvalPair));
        for (int i = 0; i < lanes * slots * 2; i++) acc[i].ok = false;
        std::vector<int> active, next, idle, ended;
        for (int i = lanes - 1; i >= (lazy ? lanes : 1); i--) idle.push_back(i);
        for (int i = 0; i < (lazy ? lanes : 1); i++) { lane_start(L + i, root, keys.data(), (int)keys.size(), 1); active.push_back(i); }
        for (int i = 0; i < lanes; i++) L[i].t.parent = -1;
        if (lazy) for (int i = 1; i < lanes; i++) {  // half the lanes on the next depth, a quarter one deeper...
            L[i].t.stagger = std::min(CTZ(i), stagger - 1);
        }
        double us = 0, busy = 0;
        u64 rounds = 0, nodes = 0, spawned = 0, killed = 0, starved = 0;
        done = 0;
        int best_score = 0;
        u32 best = L[0].R[0];
        net.rows = net.evals = net.rebuilt = 0;
        const auto began = std::chrono::steady_clock::now();
        printf("{\"i\":%d,\"it\":[", at);
        bool stop = false;
        std::vector<std::pair<int, int>> wanted;
        std::vector<int> asleep;
        while (!stop && !active.empty()) {
            us += t0 + t1 * active.size();
            busy += active.size();
            rounds++;
            next.clear(); ended.clear();
            for (int id : active) {
                Lane* l = L + id;
                if (tree_dead(L, l)) { l->t.epoch++; ended.push_back(id); killed++; nodes += l->nodes; l->nodes = 0; continue; }
                const u32 before = l->nodes;
                const int end = lane_step(l, g, block.data(), (shared ? hist.data() : hist.data() + hist_words * id) - g.o_hist, 1);
                nodes += l->nodes - before;
                if (l->rq) {
                    const BPos& q = l->P[l->rq_ply];
                    const int from = l->t.parent;
                    const int v = net.eval(acc + (size_t)id * slots * 2, from >= 0 ? acc + (size_t)from * slots * 2 : nullptr, slots, turn[id], q);
                    if (check) {
                        uint64_t pieces[2][6];
                        for (int c = 0; c < 2; c++) for (int k = 0; k < 6; k++) pieces[c][k] = of_kind(q, k) & side_of(q, c);
                        const int w = rn::evaluate(host.net, pieces, q.stm);
                        if (w != v) { fprintf(stderr, "net differs: %d %d\n", v, w); return 1; }
                    }
                    eval_store(evals.data(), g.eval_mask, q.key, v);
                    l->ev_key[l->ev_at & 1] = q.key; l->ev[l->ev_at++ & 1] = v;
                    l->rq = 0;
                }
                if (end == 1) { ended.push_back(id); l->nodes = 0; if (l->t.parent < 0) stop = true; }
                else next.push_back(id);
            }
            // between two steps: results to their parents, then new children into free lanes
            for (int id : ended) {
                Lane* l = L + id;
                if (l->t.parent >= 0 && l->phase != PH_COUNT) {
                    Lane* p = L + l->t.parent;
                    if (!tree_dead(L, l) && l->t.split_fp == -1 && l->fp == 0 && l->phase == PH_RETURN) {
                        tree_deliver(L, l);
                    }
                }
                l->phase = PH_COUNT;
                idle.push_back(id);
            }
            active.clear();
            for (int id : next) {
                Lane* l = L + id;
                if (l->t.out)
                    for (int k = 0; k < KIDS; k++) if (l->t.kid[k].state == K_WANTED) wanted.push_back({id, k});
                if (tree_waits(l)) asleep.push_back(id);
                else active.push_back(id);
            }
            size_t kept = 0;
            for (int id : asleep) {  // woken by a result, or because they are no longer wanted
                Lane* l = L + id;
                if (tree_waits(l) && !tree_dead(L, l)) asleep[kept++] = id;
                else active.push_back(id);
            }
            asleep.resize(kept);
            for (auto [id, k] : wanted) {
                if (idle.empty()) { starved++; break; }
                const int c = idle.back();
                idle.pop_back();
                tree_spawn(L, id, k, c);
                spawned++;
                active.push_back(c);
            }
            wanted.clear();
            for (int id = 0; id < (lazy ? lanes : 1); id++) {
                Lane* l = L + id;
                if (l->completed > done) {
                    done = l->completed; best = l->best_move; best_score = l->best_score;
                    printf("%s[%d,\"cp\",%d,%llu,\"%s\",%.4f]", done > 1 ? "," : "", done, best_score, (unsigned long long)nodes, uci(best).c_str(), us / 1e6);
                }
            }
            if (lazy) for (int id = 0; id < lanes; id++) {  // a depth another lane has finished is not worth finishing
                Lane* l = L + id;
                if (l->completed >= done && l->D > done) continue;
                l->completed = l->D = done; l->best_move = best; l->best_score = best_score;
                l->fp = 0; l->phase = PH_ROOT; l->null_idx = 0; l->t.ndefer = 0;
                Frame& f = l->F[0];
                for (int i = 0; i < f.n; i++) if (l->R[i] == best) std::swap(l->R[i], l->R[0]);
            }
            if (us >= limit * 1e6 || nodes >= max_nodes) stop = true;
        }
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        printf("],\"bm\":\"%s\",\"s\":%.4f,\"nodes\":%llu,\"rounds\":%llu,\"busy\":%.1f,\"spawned\":%llu,\"killed\":%llu,\"starved\":%llu,\"evals\":%llu,\"rows\":%.1f,\"wall\":%.1f}\n",
               uci(best).c_str(), us / 1e6, (unsigned long long)nodes, (unsigned long long)rounds, busy / rounds, (unsigned long long)spawned,
               (unsigned long long)killed, (unsigned long long)starved, (unsigned long long)net.evals, (double)net.rows / std::max<u64>(net.evals, 1), wall);
        fflush(stdout);
        // leftovers of this position must not answer to the next one
        for (int i = 0; i < lanes; i++) { L[i].t.epoch++; L[i].t.parent = -1; L[i].t.out = L[i].t.done = 0; L[i].t.split_fp = -1; }
    }
}
