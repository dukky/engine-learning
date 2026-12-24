// One game's search on a simulated card: the real search (tree_lane.h) and the real net, in lanes that all take one
// pass a round. A round costs t0 + t1 * (lanes at work) microseconds, the card's own law. Everything a lane learns
// goes into one shared hash table; histories are shared or private.
//   sim NET POSITIONS [name=value ...]     prints a JSON line a position
#include <chrono>
#include <cstring>
#include <array>
#include <deque>
#include <memory>
#include <unordered_map>
#include <string>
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

// The card as the CPU's helper. The CPU's search is one fast lane. Nodes where it goes from more than `fhi` plies to
// flo..fhi are its frontier; an iteration later it will most likely want each of them again, a ply deeper. So the
// card's lanes search them that deep beforehand, in the order they were met, into the shared table.
struct Rec {
    BPos pos;
    std::vector<u64> keys;  // game and line before the position
    int ngame, null_idx, ply, se[3], prev, alpha, beta, depth, queued, got, allow, known, cut, xs;
};
static std::vector<Rec> recs;
static std::unordered_map<u64, int> rec_at;
static std::deque<int> queue;
static int flo = 5, fhi = 7, ahead = 1;
static int cover_fp = -1, cover_kind;  // the topmost node of an earlier frontier the CPU is below now
static u64 under[6];
static u64 why[8][3], met, met_known, met_cut, met_deep;
// Could the CPU's next frontier be foretold? For every zero-window node: how deep it was wanted when last met.
static bool foretell = false;
static std::unordered_map<u64, std::pair<int, int>> last_met;  // depth, 1 if it failed high (from the table, when known)
static u64 nodes_by[9], front_by[8];
static int in_fp = -1, in_kind;
void rg::note(const Lane* L, const Cfg& g, const Frame& f, const BPos& cur, int fp, u64 e) {
    const int depth = f.depth;
    if (foretell) {
        if (fp <= in_fp) in_fp = -1;  // a new node in that place
        if (f.beta - f.alpha > 1 || depth < 2) return;
        const auto old = last_met.find(cur.key);
        if (in_fp < 0 && depth <= fhi) {
            in_fp = fp;
            in_kind = f.ex ? 7 : old == last_met.end() ? 0 : std::min(1 + std::max(depth - old->second.first, 0), 6);
            front_by[in_kind]++;
        }
        if (!f.ex) last_met[cur.key] = {depth, 0};
        return;
    }
    if (fp <= cover_fp) cover_fp = -1;
    if (f.ex || f.beta - f.alpha > 1 || depth < flo) return;
    if (const auto old = rec_at.find(cur.key); old != rec_at.end() && recs[old->second].depth < depth) {
        if (cover_fp < 0 || fp <= cover_fp) {
            const Rec& o = recs[old->second];
            const u64 a = g.aid ? tt_probe(g, g.aid, cur.key) : 0;
            const int b = e_bound(a), s = e_score(a);
            cover_fp = fp;
            cover_kind = o.queued < depth ? 1 : o.got < depth ? 2 : !a ? 3 : e_depth(a) < depth ? 4 : 5;
            (void)b; (void)s;
        }
        why[std::min(depth - recs[old->second].depth, 7)][recs[old->second].got >= depth ? 2 : recs[old->second].queued >= depth ? 1 : 0]++;
        met_known++;  // a node of an earlier frontier, wanted deeper now
        if (e && e_depth(e) >= depth - (!(u16)e && depth >= 4)) {
            met_deep++;
            const int s = from_tt(e_score(e), f.ply), b = e_bound(e);
            met_cut += b == EXACT || (b == LOWER && s >= f.beta) || (b == UPPER && s <= f.alpha);
        }
    }
    if (depth > fhi || (fp && L->F[fp - 1].depth <= fhi)) return;
    met++;
    auto [it, fresh] = rec_at.try_emplace(cur.key, (int)recs.size());
    if (fresh) recs.emplace_back(), recs.back().queued = recs.back().got = 0;
    Rec& r = recs[it->second];
    r.pos = cur; r.ngame = L->ngame; r.null_idx = L->null_idx; r.ply = f.ply;
    r.keys.assign(L->K, L->K + L->ngame + f.ply);
    for (int i = 0; i < 3; i++) r.se[i] = f.ply > i ? L->se[f.ply - 1 - i] : NO_EVAL;
    r.prev = f.prev; r.alpha = f.alpha; r.beta = f.beta; r.depth = depth; r.allow = f.allow_null; r.known = f.known != 0; r.cut = f.cut; r.xs = f.xs;
    for (int d = depth + 1; d <= depth + ahead; d++)
        if (r.queued < d) { r.queued = d; queue.push_back(it->second * 8 + (d - depth)); }
}
static void start_job(Lane* C, const Rec& r, int depth, int shift) {
    C->age = 1; C->ngame = r.ngame; C->null_idx = r.null_idx;
    C->P[r.ply] = r.pos;
    for (int i = 0; i < r.ngame + r.ply; i++) { C->K[i] = r.keys[i]; C->KT[i] = (u16)(r.keys[i] >> 48); }
    C->K[r.ngame + r.ply] = r.pos.key; C->KT[r.ngame + r.ply] = (u16)(r.pos.key >> 48);
    for (int i = 0; i < 3 && i < r.ply; i++) C->se[r.ply - 1 - i] = r.se[i];
    memset(C->kill, 0, sizeof C->kill);
    Frame f = {};
    f.mode = M_NEG; f.depth = (short)(depth - r.known); f.alpha = r.alpha + shift; f.beta = r.beta + shift; f.ply = (u8)r.ply;
    f.prev = (u16)r.prev; f.allow_null = r.allow; f.known = (signed char)r.known; f.cut = r.cut; f.xs = r.xs; f.est = -32768;
    C->F[0] = f;
    C->fp = 0; C->phase = PH_ENTER; C->ret = 0; C->nodes = 0; C->overflow = 0; C->rq = 0; C->max_fp = C->max_arena = 0;
    C->ev_key[0] = C->ev_key[1] = 0;
    TreePart& t = C->t;
    for (int i = 0; i < KIDS; i++) t.kid[i].state = K_FREE;
    t.out = t.done = t.news = 0; t.parent = -2; t.stagger = t.ndefer = t.red = t.record = t.next = 0;
}

// Small searches under a best-first top tree. Every leaf of the top tree has the score of a search of `leaf` plies.
// A free lane goes down from the root along the best move by minimax, where each search still running below a move
// counts as `spread` centipawns against it, and opens the leaf it reaches: one new search for each legal move.
struct Top {
    BPos pos;
    int parent, first = -1, n = 0, value = 0, running = 0, depth;  // value: for the side to move; running: searches below
    bool known = false;
    u16 mv;
};
static std::vector<Top> top;
static void top_back(int at) {  // new minimax values up to the root
    for (; at >= 0; at = top[at].parent) {
        Top& t = top[at];
        if (t.first < 0) continue;
        int best = -INF;
        bool all = true;
        for (int i = t.first; i < t.first + t.n; i++) { if (top[i].known) best = imax(best, -top[i].value); else all = false; }
        if (best > -INF && (all || best > t.value)) t.value = best;  // until all are known the old score is a floor
    }
}
static int top_pick(int spread) {
    int at = 0;
    while (top[at].first >= 0) {
        const Top& t = top[at];
        int best = -1, bs = -2 * INF;
        for (int i = t.first; i < t.first + t.n; i++) {
            if (!top[i].known && top[i].first < 0) continue;  // its search is running
            const int s = -top[i].value - spread * top[i].running;
            if (s > bs) { bs = s; best = i; }
        }
        if (best < 0) return -1;
        at = best;
    }
    return top[at].known || !at ? at : -1;
}

#include "common_sim.h"
int main(int argc, char** argv) {
    int lanes = 4096, first = 0, last = 1000000, step = 1, tt = 20, split = 0, cutk = 1, eager = 0, mark = 0, open = 3, spec_null = 0, late = 0, passes = 1, roots = 1, help = 0, delta = 0, apart = 0, batch = 0, leaf = 6, spread = 5, lazy = 0, shared = 1, stagger = 4, maxd = 60, slots = 4;
    double cpu = 2.75e6, t0 = 134, t1 = 0.0456, limit = 1.0, max_nodes = 1e12;
    bool check = false;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        const size_t e = a.find('=');
        const double v = atof(a.c_str() + e + 1);
        a = a.substr(0, e);
#define ARG(x) else if (a == #x) x = (decltype(x))v;
        if (a == "check") check = v != 0;
        ARG(lanes) ARG(first) ARG(last) ARG(step) ARG(tt) ARG(split) ARG(cutk) ARG(eager) ARG(mark) ARG(open) ARG(spec_null) ARG(late) ARG(passes) ARG(roots) ARG(help) ARG(apart) ARG(batch) ARG(leaf) ARG(spread) ARG(delta) ARG(flo) ARG(fhi) ARG(ahead) ARG(cpu) ARG(lazy) ARG(shared) ARG(stagger) ARG(maxd) ARG(slots)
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
    g.split = split; g.cutk = cutk; g.eager = eager; g.mark = mark; g.open = open; g.spec_null = spec_null; g.late = late;
    if (lazy) roots = lanes;
    std::vector<u32> marks(MARKS);
    g.marks = marks.data();
    int free_lanes = lanes;
    g.free_lanes = &free_lanes; g.reserve = lanes / 4;
    int done = 0;
    if (roots > 1) g.done_depth = &done;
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
    std::vector<short> cpu_hist(hist_words);
    std::vector<Slot> block((size_t)4 << tt), aid(apart ? (size_t)4 << tt : 0);
    if (apart) g.aid = aid.data();
    Slot* card_tt = apart ? aid.data() : block.data();
    std::vector<short> hist(hist_words * (shared ? 1 : lanes));
    Lane* L = (Lane*)aligned_alloc(16384, (sizeof(Lane) * lanes + 16383) & ~(size_t)16383);
    memset((void*)L, 0, sizeof(Lane) * lanes);
    Acc* acc = (Acc*)aligned_alloc(16384, (sizeof(Acc) * lanes * slots * 2 + 16383) & ~(size_t)16383);
    std::vector<int> turn(lanes), job_rec(lanes), job_depth(lanes), job_try(lanes);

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
        memset((void*)aid.data(), 0, aid.size() * sizeof(Slot));
        L[0].t.aided = 0;
        std::fill(hist.begin(), hist.end(), 0);
        std::fill(cpu_hist.begin(), cpu_hist.end(), 0);
        recs.clear(); rec_at.clear(); queue.clear(); met = met_known = met_cut = met_deep = 0;
        u64 jobs = 0, useless = 0, late_jobs = 0;
        double cpu_owed = 0;
        std::fill(marks.begin(), marks.end(), 0);
        memset((void*)evals.data(), 0, evals.size() * sizeof(EvalPair));
        for (int i = 0; i < lanes * slots * 2; i++) acc[i].ok = false;
        std::vector<int> active, next, idle, ended;
        for (int i = lanes - 1; i >= roots; i--) idle.push_back(i);
        std::vector<int> todo;  // top nodes waiting for a lane
        if (batch) {
            top.clear(); top.emplace_back(); top[0].pos = root; top[0].parent = -1; top[0].depth = 0; top[0].value = -INF; top[0].known = true;
            idle.push_back(0);
            lane_start(L, root, keys.data(), (int)keys.size(), 1);
        }
        else for (int i = 0; i < roots; i++) { lane_start(L + i, root, keys.data(), (int)keys.size(), 1); active.push_back(i); }
        for (int i = 0; i < lanes; i++) L[i].t.parent = -1;
        if (!lazy) for (int i = 1; i < roots; i++) L[i].t.next = i + 1;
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
        std::deque<std::array<int, 3>> wanted;  // lane, child, serial number of that child
        std::vector<int> asleep;
        auto fill = [&] {  // give the free lanes work
            while (batch && !idle.empty()) {
                if (todo.empty()) {
                    const int at = top_pick(spread);
                    if (at < 0) break;
                    u16 buf[256];
                    const BPos p = top[at].pos;
                    const int n = gen(p, false, 0, buf);
                    if (!n || top[at].depth > 60 || (at && (p.hm >= 100 || insufficient(p)))) { top[at].known = true; top[at].running += 1000; break; }
                    const int first = (int)top.size();
                    top[at].first = first; top[at].n = n;
                    for (int k = 0; k < n; k++) {
                        Top t;
                        make(p, buf[k], t.pos);
                        t.parent = at; t.mv = buf[k]; t.depth = top[at].depth + 1;
                        top.push_back(t);
                        todo.push_back(first + k);
                    }
                    for (int a = at; a >= 0; a = top[a].parent) top[a].running += n;
                }
                const int at = todo.back();
                todo.pop_back();
                Rec r;
                r.pos = top[at].pos; r.ngame = (int)keys.size(); r.null_idx = 0; r.ply = top[at].depth;
                std::vector<u64> line;
                for (int a = top[at].parent; a >= 0; a = top[a].parent) line.push_back(top[a].pos.key);
                r.keys = keys;
                r.keys.insert(r.keys.end(), line.rbegin(), line.rend());
                r.se[0] = r.se[1] = r.se[2] = NO_EVAL;
                r.prev = top[at].mv; r.alpha = -MATE; r.beta = MATE; r.depth = leaf; r.allow = 1; r.known = in_check(r.pos); r.cut = 0; r.xs = 0;
                const int c = idle.back();
                idle.pop_back();
                if (r.ngame + r.ply > RG_GAME + 60) { r.keys.erase(r.keys.begin(), r.keys.begin() + 40); r.ngame -= 40; }
                start_job(L + c, r, leaf, 0);
                job_rec[c] = at;
                for (int i = 0; i < slots * 2; i++) acc[(size_t)c * slots * 2 + i].ok = false;
                active.push_back(c);
                jobs++;
            }
        };
        fill();
        while (!stop && !active.empty()) {
            double work = 0;
            busy += active.size();
            rounds++;
            next.clear(); ended.clear();
            for (int id : active) {
                Lane* l = L + id;
                if (help && !id) { next.push_back(0); continue; }
                if (tree_dead(L, l)) { ended.push_back(id); killed++; nodes += l->nodes; l->nodes = 0; continue; }
                const u32 before = l->nodes;
                const int end = lane_step(l, g, card_tt, (shared ? hist.data() : hist.data() + hist_words * id) - g.o_hist, passes);
                nodes += l->nodes - before;
                work += l->t.used;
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
                if (end == 1) { ended.push_back(id); l->nodes = 0; if (l->t.parent == -1) stop = true; }
                else next.push_back(id);
            }
            const double round_us = t0 + t1 * work;
            us += round_us;
            if (help) {  // the CPU's share of this round, then new work for lanes without any
                L->t.record = help > 1;
                foretell = help == 9;
                cpu_owed += round_us * 1e-6 * cpu;
                while (cpu_owed > 0) {
                    const u32 before = L->nodes;
                    if (lane_step(L, g, block.data(), cpu_hist.data() - g.o_hist, 1) == 1) { stop = true; break; }
                    cpu_owed -= L->nodes - before;
                    if (in_fp >= 0 && L->fp < in_fp) in_fp = -1;
                    nodes_by[in_fp < 0 ? 8 : in_kind] += L->nodes - before;
                    if (L->fp < cover_fp) cover_fp = -1;
                    under[cover_fp < 0 ? 0 : cover_kind] += L->nodes - before;
                    nodes += L->nodes - before;
                    if (L->rq) {
                        const BPos& q = L->P[L->rq_ply];
                        const int v = net.eval(acc, nullptr, slots, turn[0], q);
                        eval_store(evals.data(), g.eval_mask, q.key, v);
                        L->ev_key[L->ev_at & 1] = q.key; L->ev[L->ev_at++ & 1] = v;
                        L->rq = 0;
                    }
                }
            }
            // between two steps: results to their parents, then new children into free lanes
            for (int id : ended) {
                Lane* l = L + id;
                if (l->t.parent >= 0 && l->phase != PH_COUNT) {
                    if (!tree_dead(L, l) && l->fp == 0 && l->phase == PH_RETURN) {
                        tree_deliver(L, l);
                    }
                }
                tree_end(l);
                l->phase = PH_COUNT;
                if (l->t.parent == -2 && batch) {
                    const int at = job_rec[id];
                    top[at].value = l->ret; top[at].known = true;
                    for (int a = top[at].parent; a >= 0; a = top[a].parent) top[a].running--;
                    top_back(top[at].parent);
                }
                else if (l->t.parent == -2) {  // a node without a best move was searched a ply less deep: once more
                    Rec& r = recs[job_rec[id]];
                    const u64 e = tt_probe(g, card_tt, r.pos.key);
                    if (e && (u16)e && e_depth(e) < job_depth[id] && job_try[id]++ < 1) {
                        start_job(l, r, job_depth[id], l->F[0].alpha - r.alpha);
                        next.push_back(id);
                        continue;
                    }
                    r.got = std::max(r.got, job_depth[id]);
                }
                idle.push_back(id);
            }
            active.clear();
            for (int id : next) {
                Lane* l = L + id;
                if (l->t.out)
                    for (int k = 0; k < KIDS; k++) if (l->t.kid[k].state == K_WANTED) { wanted.push_back({id, k, l->t.kid[k].serial}); l->t.kid[k].state = K_ASKED; }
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
            while (!wanted.empty()) {
                if (idle.empty()) { starved++; break; }
                const auto [id, k, serial] = wanted.front();
                wanted.pop_front();
                if (L[id].t.kid[k].serial != serial || L[id].t.kid[k].state != K_ASKED) continue;
                const int c = idle.back();
                idle.pop_back();
                tree_spawn(L, id, k, c);
                spawned++;
                active.push_back(c);
            }
            free_lanes = (int)idle.size();
            if (batch) {
                fill();
                int b = -1;
                for (int i = top[0].first; i < top[0].first + top[0].n; i++) if (top[i].known && (b < 0 || top[i].value < top[b].value)) b = i;
                if (b >= 0) { best = top[b].mv; best_score = -top[b].value; }
                L[0].completed = 0;
            }
            while (help && !queue.empty() && !idle.empty()) {
                const int at_rec = queue.front() >> 3;
                const Rec& r = recs[at_rec];
                const int depth = r.depth + (queue.front() & 7);
                queue.pop_front();
                const u64 e = tt_probe(g, card_tt, r.pos.key);
                int shift = 0;
                if (e) {
                    const int s = from_tt(e_score(e), r.ply), b = e_bound(e);
                    if (e_depth(e) >= depth && (b == EXACT || (b == LOWER && s >= r.beta) || (b == UPPER && s <= r.alpha))) { useless++; continue; }
                    shift = b == LOWER && s >= r.beta ? delta : b == UPPER && s <= r.alpha ? -delta : 0;
                }
                const int c = idle.back();
                idle.pop_back();
                start_job(L + c, r, depth, shift);
                job_rec[c] = at_rec; job_depth[c] = depth; job_try[c] = 0;
                for (int i = 0; i < slots * 2; i++) acc[(size_t)c * slots * 2 + i].ok = false;
                active.push_back(c);
                jobs++;
            }
            for (int id = 0; id < roots; id++) {
                Lane* l = L + id;
                if (l->completed > done) {
                    done = l->completed; best = l->best_move; best_score = l->best_score;
                    printf("%s[%d,\"cp\",%d,%llu,\"%s\",%.4f]", done > 1 ? "," : "", done, best_score, (unsigned long long)nodes, uci(best).c_str(), us / 1e6);
                }
            }
            int deepest = 0;
            if (roots > 1) for (int id = 0; id < roots; id++) deepest = std::max(deepest, L[id].D);
            if (roots > 1) for (int id = 0; id < roots; id++) {  // a depth another lane has finished is not worth finishing
                Lane* l = L + id;
                if (!lazy) {
                    if (done > l->completed && l->D > done) { l->best_score = best_score; l->best_move = best; }
                    if (l->phase != PH_ROOT) l->t.next = deepest + 1;
                }
                if (l->D > done || (l->completed == l->D && l->D == done)) continue;
                tree_end(l);
                l->completed = l->D = done; l->best_move = best; l->best_score = best_score;
                l->fp = 0; l->phase = PH_ROOT; l->null_idx = 0; l->t.ndefer = 0;
                Frame& f = l->F[0];
                for (int i = 0; i < f.n; i++) if (l->R[i] == best) std::swap(l->R[i], l->R[0]);
            }
            if (us >= limit * 1e6 || nodes >= max_nodes) stop = true;
        }
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        if (help > 2) for (int i = 1; i < 8; i++) fprintf(stderr, "wanted %d deeper: no job %llu, job not done %llu, done %llu\n", i, why[i][0], why[i][1], why[i][2]);
        if (help == 9) {
            fprintf(stderr, "nodes below the frontier, by how much deeper the frontier node was wanted than when last met: never met %llu;", nodes_by[0]);
            for (int i = 1; i < 7; i++) fprintf(stderr, " %d: %llu", i - 1, nodes_by[i]);
            fprintf(stderr, "; in a singular test %llu; above %llu\nfrontier nodes: never met %llu;", nodes_by[7], nodes_by[8], front_by[0]);
            for (int i = 1; i < 7; i++) fprintf(stderr, " %d: %llu", i - 1, front_by[i]);
            fprintf(stderr, "; singular %llu\n", front_by[7]);
            memset(nodes_by, 0, sizeof nodes_by); memset(front_by, 0, sizeof front_by); last_met.clear(); in_fp = -1;
        }
        if (help > 2) fprintf(stderr, "CPU nodes: not below a known node %llu; below one: deeper than any job %llu, job not done %llu, no entry left %llu, entry too shallow %llu, entry of no use %llu; cut by the helper %d times\n",
                              under[0], under[1], under[2], under[3], under[4], under[5], L->t.aided);
        memset(under, 0, sizeof under); cover_fp = -1;
        memset(why, 0, sizeof why);
        if (help) printf("],\"cpu_nodes\":%u,\"jobs\":%llu,\"useless\":%llu,\"queue\":%zu,\"met\":%llu,\"known\":%llu,\"deep\":%llu,\"cut\":%llu,\"aided\":%d,\"x\":[", L->nodes, (unsigned long long)jobs, (unsigned long long)useless, queue.size(), (unsigned long long)met, (unsigned long long)met_known, (unsigned long long)met_deep, (unsigned long long)met_cut, L->t.aided);
        printf("],\"bm\":\"%s\",\"s\":%.4f,\"nodes\":%llu,\"rounds\":%llu,\"busy\":%.1f,\"spawned\":%llu,\"killed\":%llu,\"starved\":%llu,\"evals\":%llu,\"rows\":%.1f,\"wall\":%.1f}\n",
               uci(best).c_str(), us / 1e6, (unsigned long long)nodes, (unsigned long long)rounds, busy / rounds, (unsigned long long)spawned,
               (unsigned long long)killed, (unsigned long long)starved, (unsigned long long)net.evals, (double)net.rows / std::max<u64>(net.evals, 1), wall);
        fflush(stdout);
        // leftovers of this position must not answer to the next one
        for (int i = 0; i < lanes; i++) { tree_end(L + i); L[i].t.parent = -1; }
    }
}
