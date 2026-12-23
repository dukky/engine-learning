// Evaluation and fixed-node alpha-beta search; included after chess.h by both the CPU and GPU builds.
#ifndef SEARCH_H
#define SEARCH_H

// ---- evaluation: material + a table-free piece-square score, integers only ----
INL int pst_score(int pt, int c, int sq) {
    int f = sq & 7, r = sq >> 3; if (c) r = 7 - r;
    int cf = f < 4 ? f : 7 - f, cr = r < 4 ? r : 7 - r, cen = cf + cr;
    switch (pt) {
        case PAWN: return 100 + 6 * (r - 1) * (r > 0) + 2 * cf + (r == 6 ? 40 : 0);
        case KNIGHT: return 320 + 7 * cen - (r == 0 ? 15 : 0);
        case BISHOP: return 330 + 3 * cen;
        case ROOK: return 500 + (r == 6 ? 20 : 0) + cf;
        case QUEEN: return 900 + cen;
        default: return (r == 0 ? 12 : 0) - 5 * cen;
    }
}
INL int eval_stm(const TH Pos& p) {
#ifdef EVAL_FAST
    return (p.stm ? -1 : 1) * (int)(POPC(p.col[0]) - POPC(p.col[1]));
#endif  // centipawns from the side to move's view
    int s[2] = {0, 0};
    for (int c = 0; c < 2; c++)
        for (int pt = 0; pt < 6; pt++) {
            u64 b = p.bb[pt] & p.col[c];
            while (b) { s[c] += pst_score(pt, c, CTZ(b)); b &= b - 1; }
        }
    return (p.stm ? s[1] - s[0] : s[0] - s[1]) + 8;
}

// ---- search ----
#ifndef S_MAXPLY
#define S_MAXPLY 48
#endif
#ifndef S_MVCAP
#define S_MVCAP 3072
#endif
#define S_INF 32000
#define S_MATE 30000

struct Frame { int alpha, beta, best, dep, base, n, idx, legal; u16 cur, bestmv, killer; u8 qs, chk; };
#ifdef __METAL_VERSION__
struct SearchResult { u32 move; int score; u32 nodes; int depth; };
#endif

INL int mvv_lva(const TH Pos& p, u16 m) {
    int fl = MV_FL(m), v = 0;
    if (fl == 5) v = PAWN; else if (fl == 4 || fl >= 12) v = piece_at(p, MV_TO(m));
    int a = piece_at(p, MV_FROM(m)), s = 0;
    if (fl == 4 || fl == 5 || fl >= 12) s = 10000 + v * 16 - a;
    if (fl >= 8) s += (fl & 3) == 3 ? 9000 : 0;
    return s;
}

// Resumable lane: the whole search state lives in LaneMem (device memory on the GPU), so a
// lane can run a slice of nodes, yield, and be resumed by a later dispatch; a finished lane
// is refilled with a new position by the kernel.
struct LaneMem {
    Pos st[S_MAXPLY + 2];
    Frame F[S_MAXPLY + 1];
    u16 mv[S_MVCAP]; short sc[S_MVCAP];
    Pos root, cur;
    SearchResult res;
    int ply, ret, phase, D, aborted, finished, state, item, max_depth, evalres, fused;
    u32 nodes, node_limit, pv_move, pad;
};

#include "net.h"

struct NetReq { u32 type, ply, stm, lo, hi, n; };  // type 0 none, 1 accumulator update, 2 net dot

template <class LP, class WP, class AP>
INL void search_init(LP L, const TH Pos& root, u32 node_limit, int max_depth, WP W, AP A) {
    for (int i = 0; i <= S_MAXPLY; i++) L->F[i].killer = 0;
    L->root = root; L->cur = root;
    L->res.move = 0; L->res.score = 0; L->res.nodes = 0; L->res.depth = 0;
    L->ply = 0; L->ret = 0; L->phase = 0; L->D = 1; L->aborted = 0; L->finished = 0; L->evalres = 0; L->fused = 0;
    L->nodes = 0; L->node_limit = node_limit; L->max_depth = max_depth; L->pv_move = 0;
    L->F[0].alpha = -S_INF; L->F[0].beta = S_INF; L->F[0].dep = 1;
#if NETW > 0
    net_refresh(A, W, root);
#endif
}

#ifdef __METAL_VERSION__
// Cooperative net work: every lane of a SIMD group serves, in turn, each lane's pending
// request, 32 lanes sharing the NETW elements (coalesced weight-row reads).
template <class WP, class AP>
INL void net_service(TH NetReq& rq, TH int& evalres, WP W, AP ABASE, uint gid, uint lane) {
#if NETW > 0
#if NET_MODE == 2   // each lane serves its own request
    if (rq.type != 0) {
        AP par = ABASE + (size_t)gid * NET_ACC_STRIDE + rq.ply * 2 * NETW;
        int v = net_vec_range(par, par + 2 * NETW, W, rq.type, rq.lo, rq.hi, rq.n, (int)rq.stm, 0u, 1u);
        if (rq.type != 1) evalres = net_term(v);
    }
#else   // the SIMD group serves its lanes' requests one by one
    simd_vote::vote_t m = static_cast<simd_vote::vote_t>(simd_ballot(rq.type != 0));
    while (m) {
        uint j = (uint)ctz(m); m &= m - 1;
        uint w0 = simd_broadcast(rq.type | (rq.n << 4) | (rq.stm << 8) | (rq.ply << 12), (ushort)j);
        uint lo = simd_broadcast(rq.lo, (ushort)j), hi = simd_broadcast(rq.hi, (ushort)j);
        uint type = w0 & 15, n = (w0 >> 4) & 15, stm = (w0 >> 8) & 15, ply = w0 >> 12;
        AP par = ABASE + (size_t)(gid - lane + j) * NET_ACC_STRIDE + ply * 2 * NETW;
        int s = 0;
#if NET_MODE == 1
        s = net_vec_range(par, par + 2 * NETW, W, type, lo, hi, n, (int)stm, lane, 32u);
#else
        if (type == 1) acc_apply_range(par, par + 2 * NETW, W, lo, hi, n, lane, 32u);
        else if (type == 3) s = acc_apply_dot_range(par, par + 2 * NETW, W, lo, hi, n, (int)stm, lane, 32u);
        else s = net_dot_range(par, (int)stm, W, lane, 32u);
#endif
        s = simd_sum(s);
        if (lane == j && type != 1) evalres = net_term(s);
        simdgroup_barrier(mem_flags::mem_device);
    }
#endif
    rq.type = 0;
#endif
}
#else
template <class WP, class AP>
INL void net_service(NetReq& rq, int& evalres, WP W, AP A, u32, u32) {
#if NETW > 0
    if (rq.type == 1 || rq.type == 3) {
        acc_apply_cpu(A + rq.ply * 2 * NETW, A + (rq.ply + 1) * 2 * NETW, W, rq.lo, rq.hi, rq.n);
        if (rq.type == 3) evalres = net_term(net_dot_cpu(A + (rq.ply + 1) * 2 * NETW, (int)rq.stm, W));
    } else if (rq.type == 2) evalres = net_term(net_dot_cpu(A + rq.ply * 2 * NETW, (int)rq.stm, W));
    rq.type = 0;
#endif
}
#endif

#ifdef __METAL_VERSION__
#define SEARCH_STATIC(p) eval_stm(p)
#else
#define SEARCH_STATIC(p) (evaluator ? evaluator->score() : eval_stm(p))
#endif

// Runs up to `slice` more nodes; returns true when the search is finished (result in L->res).
// Iterative deepening to a node budget. Plain alpha-beta, check extension,
// MVV-LVA + one killer, quiescence on captures. No transposition table.
// On the GPU all 32 lanes of a SIMD group stay in the loop together (for the cooperative net
// service); `alive` is false for padding lanes that only help.
template <class LP, class WP, class AP>
INL bool search_step(LP L, u32 slice, WP W, AP ABASE, u32 gid, u32 lane, bool alive
#ifndef __METAL_VERSION__
                     , CpuEval* evaluator = nullptr
#endif
) {
    bool active = alive && !L->finished;
    int ply = 0, ret = 0, phase = 0, D = 0, evalres = 0, fused = 0;
    u32 nodes = 0, node_limit = 0;
    bool aborted = false, finished = false;
    Pos cur = {};
    u16 pv_move = 0;
    if (alive) {
        ply = L->ply; ret = L->ret; phase = L->phase; D = L->D; evalres = L->evalres;
        nodes = L->nodes; node_limit = L->node_limit; aborted = L->aborted;
        cur = L->cur; fused = L->fused; pv_move = (u16)L->pv_move;
    }
    u32 start = nodes;
    NetReq rq; rq.type = 0; rq.ply = 0; rq.stm = 0; rq.lo = 0; rq.hi = 0; rq.n = 0;
    for (;;) {
        if (active) {
            if (phase == 0) {
                if (nodes - start >= slice) active = false;  // yield
                else if (nodes >= node_limit) { aborted = true; ret = 0; phase = 2; }
                else {
                    nodes++;
                    bool done = false;
                    bool had_fused = fused != 0; fused = 0;
                    if (ply > 0 && cur.hm >= 100 && !in_check(cur)) { ret = 0; done = true; }
                    else if (ply > 0) {
                        for (int k = 2; k <= cur.hm && k <= ply; k += 2)
                            if (L->st[ply - k].key == cur.key) { ret = 0; done = true; break; }
                    }
                    if (!done && ply >= S_MAXPLY) { ret = SEARCH_STATIC(cur); done = true; }
                    if (!done) {
                        bool chk = in_check(cur);
                        L->F[ply].chk = chk;
                        int dp = L->F[ply].dep;
                        if (chk && dp > 0) dp++;
                        L->F[ply].dep = dp;
                        L->F[ply].qs = dp <= 0;
                        L->F[ply].best = -S_INF; L->F[ply].bestmv = 0; L->F[ply].legal = 0;
                        if (dp <= 0 && !chk) {
#if NETW > 0
                            if (!had_fused) { rq.type = 2; rq.ply = ply; rq.stm = cur.stm; }
#endif
                            phase = 5;
                        } else phase = 6;
                    } else phase = 2;
                }
            } else if (phase == 5) {  // stand pat
                int stand = SEARCH_STATIC(cur);
#if NETW > 0
                stand += evalres;
#endif
                if (stand >= L->F[ply].beta) { ret = stand; phase = 2; }
                else {
                    L->F[ply].best = stand; if (stand > L->F[ply].alpha) L->F[ply].alpha = stand;
                    phase = 6;
                }
            } else if (phase == 6) {  // generate and score moves
                int b = ply == 0 ? 0 : L->F[ply - 1].base + L->F[ply - 1].n;
                L->F[ply].base = b;
                if (b + 256 > S_MVCAP) { ret = SEARCH_STATIC(cur); phase = 2; }
                else {
                    int cnt = gen_moves(cur, L->mv + b, L->F[ply].qs && !L->F[ply].chk);
                    L->F[ply].n = cnt; L->F[ply].idx = 0;
                    u16 kl = L->F[ply].killer;
                    for (int i = 0; i < cnt; i++) {
                        u16 m = L->mv[b + i]; int s = mvv_lva(cur, m);
                        if (s == 0 && m == kl) s = 5000;
                        if (ply == 0 && m == pv_move) s = 20000;
                        L->sc[b + i] = (short)s;
                    }
                    phase = 1;
                }
            } else if (phase == 1) {
                int b = L->F[ply].base, ix = L->F[ply].idx, cnt = L->F[ply].n;
                if (ix >= cnt) {
                    if ((!L->F[ply].qs || L->F[ply].chk) && L->F[ply].legal == 0)
                        ret = L->F[ply].chk ? -S_MATE + ply : 0;
                    else if (cur.hm >= 100 && ply > 0) ret = 0;
                    else ret = L->F[ply].best;
                    phase = 2;
                } else {
                    int bi = ix;
                    for (int i = ix + 1; i < cnt; i++) if (L->sc[b + i] > L->sc[b + bi]) bi = i;
                    u16 m = L->mv[b + bi]; short ss = L->sc[b + bi];
                    L->mv[b + bi] = L->mv[b + ix]; L->sc[b + bi] = L->sc[b + ix];
                    L->mv[b + ix] = m; L->sc[b + ix] = ss; L->F[ply].idx = ix + 1;
                    Pos child; make_move(cur, m, child);
                    if (legal_after(child, cur.stm)) {
                        L->F[ply].legal++;
                        if (cur.hm >= 100 && ply > 0) {
                            ret = 0; phase = 2;  // a legal evasion exists, so mate does not outrank the claim
                        } else {
                            L->F[ply].cur = m;
                            L->F[ply + 1].alpha = -L->F[ply].beta; L->F[ply + 1].beta = -L->F[ply].alpha;
                            L->F[ply + 1].dep = L->F[ply].dep - 1;
#if NETW > 0
                            fused = L->F[ply].dep - 1 <= 0;  // the child will stand-pat: evaluate it in the same pass
                            rq.type = fused ? 3 : 1; rq.ply = ply; rq.stm = child.stm; move_deltas(cur, m, rq.lo, rq.hi, rq.n);
#endif
#ifndef __METAL_VERSION__
                            if (evaluator) evaluator->push(m, child);
#endif
                            L->st[ply] = cur; cur = child;
                            ply++; phase = 0;
                        }
                    }
                }
            } else if (phase == 2) {
                if (ply == 0) {  // iteration finished
                    if (aborted) { finished = true; active = false; }
                    else {
                        L->res.move = L->F[0].bestmv; L->res.score = ret; L->res.depth = D; pv_move = L->F[0].bestmv;
                        if (!pv_move || ret > S_MATE - 100 || ret < -S_MATE + 100 || D >= L->max_depth) { finished = true; active = false; }
                        else {
                            D++; cur = L->root; L->F[0].alpha = -S_INF; L->F[0].beta = S_INF; L->F[0].dep = D;
                            phase = 0;
                        }
                    }
                } else {
                    ply--; cur = L->st[ply];
#ifndef __METAL_VERSION__
                    if (evaluator) evaluator->pop(cur);
#endif
                    ret = -ret; phase = 3;
                }
            } else {
                if (aborted) { ret = 0; phase = 2; }
                else {
                    if (ret > L->F[ply].best) { L->F[ply].best = ret; L->F[ply].bestmv = L->F[ply].cur; }
                    if (ret > L->F[ply].alpha) L->F[ply].alpha = ret;
                    if (L->F[ply].alpha >= L->F[ply].beta) {
                        if (mvv_lva(cur, L->F[ply].cur) == 0) L->F[ply].killer = L->F[ply].cur;
                        ret = L->F[ply].best; phase = 2;
                    } else phase = 1;
                }
            }
        }
        net_service(rq, evalres, W, ABASE, gid, lane);
#ifdef __METAL_VERSION__
        if (!simd_any(active)) break;
#else
        if (!active) break;
#endif
    }
    if (!alive) return true;
    L->ply = ply; L->ret = ret; L->phase = phase; L->D = D; L->nodes = nodes; L->aborted = aborted;
    L->cur = cur; L->pv_move = pv_move; L->evalres = evalres; L->fused = fused;
    if (finished) {
        if (L->res.depth == 0) {  // budget ran out inside depth 1: play the first legal move
            Pos r0 = L->root; u16 m0[256]; int k = gen_moves(r0, m0, false); Pos d;
            for (int i = 0; i < k; i++) { make_move(r0, m0[i], d); if (legal_after(d, r0.stm)) { L->res.move = m0[i]; break; } }
            L->res.score = 0;
        }
        L->res.nodes = nodes; L->finished = 1;
    }
    return L->finished != 0;
}
#undef SEARCH_STATIC
#ifndef __METAL_VERSION__
#include <vector>
// CPU reference / baseline: one lane run to completion (weights/accumulators thread-local).
INL SearchResult search_run(const Pos& root, u32 node_limit, int max_depth, const short* W,
                            CpuEval* evaluator = nullptr) {
    static thread_local LaneMem lane{};
    static thread_local std::vector<short> accum(NET_ACC_STRIDE);
    if (evaluator) evaluator->reset(root);
    search_init(&lane, root, node_limit, max_depth, W, accum.data());
    while (!search_step(&lane, 1u << 30, W, accum.data(), 0u, 0u, true, evaluator)) {}
    return lane.res;
}
#endif
#endif
