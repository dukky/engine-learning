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

// Search features, each a bit so either side of a match can have any set. 0 is the plain search.
#define F_TT 1      // private transposition table per lane
#define F_ORDER 2   // two killers, piece-to history, losing captures last
#define F_NULL 4    // null-move pruning
#define F_LMR 8     // late move reductions with principal variation search
#define F_RFP 16    // reverse futility pruning
#define F_QSEE 32   // no losing captures in quiescence
#define F_ASP 64    // aspiration windows
#define F_LMP 128   // late quiet moves skipped near the leaves
#define F_FUT 256   // quiet moves skipped when the static eval is far below alpha
#define F_SEEP 512  // moves that lose material skipped near the leaves
#define F_HIST 1024   // a position already seen in the game scores as a draw
#define F_IMP 2048    // prune and reduce less when the static eval is rising
#define F_IIR 4096    // one ply less where the table has no move
#define F_SEEL 8192   // in place of F_SEEP: only "a cheaper piece attacks the target square"
#define F_DELTA 16384 // quiescence skips captures that cannot reach alpha
#define F_HLMR 32768    // reduce less for moves with good history, more for bad
#define F_HP 65536      // quiet moves with bad history skipped near the leaves
#define F_CORR 131072   // a small table of (search score - static eval) by pawn structure corrects the eval
#define F_QKEEP 262144  // the table keeps deeper entries and also takes stand-pat cutoffs
#define CORR_SIZE 1024
#ifndef P_HLMR
#define P_HLMR 4000
#endif
#ifndef P_HP
#define P_HP 1500
#endif
#define F_PART 524288   // out of nodes mid-iteration: keep a better root move already found at the new depth
#define F_KEEP 1048576  // table and histories carry over to the same game's next move
#define F_CONT 2097152  // a second quiet history, keyed on the previous move as well (hashed, 4096 entries)
#define CONT_SIZE 4096
#ifndef P_SEEP_D
#define P_SEEP_D 4
#endif
#define GHIST 100
// Margins, settable at build time for tuning.
#ifndef P_RFP
#define P_RFP 80
#endif
#ifndef P_LMR_BASE
#define P_LMR_BASE 5
#endif
#ifndef P_LMR_DIV
#define P_LMR_DIV 5
#endif
#ifndef P_FUT
#define P_FUT 100
#endif
#ifndef P_FUT_D
#define P_FUT_D 90
#endif
#ifndef P_LMP
#define P_LMP 3
#endif
#ifndef P_ASP
#define P_ASP 30
#endif
// Keys of the positions played before the root, newest first.
struct GameKeys { u64 key[GHIST]; u32 n, slot; };  // slot: the game's index, plus SLOT_FRESH on its first search
#define SLOT_FRESH 0x80000000u
#ifndef TT_BITS
#define TT_BITS 12
#endif
#define TT_SIZE (1 << TT_BITS)
// An entry counts only for the search that wrote it (gen), so there is nothing to clear.
struct TTEntry { u32 key, gen; u16 move; short score; short depth, bound; };  // bound 1 lower, 2 upper, 3 exact
// stage of the child being searched: 0 full window, 1 reduced, 2 zero window, 3 null move
struct Frame { int alpha, beta, best, dep, base, n, idx, legal, se, alpha0; u16 cur, bestmv, killer, killer2, ttm; u8 qs, chk, stage, store; };
#ifdef DEVICE_BUILD
struct SearchResult { u32 move; int score; u32 nodes; int depth; };
#endif

INL int see_value(int pt) {
    return pt == PAWN ? 100 : pt == KNIGHT ? 320 : pt == BISHOP ? 330 : pt == ROOK ? 500 : pt == QUEEN ? 900 : 20000;
}
// Static exchange evaluation by swapping attackers off the target square: true if m wins at least thr.
INL bool see_ge(const TH Pos& p, u16 m, int thr) {
    int from = MV_FROM(m), to = MV_TO(m), fl = MV_FL(m);
    if (fl == 2 || fl == 3 || fl >= 8 || fl == 5) return 0 >= thr;  // castling, promotion, en passant: not examined
    int swap = (fl == 4 ? see_value(piece_at(p, to)) : 0) - thr;
    if (swap < 0) return false;
    swap = see_value(piece_at(p, from)) - swap;
    if (swap <= 0) return true;
    u64 occ = (p.col[0] | p.col[1]) & ~(BIT(from) | BIT(to));
    u64 target = BIT(to);
    u64 diag = p.bb[BISHOP] | p.bb[QUEEN], orth = p.bb[ROOK] | p.bb[QUEEN];
    u64 leapers = (pawn_att(target, 1) & p.bb[PAWN] & p.col[0]) | (pawn_att(target, 0) & p.bb[PAWN] & p.col[1]) |
                  (knight_att(target) & p.bb[KNIGHT]) | (king_att(target) & p.bb[KING]);
    int stm = p.stm, res = 1;
    for (;;) {
        stm ^= 1;
        u64 att = (leapers | (bishop_att(to, occ) & diag) | (rook_att(to, occ) & orth)) & occ;
        u64 mine = att & p.col[stm];
        if (!mine) break;
        res ^= 1;
        int pt = PAWN;
        while (pt < KING && !(mine & p.bb[pt])) pt++;
        if (pt == KING) return (att & p.col[stm ^ 1]) ? !res : res != 0;
        swap = see_value(pt) - swap;
        if (swap < res) break;
        u64 b = mine & p.bb[pt];
        occ &= ~(b & (0 - b));
    }
    return res != 0;
}
// The cheap exchange test: the piece would stand where an enemy piece worth less attacks it.
INL bool cheaply_lost(const TH Pos& p, u16 m) {
    int from = MV_FROM(m), to = MV_TO(m), fl = MV_FL(m);
    if (fl == 2 || fl == 3 || fl >= 8 || fl == 5) return false;
    int pt = piece_at(p, from);
    if (pt == PAWN || pt == KING) return false;
    if (fl == 4 && see_value(piece_at(p, to)) >= see_value(pt)) return false;
    u64 them = p.col[p.stm ^ 1], target = BIT(to);
    if (pawn_att(target, p.stm) & p.bb[PAWN] & them) return true;
    return (pt == ROOK || pt == QUEEN) && (knight_att(target) & p.bb[KNIGHT] & them);
}
INL bool is_quiet(u16 m) { int fl = MV_FL(m); return fl != 4 && fl != 5 && fl < 8; }
INL int ilog2i(int v) { int r = 0; while (v > 1) { v >>= 1; r++; } return r; }
INL void history_add(TH short& h, int bonus) { h = (short)(h + bonus - h * (bonus < 0 ? -bonus : bonus) / 8192); }

// context: piece*64+square of the move that led here; 0 at the root or after a null move
INL int cont_context(const TH Pos& p, u16 prev) { return prev ? (piece_at(p, MV_TO(prev)) + 1) * 64 + MV_TO(prev) : 0; }
INL int cont_slot(const TH Pos& p, int context, u16 m) {
    return (context * 157 + piece_at(p, MV_FROM(m)) * 64 + MV_TO(m) + p.stm * 2048) & (CONT_SIZE - 1);
}
INL u32 corr_slot(const TH Pos& p) {
    u64 w = p.bb[PAWN] & p.col[0], b = p.bb[PAWN] & p.col[1];
    u64 h = (w ^ (w >> 29)) * 0x9E3779B97F4A7C15ul + (b ^ (b >> 31)) * 0xD1B54A32D192ED03ul;
    return (u32)p.stm * CORR_SIZE + (u32)(h >> 54);
}
INL int mvv_lva(const TH Pos& p, u16 m) {
    int fl = MV_FL(m), v = 0;
    if (fl == 5) v = PAWN; else if (fl == 4 || fl >= 12) v = piece_at(p, MV_TO(m));
    int a = piece_at(p, MV_FROM(m)), s = 0;
    if (fl == 4 || fl == 5 || fl >= 12) s = 10000 + v * 16 - a;
    if (fl >= 8) s += (fl & 3) == 3 ? 9000 : 0;
    return s;
}

struct NetReq { u32 type, ply, stm, lo, hi, n; };  // type 0 none, 1 accumulator update, 2 net dot, 3 both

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
    u32 nodes, node_limit, pv_move, feat;
    u32 gen; int asp_alpha, asp_beta, asp_width;
    short hist[12 * 64];
    GameKeys game;
    short corr[2 * CORR_SIZE];
    short cont[CONT_SIZE];
    u32 ttslot;
#ifdef GPU_CUDA
    TTEntry tt[1];  // on an NVIDIA card every table is in the array of tables
#else
    TTEntry tt[TT_SIZE];
#endif
    NetReq rq;  // split mode: the request this lane is waiting on
};

// What a game keeps from move to move (F_KEEP) on a GPU, where any lane may take its next search; the
// table itself lives in a second array, TT_SIZE entries a game. On the CPU a thread plays one game at a
// time and its own lane holds all of it.
struct KeepState { u32 gen, pad; short hist[12 * 64]; short corr[2 * CORR_SIZE]; short cont[CONT_SIZE]; };

#include "net.h"

template <class LP, class WP, class AP>
INL void search_init(LP L, const TH Pos& root, u32 node_limit, int max_depth, u32 feat, WP W, AP A,
                     const DEV GameKeys* game = nullptr) {
    L->game.n = game ? game->n : 0;
    for (u32 i = 0; i < L->game.n; i++) L->game.key[i] = game->key[i];
    for (int i = 0; i <= S_MAXPLY; i++) { L->F[i].killer = 0; L->F[i].killer2 = 0; L->F[i].stage = 0; }
    L->feat = feat;
#ifndef KEEP_ONLY_HIST
    if (!(feat & F_KEEP))
#endif
        L->gen = L->gen + 1;
    bool clear = !(feat & F_KEEP);
#ifdef KEEP_ONLY_TT
    clear = true;
#endif
    if (clear) {
        if (feat & F_ORDER) for (int i = 0; i < 12 * 64; i++) L->hist[i] = 0;
        if (feat & F_CORR) for (int i = 0; i < 2 * CORR_SIZE; i++) L->corr[i] = 0;
        if (feat & F_CONT) for (int i = 0; i < CONT_SIZE; i++) L->cont[i] = 0;
    }
    L->root = root; L->cur = root;
    L->res.move = 0; L->res.score = 0; L->res.nodes = 0; L->res.depth = 0;
    L->ply = 0; L->ret = 0; L->phase = 0; L->D = 1; L->aborted = 0; L->finished = 0; L->evalres = 0; L->fused = 0;
    L->nodes = 0; L->node_limit = node_limit; L->max_depth = max_depth; L->pv_move = 0; L->rq.type = 0;
    L->F[0].alpha = -S_INF; L->F[0].beta = S_INF; L->F[0].dep = 1;
#if NETW > 0 && !defined(GPU_CUDA)  // on an NVIDIA card a warp does it: request type 4
    net_refresh(A, W, root);
#endif
}

// Starts a lane on a game's search from what the game has kept; returns the feature bits to use.
INL u32 keep_load(DEV LaneMem* L, const DEV KeepState* k, u32 slot, u32 feat) {
    L->gen = k->gen;
    for (int i = 0; i < 12 * 64; i++) L->hist[i] = k->hist[i];
    if (feat & F_CORR) for (int i = 0; i < 2 * CORR_SIZE; i++) L->corr[i] = k->corr[i];
    if (feat & F_CONT) for (int i = 0; i < CONT_SIZE; i++) L->cont[i] = k->cont[i];
    return slot & SLOT_FRESH ? feat & ~(u32)F_KEEP : feat;
}
INL void keep_store(const DEV LaneMem* L, DEV KeepState* k, u32 feat) {
    k->gen = L->gen;
    for (int i = 0; i < 12 * 64; i++) k->hist[i] = L->hist[i];
    if (feat & F_CORR) for (int i = 0; i < 2 * CORR_SIZE; i++) k->corr[i] = L->corr[i];
    if (feat & F_CONT) for (int i = 0; i < CONT_SIZE; i++) k->cont[i] = L->cont[i];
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
        if (rq.type != 1) evalres = net_term(v, (int)rq.stm, W);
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
        if (lane == j && type != 1) evalres = net_term(s, (int)stm, W);
        simdgroup_barrier(mem_flags::mem_device);
    }
#endif
    rq.type = 0;
#endif
}
#elif !defined(DEVICE_BUILD)
template <class WP, class AP>
INL void net_service(NetReq& rq, int& evalres, WP W, AP A, u32, u32) {
#if NETW > 0
    if (rq.type == 1 || rq.type == 3) {
        acc_apply_cpu(A + rq.ply * 2 * NETW, A + (rq.ply + 1) * 2 * NETW, W, rq.lo, rq.hi, rq.n);
        if (rq.type == 3) evalres = net_term(net_dot_cpu(A + (rq.ply + 1) * 2 * NETW, (int)rq.stm, W), (int)rq.stm, W);
    } else if (rq.type == 2) evalres = net_term(net_dot_cpu(A + rq.ply * 2 * NETW, (int)rq.stm, W), (int)rq.stm, W);
    rq.type = 0;
#endif
}
#endif

#ifdef DEVICE_BUILD
#define SEARCH_STATIC(p) eval_stm(p)
#else
#define SEARCH_STATIC(p) (evaluator ? evaluator->score() : eval_stm(p))
#endif

// Runs up to `slice` more nodes; returns true when the search is finished (result in L->res).
// Iterative deepening to a node budget: alpha-beta with check extension and quiescence on captures,
// plus the features set in L->feat. With none it is plain alpha-beta with MVV-LVA and one killer.
// On the GPU all 32 lanes of a SIMD group stay in the loop together (for the cooperative net
// service); `alive` is false for padding lanes that only help.
// Phases: 0 enter a node, 5 stand pat, 7 static eval decisions, 6 generate, 1 next move,
// 3 take a child's score, 2 return.
template <class LP, class WP, class AP>
INL bool search_step(LP L, u32 slice, WP W, AP ABASE, u32 gid, u32 lane, bool alive, DEV TTEntry* games_tt
#ifndef DEVICE_BUILD
                     , CpuEval* evaluator = nullptr
#endif
) {
    bool active = alive && !L->finished;
    DEV TTEntry* tt = L->tt;
    if (alive && games_tt) tt = games_tt + (size_t)L->ttslot * TT_SIZE;
    int ply = 0, ret = 0, phase = 0, D = 0, evalres = 0, fused = 0;
    u32 nodes = 0, node_limit = 0, feat = 0;
    bool aborted = false, finished = false;
    Pos cur = {};
    u16 pv_move = 0;
    if (alive) {
        ply = L->ply; ret = L->ret; phase = L->phase; D = L->D; evalres = L->evalres;
        nodes = L->nodes; node_limit = L->node_limit; aborted = L->aborted;
        cur = L->cur; fused = L->fused; pv_move = (u16)L->pv_move; feat = L->feat;
    }
    u32 start = nodes;
#ifdef STEP_TURNS
    int turns = 0;
#endif
    NetReq rq; rq.type = 0; rq.ply = 0; rq.stm = 0; rq.lo = 0; rq.hi = 0; rq.n = 0;
    for (;;) {
        if (active) {
            if (phase == 0) {
                if (nodes - start >= slice) active = false;  // yield
                else if (nodes >= node_limit) { aborted = true; ret = 0; phase = 2; L->F[ply].store = 0; }
                else {
                    nodes++;
                    bool done = false;
                    bool had_fused = fused != 0; fused = 0;
                    L->F[ply].store = 0; L->F[ply].stage = 0; L->F[ply].ttm = 0; L->F[ply].se = S_INF;
                    L->F[ply].base = ply == 0 ? 0 : L->F[ply - 1].base + L->F[ply - 1].n;
                    L->F[ply].n = 0;
                    if (ply > 0 && cur.hm >= 100 && !in_check(cur)) { ret = 0; done = true; }
                    else if (ply > 0) {
                        for (int k = 2; k <= cur.hm && k <= ply; k += 2)
                            if (L->st[ply - k].key == cur.key) { ret = 0; done = true; break; }
                        if (!done && (feat & F_HIST))  // ply + j + 1 plies back, the same side to move
                            for (int j = (ply & 1) ? 0 : 1; j < (int)L->game.n && ply + j + 1 <= cur.hm; j += 2)
                                if (L->game.key[j] == cur.key) { ret = 0; done = true; break; }
                    }
                    if (!done && ply >= S_MAXPLY) { ret = SEARCH_STATIC(cur); done = true; }
                    bool chk = false;
                    int dp = 0;
                    if (!done) {
                        chk = in_check(cur);
                        L->F[ply].chk = chk;
                        dp = L->F[ply].dep;
                        if (chk && dp > 0) dp++;
                        if (dp < 0) dp = 0;
                        L->F[ply].dep = dp;
                        L->F[ply].qs = dp <= 0;
                        L->F[ply].best = -S_INF; L->F[ply].bestmv = 0; L->F[ply].legal = 0;
                        L->F[ply].alpha0 = L->F[ply].alpha;
                        if (feat & F_TT) {
                            u32 slot = (u32)cur.key & (TT_SIZE - 1);
                            if (tt[slot].gen == L->gen && tt[slot].key == (u32)(cur.key >> 32)) {
                                L->F[ply].ttm = tt[slot].move;
                                int s = tt[slot].score, bound = tt[slot].bound;
                                s = s > S_MATE - 100 ? s - ply : s < -S_MATE + 100 ? s + ply : s;
                                // cut off at zero-window nodes only, so principal variations are searched
                                if (ply > 0 && tt[slot].depth >= dp && L->F[ply].beta - L->F[ply].alpha == 1 &&
                                    (bound == 3 || (bound == 1 && s >= L->F[ply].beta) || (bound == 2 && s <= L->F[ply].alpha))) {
                                    ret = s; done = true;
                                }
                            }
                        }
                    }
                    if (!done) {
                        if ((feat & F_IIR) && dp >= 4 && !L->F[ply].ttm) { dp--; L->F[ply].dep = dp; }
                        bool decide = (feat & (F_RFP | F_NULL | F_FUT | F_IMP)) && ply > 0 && !chk && dp > 0 &&
                                      (L->F[ply].beta - L->F[ply].alpha == 1 || (feat & F_IMP));
                        if ((dp <= 0 && !chk) || decide) {
#if NETW > 0
                            if (!had_fused) { rq.type = 2; rq.ply = ply; rq.stm = NET_STM(cur); }
#endif
                            phase = dp <= 0 ? 5 : 7;
                        } else phase = 6;
                    } else phase = 2;
                }
            } else if (phase == 5) {  // stand pat
                #ifdef REAL_NET
                int stand = evalres;
#else
                int stand = SEARCH_STATIC(cur);
#if NETW > 0
                stand += evalres;
#endif
#endif
                L->F[ply].se = stand;
                if (stand >= L->F[ply].beta) { ret = stand; phase = 2; if (feat & F_QKEEP) L->F[ply].store = 1; }
                else {
                    L->F[ply].best = stand; if (stand > L->F[ply].alpha) L->F[ply].alpha = stand;
                    phase = 6;
                }
            } else if (phase == 7) {  // prune or pass on the static eval (zero-window interior nodes)
                #ifdef REAL_NET
                int se = evalres;
#else
                int se = SEARCH_STATIC(cur);
#if NETW > 0
                se += evalres;
#endif
#endif
                int dp = L->F[ply].dep, beta = L->F[ply].beta;
                if (feat & F_CORR) se += L->corr[corr_slot(cur)] / 4;
                L->F[ply].se = se;
                phase = 6;
                bool zw = beta - L->F[ply].alpha == 1;
                bool improving = (feat & F_IMP) && ply >= 2 && L->F[ply - 2].se != S_INF && se > L->F[ply - 2].se;
                if (zw && (feat & F_RFP) && dp <= 6 && se - P_RFP * (dp - (improving ? 1 : 0)) >= beta && beta < S_MATE - 100 && beta > -S_MATE + 100) {
                    ret = se; phase = 2;
                } else if (zw && (feat & F_NULL) && dp >= 2 && se >= beta && beta < S_MATE - 100 &&
                           L->F[ply - 1].stage != 3 &&
                           (cur.col[cur.stm] & (cur.bb[KNIGHT] | cur.bb[BISHOP] | cur.bb[ROOK] | cur.bb[QUEEN]))) {
                    Pos child = cur;
                    child.stm ^= 1;
                    child.key ^= ZOB_STM;
                    if (child.ep < 64) { child.key ^= zob_ep(child.ep); child.ep = 64; }
                    child.hm = 0;  // no repetition reaches back across a null move
                    int r = 3 + dp / 4;
                    L->F[ply].stage = 3; L->F[ply].cur = 0;
                    L->F[ply + 1].alpha = -beta; L->F[ply + 1].beta = -beta + 1;
                    L->F[ply + 1].dep = dp - 1 - r > 0 ? dp - 1 - r : 0;
#if NETW > 0
                    fused = L->F[ply + 1].dep <= 0;
                    rq.type = fused ? 3 : 1; rq.ply = ply; rq.stm = NET_STM(child); rq.lo = 0; rq.hi = 0; rq.n = 0;
#endif
#ifndef DEVICE_BUILD
                    if (evaluator) evaluator->push_null();
#endif
                    L->st[ply] = cur; cur = child;
                    ply++; phase = 0;
                }
            } else if (phase == 6) {  // generate and score moves
                int b = L->F[ply].base;
                if (b + 256 > S_MVCAP) { ret = SEARCH_STATIC(cur); phase = 2; }
                else {
                    int cnt = gen_moves(cur, L->mv + b, L->F[ply].qs && !L->F[ply].chk);
                    L->F[ply].n = cnt; L->F[ply].idx = 0; L->F[ply].store = 1;
                    u16 kl = L->F[ply].killer, kl2 = L->F[ply].killer2, ttm = L->F[ply].ttm;
                    int ctx = (feat & F_CONT) && ply > 0 ? cont_context(cur, L->F[ply - 1].cur) : 0;
                    for (int i = 0; i < cnt; i++) {
                        u16 m = L->mv[b + i]; int s = mvv_lva(cur, m);
                        if (feat & F_ORDER) {
                            if (s > 0) {
                                if (!see_ge(cur, m, 0)) s -= 20000;
                            } else if (m == kl) s = 9000;
                            else if (m == kl2) s = 8999;
                            else {
                                s = L->hist[(cur.stm * 6 + piece_at(cur, MV_FROM(m))) * 64 + MV_TO(m)];
                                if (ctx) s += L->cont[cont_slot(cur, ctx, m)];
                            }
                        } else if (s == 0 && m == kl) s = 5000;
                        if (ply == 0 && m == pv_move) s = 20000;
                        if (m == ttm) s = 30000;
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
                    bool skip = (feat & F_QSEE) && L->F[ply].qs && !L->F[ply].chk && !see_ge(cur, m, 0);
                    // prunings at zero-window nodes, once one move has been searched
                    bool prunable = ply > 0 && !L->F[ply].chk && !L->F[ply].qs && L->F[ply].beta - L->F[ply].alpha == 1 &&
                                    L->F[ply].legal > 0 && L->F[ply].best > -S_MATE + 100;
                    if (!skip && prunable && (feat & F_SEEP) && L->F[ply].dep <= P_SEEP_D)
                        skip = !see_ge(cur, m, (is_quiet(m) ? -60 : -100) * L->F[ply].dep);
                    Pos child;
                    if (!skip && prunable && (feat & F_HP) && L->F[ply].dep <= 4 && is_quiet(m) &&
                        L->hist[(cur.stm * 6 + piece_at(cur, MV_FROM(m))) * 64 + MV_TO(m)] < -P_HP * L->F[ply].dep)
                        skip = true;
                    if (!skip && prunable && (feat & F_SEEL) && L->F[ply].dep <= 4) skip = cheaply_lost(cur, m);
                    if (!skip && (feat & F_SEEL) && L->F[ply].qs && !L->F[ply].chk && !(feat & F_QSEE))
                        skip = cheaply_lost(cur, m);
                    if (!skip && (feat & F_DELTA) && L->F[ply].qs && !L->F[ply].chk && MV_FL(m) == 4 &&
                        L->F[ply].se != S_INF && L->F[ply].se + see_value(piece_at(cur, MV_TO(m))) + 200 <= L->F[ply].alpha)
                        skip = true;
                    if (!skip) { make_move(cur, m, child); skip = !legal_after(child, cur.stm); }
                    if (!skip) {
                        int legal = ++L->F[ply].legal;
                        int dp = L->F[ply].dep, alpha = L->F[ply].alpha, beta = L->F[ply].beta;
                        bool quiet = is_quiet(m), pv = beta - alpha > 1;
                        bool improving = (feat & F_IMP) && ply >= 2 && L->F[ply].se != S_INF &&
                                         L->F[ply - 2].se != S_INF && L->F[ply].se > L->F[ply - 2].se;
                        if ((feat & F_LMP) && ply > 0 && !pv && !L->F[ply].chk && quiet && dp > 0 && dp <= 3 &&
                            legal > P_LMP + dp * dp * (improving ? 3 : 2) && L->F[ply].best > -S_MATE + 100 && !in_check(child)) {
                            // late quiet move near the leaves: not searched
                        } else if ((feat & F_FUT) && prunable && quiet && dp <= 5 && L->F[ply].se != S_INF &&
                                   L->F[ply].se + P_FUT + P_FUT_D * dp <= alpha && alpha > -S_MATE + 100 && !in_check(child)) {
                            // futile: a quiet move will not lift an eval this far below alpha
                        } else if (cur.hm >= 100 && ply > 0) {
                            ret = 0; phase = 2;  // a legal evasion exists, so mate does not outrank the claim
                        } else {
                            L->F[ply].cur = m;
                            int depth = dp - 1, stage = 0;
                            if ((feat & F_LMR) && legal > 1) {
                                stage = 2;
                                if (dp >= 3 && legal > 2 && quiet && !L->F[ply].chk) {
                                    int r = (P_LMR_BASE + ilog2i(dp) * ilog2i(legal)) / P_LMR_DIV;
                                    if ((feat & F_IMP) && !improving) r++;
                                    if (feat & F_HLMR)
                                        r -= L->hist[(cur.stm * 6 + piece_at(cur, MV_FROM(m))) * 64 + MV_TO(m)] / P_HLMR;
                                    if (!pv) r++;
                                    if (m == L->F[ply].killer || m == L->F[ply].killer2) r--;
                                    if (r > 0 && !in_check(child)) { stage = 1; depth = dp - 1 - r > 0 ? dp - 1 - r : 0; }
                                }
                            }
                            L->F[ply].stage = (u8)stage;
                            L->F[ply + 1].alpha = stage ? -alpha - 1 : -beta; L->F[ply + 1].beta = -alpha;
                            L->F[ply + 1].dep = depth;
#if NETW > 0
                            fused = depth <= 0;  // the child will stand-pat: evaluate it in the same pass
                            rq.type = fused ? 3 : 1; rq.ply = ply; rq.stm = NET_STM(child); move_deltas(cur, m, rq.lo, rq.hi, rq.n);
#endif
#ifndef DEVICE_BUILD
                            if (evaluator) evaluator->push(m, child);
#endif
                            L->st[ply] = cur; cur = child;
                            ply++; phase = 0;
                        }
                    }
                }
            } else if (phase == 2) {
                if ((feat & F_CORR) && !aborted && L->F[ply].store && !L->F[ply].qs && !L->F[ply].chk &&
                    L->F[ply].se != S_INF && ret < S_MATE - 100 && ret > -S_MATE + 100 &&
                    (!L->F[ply].bestmv || is_quiet(L->F[ply].bestmv)) &&
                    !(ret >= L->F[ply].beta && ret <= L->F[ply].se) && !(ret <= L->F[ply].alpha0 && ret >= L->F[ply].se)) {
                    u32 c = corr_slot(cur);
                    int err = (ret - L->F[ply].se) * 4, weight = L->F[ply].dep < 8 ? L->F[ply].dep + 1 : 9;
                    int v = L->corr[c] + err * weight / 32;  // entries are in quarter centipawns
                    L->corr[c] = (short)(v > 600 ? 600 : v < -600 ? -600 : v);
                }
                if ((feat & F_TT) && L->F[ply].store && !aborted &&
                    !((feat & F_QKEEP) && tt[(u32)cur.key & (TT_SIZE - 1)].gen == L->gen &&
                      tt[(u32)cur.key & (TT_SIZE - 1)].key != (u32)(cur.key >> 32) &&
                      tt[(u32)cur.key & (TT_SIZE - 1)].depth > L->F[ply].dep + 2)) {
                    u32 slot = (u32)cur.key & (TT_SIZE - 1);
                    int s = ret > S_MATE - 100 ? ret + ply : ret < -S_MATE + 100 ? ret - ply : ret;
                    tt[slot].key = (u32)(cur.key >> 32); tt[slot].gen = L->gen;
                    tt[slot].move = L->F[ply].bestmv; tt[slot].score = (short)s;
                    tt[slot].depth = (short)L->F[ply].dep;
                    tt[slot].bound = (short)(ret >= L->F[ply].beta ? 1 : ret > L->F[ply].alpha0 ? 3 : 2);
                }
                if (ply == 0) {  // iteration finished
                    if (aborted) {
                        // the previous best is searched first, so a completed move that beats it is an improvement
                        if ((feat & F_PART) && D > 1 && L->F[0].bestmv && L->F[0].best > L->asp_alpha) {
                            L->res.move = L->F[0].bestmv; L->res.score = L->F[0].best;
                        }
                        finished = true; active = false;
                    }
                    else if ((feat & F_ASP) && D >= 3 && (ret <= L->asp_alpha || ret >= L->asp_beta)) {
                        L->asp_width *= 4;
                        if (ret <= L->asp_alpha) L->asp_alpha = L->asp_width > 500 ? -S_INF : ret - L->asp_width;
                        else L->asp_beta = L->asp_width > 500 ? S_INF : ret + L->asp_width;
                        cur = L->root; L->F[0].alpha = L->asp_alpha; L->F[0].beta = L->asp_beta; L->F[0].dep = D;
                        phase = 0;
                    } else {
                        L->res.move = L->F[0].bestmv; L->res.score = ret; L->res.depth = D; pv_move = L->F[0].bestmv;
                        if (!pv_move || ret > S_MATE - 100 || ret < -S_MATE + 100 || D >= L->max_depth) { finished = true; active = false; }
                        else {
                            D++; cur = L->root;
                            L->asp_alpha = -S_INF; L->asp_beta = S_INF; L->asp_width = P_ASP;
                            if ((feat & F_ASP) && D >= 3) { L->asp_alpha = ret - P_ASP; L->asp_beta = ret + P_ASP; }
                            L->F[0].alpha = L->asp_alpha; L->F[0].beta = L->asp_beta; L->F[0].dep = D;
                            phase = 0;
                        }
                    }
                } else {
                    ply--; cur = L->st[ply];
#ifndef DEVICE_BUILD
                    if (evaluator) { if (L->F[ply].stage == 3) evaluator->pop_null(); else evaluator->pop(cur); }
#endif
                    ret = -ret; phase = 3;
                }
            } else {  // phase 3: a child's score
                int stage = L->F[ply].stage, alpha = L->F[ply].alpha, beta = L->F[ply].beta;
                if (aborted) { ret = 0; phase = 2; L->F[ply].store = 0; }
                else if (stage == 3) {  // null move
                    L->F[ply].stage = 0;
                    if (ret >= beta) { ret = ret > S_MATE - 100 ? beta : ret; phase = 2; }
                    else phase = 6;
                } else if ((stage == 1 && ret > alpha) || (stage == 2 && ret > alpha && ret < beta)) {
                    // search the same move again: at full depth, then with the full window
                    u16 m = L->F[ply].cur;
                    int next = stage == 1 ? 2 : 0;
                    Pos child; make_move(cur, m, child);
                    L->F[ply].stage = (u8)next;
                    L->F[ply + 1].alpha = next ? -alpha - 1 : -beta; L->F[ply + 1].beta = -alpha;
                    L->F[ply + 1].dep = L->F[ply].dep - 1;
                    // the accumulator of this child is still in place from the first search
#ifndef DEVICE_BUILD
                    if (evaluator) evaluator->push(m, child);
#endif
                    fused = 0;
                    L->st[ply] = cur; cur = child;
                    ply++; phase = 0;
                } else {
                    u16 m = L->F[ply].cur;
                    if (ret > L->F[ply].best) { L->F[ply].best = ret; L->F[ply].bestmv = m; }
                    if (ret > alpha) L->F[ply].alpha = ret;
                    if (L->F[ply].alpha >= beta) {
                        if (mvv_lva(cur, m) == 0) {
                            if (L->F[ply].killer != m) { L->F[ply].killer2 = L->F[ply].killer; L->F[ply].killer = m; }
                            if (feat & F_ORDER) {
                                int dp = L->F[ply].dep, b = L->F[ply].base;
                                int bonus = 32 * dp * dp < 1200 ? 32 * dp * dp + 32 : 1200;
                                for (int i = 0; i < L->F[ply].idx; i++) {  // reward the cutoff move, fault the quiets before it
                                    u16 q = L->mv[b + i];
                                    if (!is_quiet(q)) continue;
                                    int k = (cur.stm * 6 + piece_at(cur, MV_FROM(q))) * 64 + MV_TO(q);
                                    short h = L->hist[k];
                                    history_add(h, q == m ? bonus : -bonus);
                                    L->hist[k] = h;
                                    if ((feat & F_CONT) && ply > 0 && L->F[ply - 1].cur) {
                                        int c = cont_slot(cur, cont_context(cur, L->F[ply - 1].cur), q);
                                        short v = L->cont[c];
                                        history_add(v, q == m ? bonus : -bonus);
                                        L->cont[c] = v;
                                    }
                                }
                            }
                        }
                        ret = L->F[ply].best; phase = 2;
                    } else phase = 1;
                }
            }
        }
#if defined(SPLIT_NET) && defined(DEVICE_BUILD)
        // Batched mode: a lane with a net request stops here; eval_k serves it between rounds.
#ifdef LAZY_ACC  // the net kernel finds its own way to a position: a move alone asks for nothing
        if (rq.type == 1) rq.type = 0;
#endif
#ifdef STEP_TURNS  // the rest of the group waits for its slowest lane: stop early, go on next round
        if (++turns >= STEP_TURNS) active = false;
#endif
        if (rq.type != 0) { L->rq = rq; rq.type = 0; active = false; }
#else
        net_service(rq, evalres, W, ABASE, gid, lane);
#endif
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
#ifndef DEVICE_BUILD
#include <vector>
// CPU reference / baseline: one lane run to completion (weights/accumulators thread-local).
INL SearchResult search_run(const Pos& root, u32 node_limit, int max_depth, const short* W,
                            CpuEval* evaluator = nullptr, u32 feat = 0, const GameKeys* game = nullptr) {
    static thread_local LaneMem lane{};
    static thread_local std::vector<short> accum(NET_ACC_STRIDE);
    if (evaluator) evaluator->reset(root);
    search_init(&lane, root, node_limit, max_depth, feat, W, accum.data(), game);
    while (!search_step(&lane, 1u << 30, W, accum.data(), 0u, 0u, true, nullptr, evaluator)) {}
    return lane.res;
}
#endif
#endif
