// The runtime of the generated search: what the rules may ask for (ops.txt), written once for the recursive form and the state machine.
// The board, the tables, the histories and the lists are those of ../gpu-search/port (rd_board.h, rd_lane.h); include both first.
#pragma once
// Between the steps: keeps the card's compiler from wiring steps to each other, which splits a warp and lets the code explode (as in rd_lane.h).
#ifdef __CUDA_ARCH__
#define GEN_MEET(p) asm volatile("" : "+r"(p) : : "memory");
#define GEN_GROUP { int once_ = 1; asm volatile("" : "+r"(once_)); while (once_ > 0) { once_--; asm volatile("" : "+r"(once_));
#ifdef GEN_NOASK
#define GEN_GROUP_IF(c) GEN_GROUP
#else
#define GEN_GROUP_IF(c) { int once_ = (c) ? 1 : 0; asm volatile("" : "+r"(once_)); while (once_ > 0) { once_--; asm volatile("" : "+r"(once_));
#endif
#define GEN_GROUP_END } }
#else
#define GEN_GROUP_IF(c) {
#define GEN_MEET(p)
#define GEN_GROUP {
#define GEN_GROUP_END }
#endif
namespace rg {
constexpr int CAPTURES = 0, EVASIONS = 1, PROBCUT = 2, ALL = 3, ANY = 4;                          // what is generated
constexpr int TT = SG_TT, GOOD = SG_GOOD, PRIORITY = SG_PRIORITY, QUIET = SG_QUIET, BAD = SG_BAD;  // where a move comes from
constexpr u64 NO_ENTRY = 0;
constexpr int DRAW = 1, UPCOMING = 2, FIFTY = 3, KNIGHTS = 4, NONE = -32768;
constexpr int MAX_PLY = 128, TB_WIN = 25000;
static_assert(MAX_PLY == MAXP, "the engine's limit of plies");
INL int own_option(const Params* par, int k) { return PAR(k); }  // a game's own value of an option
#define PAR_(par, k) own_option(par, k)
typedef signed char schar;
// The recursive form holds every number in an int, the machine in as few bytes as ops.txt says. -DGEN_CHECKED: a register that is given a value it cannot hold stops the program.
#ifdef GEN_CHECKED
template <class T> struct Narrow {
    T v;
    operator int() const { return (int)v; }
    void operator=(int x) { v = (T)x; if ((int)v != x) { fprintf(stderr, "NARROW: %d does not fit into %zu bytes\n", x, sizeof(T)); __builtin_trap(); } }
    void operator+=(int x) { *this = (int)v + x; }
    void operator-=(int x) { *this = (int)v - x; }
};
#define NARROW(T) Narrow<T>
#else
#define NARROW(T) T
#endif
struct Picker {  // the moves of the open node: quiets at Q[base], captures at A[tbase] (as Frame in rd_lane.h)
    short n;
    u8 nt, nu, pending, np, nq, ng, nb, tt_pending, stage, pad;
    INM int count() const { return n; }
    INM bool quiets_wait() const { return pending && !tt_pending && !ng; }
    INM void drop_waiting() { pending = 0; }
    INM void drop_quiets() { nq = 0; }
};
#ifndef GEN_MAXMIN
#define GEN_MAXMIN
INL int abs(int v) { return v < 0 ? -v : v; }
INL int max(int a, int b) { return a > b ? a : b; }
INL int min(int a, int b) { return a < b ? a : b; }
INL int clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
#endif
INL int tt_score(u64 e) { return e_score(e); }
INL int tt_bound(u64 e) { return e_bound(e); }
INL int tt_depth(u64 e) { return e_depth(e); }
INL int tt_eval(u64 e) { return e_eval(e); }
INL u32 tt_best(u64 e) { return (u32)(e & 0xffff); }
INL bool tt_was_pv(u64 e) { return e >> 63; }
INL bool is_queening(u32 m) { return mkind(m) == 4; }
}  // namespace rg
#include "rules_fns.h"  // the rules' functions of numbers, r_*: scores of moves, histories, correction, edges, reductions
namespace rg {
// ---- histories and correction: where the entries stand is the card's affair, what happens to them the rules' ----
INL void age(short& h, int d) { h = (short)r_aged(h, d, HISTORY_MAX); }
template <class G>
INL u32 corr_place(const G& g, const CorrAt& c, int stm, int k) { return k == 4 ? g.o_ccorr + (u32)(stm * 768 + imax(c.cont, 0)) : corr_at(g, stm, k, c.slot[k & 3]); }
template <class G>
INL int corrected_eval(const G& g, const short* w, const CorrAt& c, const BPos& p, int raw) {
    const int v = r_faded(raw, p.hm, RULE50_DIV);
    if (!g.corr_bits) return iclamp(v, -CORR_BOUND, CORR_BOUND);
    const auto at = [&](int k) { return (int)w[corr_place(g, c, p.stm, k)]; };
    return iclamp(v + r_correction(at(0), at(1), at(2), at(3), c.cont >= 0 ? at(4) : 0), -CORR_BOUND, CORR_BOUND);
}
template <class G>
INL void learn(const G& g, short* w, const CorrAt& c, const BPos& p, int depth, int best, u32 best_move, int bound) {
    if (!g.corr_bits || (best_move && (promo_kind(best_move) >= 0 || is_capture(p, best_move))) || !r_teaches(best, c.eval, bound)) return;
    const int d = r_correction_step(best - c.eval, depth);
    u32 at[5]; int v[5];  // five different tables: read all, then write all
    for (int k = 0; k < 5; k++) { at[k] = corr_place(g, c, p.stm, k); v[k] = w[at[k]]; }
    for (int k = 0; k < (c.cont >= 0 ? 5 : 4); k++) w[at[k]] = (short)iclamp(r_aged(v[k], d, CORR_LIMIT), -CORR_LIMIT, CORR_LIMIT);
}
INL int capture_rank(const BPos& p, u32 m, int exchange) {
    const int k = mkind(m) == 5 ? PAWN : kind_at(p, mto(m));
    return r_capture_score(k >= 0 ? piece_value(k) : 0, piece_value(kind_at(p, mfrom(m))), exchange);
}
INL int move_bonus(u32 m) { const int k = promo_kind(m); return (k >= 0 ? piece_value(k) : 0) - piece_value(PAWN) + (mkind(m) == 6 ? 10 : 0); }
INL u64 lesser_of(int kind, u64 pawn, u64 minor, u64 rook) { return kind == KNIGHT || kind == BISHOP ? pawn : kind == ROOK ? minor : kind == QUEEN ? rook : 0; }
INL int escape_of(u64 lesser, int from, int to) { return (lesser >> from) & ~(lesser >> to) & 1 ? ESCAPE_BONUS : 0; }  // away from a lesser piece's attack
// A quiet move's score and whether it stands in the first list, packed with the move.
INL u32 quiet_entry(u32 m, int h, int ch, u32 k0, u32 k1, u32 counter, int escape, bool& first) {
    const bool a = m == k0, b = m == k1, c = m == counter;
    first = r_comes_first(a || b || c, h, ch);
    return pack_quiet(r_quiet_score(first, h, ch, move_bonus(m) + r_refutation_bonus(a, b, c), escape), m);
}

#ifdef __CUDA_ARCH__
#define GEN_LMR(i) __ldg(par->lmr + (i))
#else
#define GEN_LMR(i) par->lmr[i]
#endif
#ifndef GEN_NET  // the recursive form asks the net itself
#define GEN_NET(p) 0
#endif
template <class G>
struct Rt {
    Lane* L; const G& g; Slot* tt; short* w; const Params* par;
    BPos& cur; u8& ply; short &base, &tbase; int& fp; u32& nodes; bool& stop;

    // ---- the node ----
    INM int enter(bool below, u32 ex) {  // a node begins: 0, or what kind of draw it is or can be
        cur = L->P[ply];
        nodes++;
        if (nodes >= RG_LIMIT(limit, node_limit)) { stop = true; return 0; }
        if (ply >= RG_PLY || fp >= RG_FRAMES - 1) { L->overflow = 1; stop = true; return 0; }
        if (fp > L->max_fp) L->max_fp = fp;
#ifdef GEN_TRACE
        fprintf(stderr, "node %u ply %d key %llx below %d ex %x frame %d base %d clock %d\n", nodes, ply, (unsigned long long)cur.key, below, ex, fp, base, cur.hm);
#endif
        if (cur.hm >= 100) return FIFTY;
        const int past = past_scan(g, L, cur, ply, ex, below);
        if (past & 1) return DRAW;
        if (insufficient(cur)) return POPC(knights(cur)) == 2 ? KNIGHTS : DRAW;
        return past ? UPCOMING : 0;
    }
    INM u64 probe(bool = false, u32 = 0) { return tt_probe(g, tt, cur.key); }
    INM int clock() { return cur.hm; }
    INM void corrections(u32 prev) { CorrAt c; corr_index(g, cur, prev, c); c.eval = c.pad = 0; L->C[fp] = c; }
    INM int corrected(int raw) {
        const int v = corrected_eval(g, w, L->C[fp], cur, raw);
        L->C[fp].eval = v;
#ifdef GEN_TRACE
        fprintf(stderr, "  corrected %d from %d slots %d %d %d %d %d\n", v, raw, L->C[fp].slot[0], L->C[fp].slot[1], L->C[fp].slot[2], L->C[fp].slot[3], L->C[fp].cont);
#endif
        return v;
    }
    INM int static_eval(int raw, u64 tt) { return r_refined(tt, corrected(raw), ply, cur.hm); }
    INM bool remembered(int at, int& v, u64 tt) { if (tt && tt_eval(tt) != NONE) { v = tt_eval(tt); return true; } return remembered(at, v); }
    INM bool remembered(int at, int& v) { const int e = eval_find(g, w, at ? L->P[ply + 1].key : cur.key); if (e == NO_EVAL) return false; v = e; return true; }
    INM int arrived(int at) { return eval_find(g, w, at ? L->P[ply + 1].key : cur.key); }
    INM void want(int at) { L->rq = 1; L->rq_ply = ply + at; }
    INM bool has_pieces() { return (side_of(cur, cur.stm) & ~(pawns(cur) | kings(cur))) != 0; }
    INM int fullness() { return rg::fullness(cur); }
    INM void set_eval(int v) { L->se[ply] = v; }
    INM bool is_improving(int v) { return ply >= 2 && L->se[ply - 2] != NO_EVAL && v > L->se[ply - 2]; }
    INM u32 killer(int k) { return L->kill[ply][k]; }
    INM void set_killer(u32 mv) { if (L->kill[ply][0] != mv) { L->kill[ply][1] = L->kill[ply][0]; L->kill[ply][0] = (u16)mv; } }
    INM u32 counter_at(u32 prev) { return g.o_counter + (cur.stm << 12 | mfrom(prev) << 6 | mto(prev)); }
    INM u32 counter(u32 prev) { return prev && g.counter ? (u16)w[counter_at(prev)] : 0; }
    INM void set_counter(u32 prev, u32 mv) { if (prev && g.counter) w[counter_at(prev)] = (short)mv; }
    INM bool is_capture(u32 mv) { return rg::is_capture(cur, mv); }
    INM bool rook_takes_minor(u32 mv) { const int k = kind_at(cur, mto(mv)); return kind_at(cur, mfrom(mv)) == ROOK && (k == KNIGHT || k == BISHOP); }
    INM bool safe(const Picker&, u32 mv, u64 thr) { return (thr & (BIT(mfrom(mv)) | BIT(mto(mv)))) == 0; }
    INM int capture_history(u32 mv) { return g.capture ? w[cap_at(g, cur, mv)] : 0; }
    INM bool quiet_is_good(u32 mv, u32 prev, u64 thr) {
        if (w[hist_at(g, cur.stm, g.threat ? thr : 0, mv)] > 0) return true;
        if (!g.cont_bits) return false;
        const int row = cont_row(cur, prev);
        return row >= 0 && w[cont_at(g, row, kind_at(cur, mfrom(mv)), mto(mv))] > 0;
    }
    INM int lmr(int depth, int idx) {
        return GEN_LMR(depth * 64 + idx);
    }
    INM void store(int depth, int score, bool has_eval, int raw, int bound, u32 mv, bool pv) {
#ifdef GEN_TRACE
        fprintf(stderr, "  store depth %d score %d raw %d bound %d move %x pv %d ply %d\n", depth, score, raw, bound, mv, pv, ply);
#endif
        tt_store(g, tt, L->age, cur.key, depth, to_tt(score, ply), has_eval, raw, bound, mv, pv);
    }
    INM void set_tried(Picker&, int i, u32 mv) { L->tried[base + i] = (u16)mv; }
    INM u32 tried(const Picker&, int i) { return L->tried[base + i]; }
    INM void add_capture(u32 mv, int d) { if (g.capture) age(w[cap_at(g, cur, mv)], d); }
    INM void add_quiet(const Picker&, u32 mv, u32 prev, u64 thr, int d, int continuation) {
        age(w[hist_at(g, cur.stm, g.threat ? thr : 0, mv)], d);
        const int row = g.cont_bits ? cont_row(cur, prev) : -1;
        if (row >= 0) age(w[cont_at(g, row, kind_at(cur, mfrom(mv)), mto(mv))], continuation);
    }
    INM void correct(int depth, int best, u32 best_move, int bound) { learn(g, w, L->C[fp], cur, depth, best, best_move, bound); }

    // ---- moves ----
    INM void open_lists(const Picker& pk) {  // a node below this one: its lists begin behind ours
        base = (short)(base + room4(imax(2 * room4(pk.nu), pk.n)));
        tbase = (short)(tbase + pk.nt);
    }
    INM void put(const BPos& d) {
        L->P[ply + 1] = d;
        L->K[L->ngame + ply + 1] = d.key; L->KT[L->ngame + ply + 1] = (u16)(d.key >> 48);
    }
    INM bool make_root(u32 mv) { Picker pk; return make(pk, mv); }
    INM bool make(Picker&, u32 mv) { BPos d; rg::make(cur, mv, d); put(d); return in_check(d); }
    INM int make_null() { BPos d; rg::make_null(cur, d); put(d); const int was = L->null_idx; L->null_idx = L->ngame + ply + 1; return was; }
    INM void unmake_null(int was) { L->null_idx = was; }
    INM bool see_ge(u32 mv, int t) {
#ifdef GEN_TRACE
        fprintf(stderr, "  see %x %d %d\n", mv, t, rg::see_ge(cur, mv, t));
#endif
        return rg::see_ge(cur, mv, t); }
    INM int two_knights() { u16 buf[256]; return rg::two_knights(cur, ply, buf); }
    INM bool gives_check(Picker&, u32 mv) { return rg::gives_check(cur, check_info(cur), mv); }
    INM bool any_special(const Picker& pk, u32 k0, u32 k1, u32 counter, u32 ex) {  // a move among the unscored quiets that the futility rule spares
        const CheckInfo ci = check_info(cur);
        const u32* list = L->Q + base;
        bool special = false;
        QuadIn in;
        for (int i = 0; i < pk.pending && !special; i++) {
            const u32 m = in.next(list, i);
            special = m == k0 || m == k1 || m == counter || m == ex || rg::gives_check(cur, ci, m);
        }
        return special;
    }
    INM void retain(Picker& pk, u32 k0, u32 k1, u32 counter) {  // of the quiets left only refutations and checks
        const CheckInfo ci = check_info(cur);
        for (int list = 0; list < 2; list++) {
            u32* q = L->Q + base + (list ? room4(pk.nu) : 0);
            const int n = list ? pk.nq : pk.np;
            u64 keep[4] = {0, 0, 0, 0};
            bool tie = false;
            QuadIn in, again;
            for (int i = 0; i < n; i++) {
                const u32 v = in.next(q, i), m = quiet_move(v);
                if (!(m == k0 || m == k1 || m == counter || rg::gives_check(cur, ci, m))) continue;
                for (int j = 0; j < i && !tie; j++) tie = ((keep[j >> 6] >> (j & 63)) & 1) && q[j] >> 15 == v >> 15;
                keep[i >> 6] |= 1ull << (i & 63);
            }
            if (tie) continue;  // the list stays as it was
            QuadOut out = quad_out(q);
            for (int i = 0; i < n; i++) {
                const u32 v = again.next(q, i);
                if ((keep[i >> 6] >> (i & 63)) & 1) out.push(v);
            }
            out.finish();
            if (list) pk.nq = (u8)out.n;
            else pk.np = (u8)out.n;
        }
    }
    INM u32 pick(Picker& pk, u32 tt_move) {
        u32 mv = 0;
        int stage = SG_TT;
        if (pk.tt_pending) { pk.tt_pending = 0; mv = tt_move; }
        else if (pk.ng) { mv = take_capture(L->A + tbase, 1, pk.ng); pk.ng--; stage = SG_GOOD; }
        else if (pk.np) { mv = take_quiet(L->Q + base, pk.np); pk.np--; stage = SG_PRIORITY; }
        else if (pk.nq) { mv = take_quiet(L->Q + base + room4(pk.nu), pk.nq); pk.nq--; stage = SG_QUIET; }
        else if (pk.nb) { mv = take_capture(L->A + tbase + pk.nt - 1, -1, pk.nb); pk.nb--; stage = SG_BAD; }
        pk.stage = (u8)stage;
        return mv;
    }
    // The squares a piece loses itself on, when only captures are wanted.
    INM void lost_on(bool caps, u64* lost) {
        lost[0] = lost[1] = lost[2] = 0;
        if (!caps) return;
        const u64 them = side_of(cur, cur.stm ^ 1), guarded = pawn_att(pawns(cur) & them, cur.stm ^ 1) & them;
        lost[0] = guarded & pawns(cur);
        lost[1] = guarded & (pawns(cur) | knights(cur) | bishops(cur));
        lost[2] = lost[1] | (guarded & rooks(cur));
    }
    INM u64 threats_of(bool list, bool caps) {
        if (!list || caps) return 0;
        const Maps m = threat_maps(cur, cur.stm ^ 1);
        Threats t;
        t.pawn = m.pawn; t.minor = m.minor; t.rook = m.rook; t.pad = m.all;
        L->T[fp] = t;
        return m.all;
    }
    // After generation: false if the lists have no room.
    INM bool opened(Picker& pk, int n, int nt, int nu, bool found) {
        if (base + room4(2 * n) > RG_ARENA || tbase + n > RG_TACTICS) { L->overflow = 2; stop = true; return false; }
        if (base + room4(2 * n) > L->max_arena) L->max_arena = base + room4(2 * n);
        pk.n = (short)n; pk.nt = (u8)nt; pk.nu = pk.pending = (u8)nu; pk.ng = pk.nb = pk.np = pk.nq = 0; pk.stage = 0; pk.pad = 0;
        pk.tt_pending = found;
        return true;
    }
    INM bool a_move(u16* buf) { return rg::gen(cur, false, 0, buf) != 0; }

    // ---- the root ----
    INM int next_depth(int n) {
        if (L->D >= g.max_depth || (L->D && L->plain != 1 && (L->plain ? n == 1 || over_soft(L, L->own_soft, 1, n, nodes - L->spent)
                                                                       : over_soft(L, RG_LIMIT(soft, soft_limit), RG_LIMIT(rule, soft_rule), n, nodes)))) return 0;
        return ++L->D;
    }
    INM int last_score() { return L->best_score; }
    INM u32 root_move_first(u32 tt_move) { return tt_move; }
    INM void set_window_move(u32 mv) { L->res.move = mv; }  // free until `finish`
    INM u32 window_move() { return L->res.move; }
    INM void store_root(int depth, int score, int bound, u32 mv) { store(depth, score, false, 0, bound, mv, true); }
    INM u32 root_move(int i) { return L->R[i]; }
    INM void root_mark() { L->root_from = nodes; }
    INM void root_count(u32 mv, int n) { if (RG_LIMIT(rule, soft_rule) || L->plain == 2) L->RN[root_slot(L, n, mv)] += nodes - L->root_from; }
    INM void depth_done(int score, u32 mv, int n) {
        L->before = L->best_score;
        L->best_score = score;
        L->stable = mv && mv != L->best_move ? 0 : L->stable + 1;
        if (mv) {
            L->best_move = mv;
            for (int i = 0; i < n; i++) if (L->R[i] == mv) { L->R[i] = L->R[0]; L->R[0] = mv; break; }
        }
        L->completed = L->D;
    }
    INM void no_move(bool check) { L->completed = 0; L->best_score = 0; L->res.score = check ? -MATE : 0; L->overflow = 4; }
    INM void order_root(u32 tt_move, int n) {
        u16 buf[256];
        const Maps mp = threat_maps(cur, cur.stm ^ 1);
        int order[256];  // score, then place in the old order: sorting whole numbers keeps it stable
        QuadIn in;
        for (int i = 0; i < n; i++) {
            const u32 m = in.next(L->R, i);
            buf[i] = (u16)m;
            const int from = mfrom(m); const bool capture = rg::is_capture(cur, m);
            const u64 lesser = lesser_of(kind_at(cur, from), mp.pawn, mp.minor, mp.rook);
            const int s = r_root_score(tt_move && m == tt_move, capture, capture ? see(cur, m) : 0, w[hist_at(g, cur.stm, g.threat ? mp.all : 0, m)], move_bonus(m),
                                       escape_of(lesser, from, mto(m)));
            const int key = (s + 40000) << 8 | (255 - i);
            int j = i;
            for (; j > 0 && order[j - 1] < key; j--) order[j] = order[j - 1];
            order[j] = key;
        }
        QuadOut out = quad_out(L->R);
        for (int i = 0; i < n; i++) out.push(buf[255 - (order[i] & 255)]);
        out.finish();
        if (!L->best_move) L->best_move = buf[255 - (order[0] & 255)];
    }
    INM void finish() {
        L->res.move = L->best_move;
        if (L->overflow != 4) L->res.score = L->completed > 0 ? L->best_score : 0;
        L->res.nodes = nodes;
        L->res.depth = L->completed;
    }

    // ---- the recursive form's own: one game, no warp, the net at once ----
#ifndef __CUDACC__
    int eval_at(int at) {
        int v;
        if (remembered(at, v)) return v;
        const BPos& q = at ? L->P[ply + 1] : cur;
        eval_store((EvalPair*)(w + g.o_eval), g.eval_mask, q.key, GEN_NET(q));
        return arrived(at);
    }
    int eval(u64 tt) { return tt && tt_eval(tt) != NONE ? tt_eval(tt) : eval_at(0); }
    int eval_child() { return eval_at(1); }
    bool any_move() { u16 buf[256]; return a_move(buf); }
#endif
    u64 gen_(bool count_only, Picker& pk, int kind, u32 tt_move, int& ret);
    void score(Picker& pk, u32 k0, u32 k1, u32 counter, u32 prev);
    u64 gen(Picker& pk, int kind, u32 tt_move) { int n; return gen_(false, pk, kind, tt_move, n); }
};
#ifndef __CUDACC__
// Generation and scoring by a single thread (as rd_lane.h without RG_HOT).
template <class G>
u64 Rt<G>::gen_(bool, Picker& pk, int kind, u32 tt_move, int& ret) {
    u16 buf[256];
    if (kind == ANY) { ret = a_move(buf); return 0; }
    const bool caps = kind == CAPTURES || kind == PROBCUT;
    u64 lost[3];
    lost_on(caps, lost);
    const u64 thr = threats_of(true, caps), them = side_of(cur, cur.stm ^ 1);
    const int n = rg::gen(cur, caps, kind == ALL ? thr : 0, buf);
    ret = n;
    pk.n = (short)n;
    if (!n) return thr;
    if (base + room4(2 * n) > RG_ARENA || tbase + n > RG_TACTICS) { L->overflow = 2; stop = true; return thr; }
    QuadOut quiet = quad_out(L->Q + base);
    int tactical = 0;
    bool found = false;
    for (int i = 0; i < n; i++) {
        const u32 m = buf[i];
        if (m == tt_move) { found = true; continue; }
        const int k = mkind(m);
        if (((them >> mto(m)) & 1) || k == 4 || k == 5) buf[tactical++] = (u16)m;
        else quiet.push(m);
    }
    quiet.finish();
    opened(pk, n, tactical, quiet.n, found);
    Ent *good = L->A + tbase, *bad = good + tactical - 1;
    for (int i = 0; i < tactical; i++) {
        const u32 m = buf[i];
        const int mover = kind_at(cur, mfrom(m)), to = mto(m);
        const u64 gone = mover == KNIGHT || mover == BISHOP ? lost[0] : mover == ROOK ? lost[1] : mover == QUEEN ? lost[2] : 0;
        if ((gone >> to) & 1) continue;
        const int s = see(cur, m);
        if (caps && s < 0) continue;
        Ent e;
        e.sc = capture_rank(cur, m, s);
        e.mv = m;
        if (!caps && g.capture) e.sc += w[cap_at(g, cur, m)] / CAPTURE_DIV;
        if (s >= 0) good[pk.ng++] = e;
        else bad[-(int)pk.nb++] = e;
    }
    return thr;
}
template <class G>
void Rt<G>::score(Picker& pk, u32 k0_, u32 k1_, u32 counter_, u32 prev) {
    u64 threats = L->T[fp].pad;
    u32* list = L->Q + base;
    if (!g.threat) threats = 0;
    const int us = cur.stm, count = pk.pending, row = g.cont_bits ? cont_row(cur, prev) : -1;
    QuadIn in;
    QuadOut first = quad_out(list), rest = quad_out(list + room4(pk.nu));
    const Threats t = L->T[fp];
    for (int i = 0; i < count; i++) {
        const u32 m = in.next(list, i);
        const int from = mfrom(m), to = mto(m), kind = kind_at(cur, from);
        bool good;
        const u32 e = quiet_entry(m, w[hist_at(g, us, threats, m)], row < 0 ? 0 : w[cont_at(g, row, kind, to)], k0_, k1_, counter_, escape_of(lesser_of(kind, t.pawn, t.minor, t.rook), from, to), good);
        if (good) first.push(e); else rest.push(e);
    }
    first.finish();
    rest.finish();
    pk.pending = 0; pk.np = (u8)first.n; pk.nq = (u8)rest.n;
}
#endif

#ifdef RG_HOT
#define GEN_WIDE(f) f
#define GEN_TEAM mate, buf,
// Generation for all games of a warp that want it; the lists are written and the exchanges judged by all 32 threads (from rd_lane.h).
template <class G>
__device__ inline void wide_gen(bool on, Rt<G>& X, const Mate& mate, u16* buf, int& ret, u64& ret64, Picker& pk, int kind, u32 tt_move) {
    const G& g = X.g;
    int captures = 0, listed = 0, segs = 0;
    const bool caps = kind == CAPTURES || kind == PROBCUT;
    u64 lost[3] = {0, 0, 0};
    if (on) do {
        const bool list = kind != ANY;
        X.lost_on(list && caps, lost);
        const u64 thr = X.threats_of(list, caps);
        ret64 = thr;
        TeamSink sink;
        sink.tactic = buf; sink.seg = mate.t->seg + mate.lane * RG_SEGS; sink.q = X.L->Q + X.base; sink.them = side_of(X.cur, X.cur.stm ^ 1); sink.tt = tt_move;
        sink.n = sink.nt = sink.nu = sink.ns = sink.late = 0; sink.found = false; sink.room = list ? RG_ARENA - X.base : 0;
        gen_to(X.cur, list && caps, kind == ALL ? thr : 0, sink);
        ret = sink.n;
        if (!list) break;
        pk.n = (short)sink.n;
        if (!sink.n || !X.opened(pk, sink.n, sink.nt, sink.nu, sink.found)) break;
        captures = sink.nt; listed = sink.nu - sink.late; segs = sink.ns;
    } while (0);
    GEN_MEET(listed)
    if (const int total = team_open(mate, listed)) {  // the quiets written out
        Team& t = *mate.t;
        t.first[mate.lane] = segs; t.other[mate.lane] = X.base;
        __syncwarp();
        for (int i = mate.lane; i < total; i += 32) {
            const int own = team_owner(mate, i), k = i - t.begin[own];
            const Seg* g0 = t.seg + own * RG_SEGS;
            int a = 0, b = t.first[own];
            while (b - a > 1) { const int mid = (a + b) >> 1; if (g0[mid].before <= k) a = mid; else b = mid; }
            const u32 code = g0[a].code;
            (mate.lanes + own / RG_GAP)->Q[t.other[own] + k] = (code & 0x7fffffff) + nth_bit(g0[a].to, k - g0[a].before) * (code >> 31 ? 65 : 64);
        }
        __syncwarp();
    }
    GEN_MEET(captures)
    for (int at = 0; __ballot_sync(RG_ALL, at < captures);) {
        const int mine = imin(captures - at, 16);
        const int total = team_open(mate, mine);
        Team& t = *mate.t;
        const int begin = t.begin[mate.lane];
        if (mine > 0) {
            Own& o = t.o[mate.lane];
            o.q0 = X.cur.q0; o.q1 = X.cur.q1; o.q2 = X.cur.q2; o.blk = X.cur.blk;
            o.a = lost[0]; o.b = lost[1]; o.c = lost[2];
            o.rest = (u32)X.cur.stm << 16 | (u32)caps << 17 | RG_SIDE_BIT(mate);
            for (int i = 0; i < mine; i++) t.item[begin + i] = buf[at + i];
        }
        __syncwarp();
        for (int i = mate.lane; i < total; i += 32) {
            const u32 m = t.item[i];
            const int own = team_owner(mate, i);
            const Own& o = t.o[own];
            BPos p;
            p.q0 = o.q0; p.q1 = o.q1; p.q2 = o.q2; p.blk = o.blk; p.stm = (u8)(o.rest >> 16 & 1);
            const bool caps_ = o.rest >> 17 & 1;
            const int mover = kind_at(p, mfrom(m)), to = mto(m);
            int out = 0;  // score * 4 + 1 good, 2 bad, 0 left out
            const u64 gone = !caps_ ? 0 : mover == KNIGHT || mover == BISHOP ? o.a : mover == ROOK ? o.b : mover == QUEEN ? o.c : 0;
            if (!((gone >> to) & 1)) {
                const int v = see(p, m);
                if (!caps_ || v >= 0) {
                    int sc = capture_rank(p, m, v);
                    if (!caps_ && g.capture) sc += RG_TABLES_OF(mate, own, o)[cap_at(g, p, m)] / CAPTURE_DIV;
                    out = sc * 4 + (v >= 0 ? 1 : 2);
                }
            }
            t.item[i] = (u32)out;
        }
        __syncwarp();
        for (int i = 0; i < mine; i++) {
            const int v = (int)t.item[begin + i];
            if (!(v & 3)) continue;
            Ent e;
            e.sc = v >> 2; e.mv = buf[at + i];
            if (v & 1) X.L->A[X.tbase + pk.ng++] = e;
            else { pk.nb++; X.L->A[X.tbase + pk.nt - pk.nb] = e; }
        }
        if (mine > 0) at += mine;
        __syncwarp();
    }
}
template <class G>
__device__ inline void wide_score(bool on, Rt<G>& X, const Mate& mate, u16*, Picker& pk, u32 k0_, u32 k1_, u32 counter_, u32 prev) {
    const G& g = X.g;
    int quiets = 0;
    if (on) {
        const Threats t = X.L->T[X.fp];
        Own& o = mate.t->o[mate.lane];
        o.q0 = X.cur.q0; o.q1 = X.cur.q1; o.q2 = X.cur.q2; o.blk = X.cur.blk;
        o.a = t.pawn; o.b = t.minor; o.c = t.rook; o.d = g.threat ? t.pad : 0;
        o.k01 = k0_ | k1_ << 16; o.rest = counter_ | (u32)X.cur.stm << 16 | RG_SIDE_BIT(mate);
        o.base = X.base; o.second = X.base + room4(pk.nu);
        o.row = g.cont_bits ? cont_row(X.cur, prev) : -1;
        quiets = pk.pending;
        pk.pending = 0;
    }
    GEN_MEET(quiets)
    if (const int total = team_open(mate, quiets)) {
        Team& t = *mate.t;
        t.first[mate.lane] = t.other[mate.lane] = 0;
        __syncwarp();
        for (int r = 0; r < total; r += 32) {
            const int i = r + (int)mate.lane;
            const bool on_ = i < total;
            bool good = false;
            int own = 0;
            u32 out = 0;
            if (on_) {
                own = team_owner(mate, i);
                const Own& o = t.o[own];
                BPos p;
                p.q0 = o.q0; p.q1 = o.q1; p.q2 = o.q2; p.blk = o.blk;
                const u32 m = (mate.lanes + own / RG_GAP)->Q[o.base + i - t.begin[own]];
                const short* tab = RG_TABLES_OF(mate, own, o);
                const int us = o.rest >> 16 & 1, from = mfrom(m), to = mto(m), kind = kind_at(p, from);
                const int h = tab[hist_at(g, us, o.d, m)], ch = !g.cont_bits || o.row < 0 ? 0 : tab[cont_at(g, o.row, kind, to)];
                out = quiet_entry(m, h, ch, o.k01 & 0xffff, o.k01 >> 16, o.rest & 0xffff, escape_of(lesser_of(kind, o.a, o.b, o.c), from, to), good);
            }
            const u32 goods = __ballot_sync(RG_ALL, good);
            u32 owned = 0;
            if (on_) {  // both lists keep the order of generation
                const int lo = imax(t.begin[own], r) - r, hi = imin(t.end[own], r + 32) - r;
                owned = (hi == 32 ? RG_ALL : (1u << hi) - 1) & ~((1u << lo) - 1);
                const u32 before = owned & ((1u << mate.lane) - 1);
                const int at = good ? t.o[own].base + t.first[own] + __popc(before & goods) : t.o[own].second + t.other[own] + __popc(before & ~goods);
                (mate.lanes + own / RG_GAP)->Q[at] = out;
            }
            __syncwarp();
            if (on_ && !(owned >> mate.lane >> 1)) { t.first[own] += __popc(owned & goods); t.other[own] += __popc(owned & ~goods); }
            __syncwarp();
        }
        if (quiets) { pk.np = (u8)t.first[mate.lane]; pk.nq = (u8)t.other[mate.lane]; }
        __syncwarp();
    }
}
#else
#define GEN_WIDE(f) if (on) plain_##f
#define GEN_TEAM
#define plain_wide_gen(on, X, ret, ret64, pk, kind, tt) ret64 = X.gen_(false, pk, kind, tt, ret)
#define plain_wide_score(on, X, pk, k0, k1, counter, prev) X.score(pk, k0, k1, counter, prev)
#endif
}  // namespace rg
