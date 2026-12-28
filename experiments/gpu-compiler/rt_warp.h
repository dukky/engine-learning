// The runtime of the staged form: what the rules may ask for (ops.txt), with N threads of a warp on one game, the open node in shared memory and
// processors with a part each. The shared work itself (moves, exchange values, tables, rings) is that of ../gpu-search/port/rd_warp.h.
// Every thread of a game runs all of it. A result is the same in all of them. Shared memory is read, then w_apart, then written.
#pragma once
namespace rg {
template <int N, class G>
struct Wt {
    Lane* L; const G& g; short* w; const Params* par; Room& R; int& fp; u32& nodes; bool& finished; u16* moves; u32 lane;
    typedef __typeof__(R.v) Regs;
    __device__ BPos& cur() { return R.cur; }
    __device__ int ply() { return R.v.ply; }
#define W_LANE0(...) { w_sync<N>(); if (lane == 0) { __VA_ARGS__; } w_sync<N>(); }

    // ---- the node ----
    __device__ inline int enter(bool below, u32 ex) {
        const int ply = R.v.ply;
        nodes++;
        if (nodes >= RG_LIMIT(limit, node_limit)) { finished = true; return 0; }
        if (ply >= RG_PLY || fp >= RG_FRAMES - 1) { W_LANE0(L->overflow = 1) finished = true; return 0; }
        const BPos& p = R.cur;
        const bool deeper = fp > R.max_fp;
        const int hm = p.hm;
        w_apart<N>();
        if (deeper) R.max_fp = fp;
        if (hm >= 100) return FIFTY;
        const int past = w_past<N>(g, L, R.ngame, R.null_idx, p, ply, ex, below, lane);
        if (past & 1) return DRAW;
        if (insufficient(p)) return POPC(knights(p)) == 2 ? KNIGHTS : DRAW;
        return past ? UPCOMING : 0;
    }
    // The hash entry, and on the same way what the static evaluation will want: the corrections' sum, a remembered evaluation, the evaluation two plies before.
    __device__ inline u64 probe(bool check, u32 prev) {
        const BPos& p = R.cur;
        const int ply = R.v.ply;
        CorrAt c;
        if (!check) w_corr_index<N>(g, p, prev, c, lane);
        int had, corr, se2;
        const u64 e = w_probe<N>(g, (Slot*)w, w, p.key, p.stm, check ? nullptr : &c, had, corr, !check && ply >= 2 ? L->se + ply - 2 : nullptr, se2, lane);
        w_apart<N>();
        if (!check) { R.c = c; R.corr = corr; R.se2 = se2; }
        R.had = had;
        return e;
    }
    __device__ inline int clock() { return R.cur.hm; }
    __device__ inline void corrections(u32) {}
    __device__ inline int corrected(int raw) {
        const int v = iclamp(r_faded(raw, R.cur.hm, RULE50_DIV) + R.corr, -CORR_BOUND, CORR_BOUND);
        CorrAt c = R.c;
        c.eval = v;
        if (lane == 0) L->C[fp] = c;
        return v;
    }
    // at 0: the open position, whose evaluation `probe` has looked for; 1: the one after the move just made.
    __device__ inline bool remembered(int at, int& v) { const int e = at ? eval_find(g, w, R.next.key) : R.had; if (e == NO_EVAL) return false; v = e; return true; }
    __device__ inline void want(int at) { const int at_ = R.v.ply + at; w_apart<N>(); R.at = at_; }
    __device__ inline bool remembered(int at, int& v, u64 tt) { if (tt && tt_eval(tt) != NONE) { v = tt_eval(tt); return true; } return remembered(at, v); }
    __device__ inline int static_eval(int raw, u64 tt) { return r_refined(tt, corrected(raw), R.v.ply, R.cur.hm); }
    __device__ inline bool has_pieces() { const BPos& p = R.cur; return (side_of(p, p.stm) & ~(pawns(p) | kings(p))) != 0; }
    __device__ inline int fullness() { return rg::fullness(R.cur); }
    __device__ inline void set_eval(int v) { W_LANE0(L->se[R.v.ply] = v) }
    __device__ inline bool is_improving(int v) { return R.v.ply >= 2 && R.se2 != NO_EVAL && v > R.se2; }
    __device__ inline u32 killer(int k) { return *(const Word*)L->kill[R.v.ply] >> (16 * k) & 0xffff; }
    __device__ inline void set_killer(u32 mv) { if (lane == 0) { const u32 k = *(const Word*)L->kill[R.v.ply]; if ((k & 0xffff) != mv) *(Word*)L->kill[R.v.ply] = k << 16 | mv; } }
    __device__ inline u32 counter_at(u32 prev) { return g.o_counter + (R.cur.stm << 12 | mfrom(prev) << 6 | mto(prev)); }
    __device__ inline u32 counter(u32 prev) { return prev && g.counter ? (u16)w[counter_at(prev)] : 0; }
    __device__ inline void set_counter(u32 prev, u32 mv) { if (prev && g.counter && lane == 0) w[counter_at(prev)] = (short)mv; }
    __device__ inline bool is_capture(u32 mv) { return rg::is_capture(R.cur, mv); }
    __device__ inline bool rook_takes_minor(u32 mv) { const int k = kind_at(R.cur, mto(mv)); return kind_at(R.cur, mfrom(mv)) == ROOK && (k == KNIGHT || k == BISHOP); }
    __device__ inline bool safe(const Picker&, u32 mv, u64 thr) { return (thr & (BIT(mfrom(mv)) | BIT(mto(mv)))) == 0; }
    __device__ inline int capture_history(u32 mv) { return g.capture ? w[cap_at(g, R.cur, mv)] : 0; }
    __device__ inline bool quiet_is_good(u32 mv, u32 prev, u64 thr) {
        const BPos& p = R.cur;
        const int row = g.cont_bits ? cont_row(p, prev) : -1;
        const int h = w[hist_at(g, p.stm, g.threat ? thr : 0, mv)], ch = row < 0 ? 0 : w[cont_at(g, row, kind_at(p, mfrom(mv)), mto(mv))];
        return h > 0 || ch > 0;
    }
    __device__ inline int lmr(int depth, int idx) { return GEN_LMR(depth * 64 + idx); }
    // The entry a returning node leaves: kept until `gen_return`, which loads the table's set and the parent's frame together.
    __device__ inline void store(int depth, int score, bool has_eval, int raw, int bound, u32 mv, bool pv) {
        const int s = to_tt(score, R.v.ply);
        w_apart<N>();
        R.put_depth = (short)depth; R.put_score = s; R.put_raw = (short)(has_eval ? raw : NONE); R.put_eval = has_eval; R.put_bound = (u8)bound; R.put_move = (u16)mv; R.put_pv = pv; R.put = 1;
    }
    __device__ inline void set_tried(Picker&, int i, u32 mv) { if (lane == 0) L->tried[R.v.base + i] = (u16)mv; }
    __device__ inline u32 tried(const Picker&, int i) { return L->tried[R.v.base + i]; }
    // One thread a move, in the order of the threads where two move the same entry. n: how many of the threads may be on.
    __device__ inline void add_capture_each(bool on, int n, u32 mv, int d) { if (g.capture) w_age<N>(w, on ? cap_at(g, R.cur, mv) : 0, on, d, n, lane); }
    __device__ inline void add_capture(u32 mv, int d) { W_LANE0(if (g.capture) age(w[cap_at(g, R.cur, mv)], d)) }
    __device__ inline void add_quiet_each(bool on, int n, const Picker&, u32 mv, u32 prev, u64 thr, int d, int continuation) {
        const BPos& p = R.cur;
        const int row = g.cont_bits ? cont_row(p, prev) : -1;
        w_age<N>(w, on ? hist_at(g, p.stm, g.threat ? thr : 0, mv) : 0, on, d, n, lane);
        if (row >= 0) w_age<N>(w, on ? cont_at(g, row, kind_at(p, mfrom(mv)), mto(mv)) : 0, on, continuation, n, lane);
    }
    __device__ inline void add_quiet(const Picker&, u32 mv, u32 prev, u64 thr, int d, int continuation) {
        const BPos& p = R.cur;
        const int row = g.cont_bits ? cont_row(p, prev) : -1;
        W_LANE0(age(w[hist_at(g, p.stm, g.threat ? thr : 0, mv)], d); if (row >= 0) age(w[cont_at(g, row, kind_at(p, mfrom(mv)), mto(mv))], continuation))
    }
    __device__ inline void correct(int depth, int best, u32 best_move, int bound) {
        const BPos& p = R.cur;
        const CorrAt c = L->C[fp];
        if (!g.corr_bits || (best_move && (promo_kind(best_move) >= 0 || rg::is_capture(p, best_move))) || !r_teaches(best, c.eval, bound)) return;
        const int d = r_correction_step(best - c.eval, depth);
        w_sync<N>();
        for (u32 k = lane; k < (c.cont >= 0 ? 5u : 4u); k += N) {
            short* at = w + w_corr_place(g, c, p.stm, k);
            *at = (short)iclamp(r_aged(*at, d, CORR_LIMIT), -CORR_LIMIT, CORR_LIMIT);
        }
        w_sync<N>();
    }
    template <int M>
    static __device__ inline void w_age(short* w, u32 at, bool on, int d, int n, u32 lane) {  // w_gravity with the rules' formula
        int turn = 0;
        const u32 id = on ? at : 0x80000000u | lane;
        for (int o = 1; o < n; o++) { const u32 y = __shfl_up_sync(w_mask<M>(), id, o); if (lane >= (u32)o && y == id) turn++; }
        for (int t = 0;; t++) {
            w_sync<M>();
            if (on && turn == t) age(w[at], d);
            w_sync<M>();
            if (!w_ballot<M>(on && turn > t)) break;
        }
    }

    // ---- moves ----
    __device__ inline void open_lists() {  // a node below: its lists begin behind ours. Between two w_sync.
        const Picker& pk = R.v.pk;
        const int base = R.v.base + room4(imax(2 * room4(pk.nu), pk.n)), tbase = R.v.tbase + pk.nt;
        w_apart<N>();
        R.v.base = (short)base; R.v.tbase = (short)tbase;
    }
    __device__ inline bool make(Picker&, u32 mv) {
        BPos d;
        w_make<N>(R.cur, mv, d, g.table, lane);
        w_apart<N>();
        R.next = d;
        w_put_pos<N>(L, R.ngame, R.v.ply + 1, d, lane);
        return w_in_check<N>(d, lane);
    }
    __device__ inline int make_null() {
        BPos d;
        rg::make_null(R.cur, d);
        w_put_pos<N>(L, R.ngame, R.v.ply + 1, d, lane);
        const int was = R.null_idx, now = R.ngame + R.v.ply + 1;
        w_apart<N>();
        R.next = d; R.null_idx = now;
        return was;
    }
    __device__ inline void unmake_null(int was) { R.null_idx = was; }
    __device__ inline bool see_ge(u32 mv, int t) { return rg::see_ge(R.cur, mv, t); }
    __device__ inline int two_knights() {
        int v = 0;
        w_sync<N>();
        if (lane == 0) v = rg::two_knights(R.cur, R.v.ply, L->scratch_mv);
        return (int)w_from<N>((u32)v, 0);
    }
    __device__ inline bool gives_check(Picker&, u32 mv) { return rg::gives_check(R.cur, check_info(R.cur), mv); }
    __device__ inline bool any_special(const Picker& pk, u32 k0, u32 k1, u32 counter, u32 ex) {
        const BPos p = R.cur;
        const CheckInfo ci = check_info(p);
        const u32* list = L->Q + R.v.base;
        const int count = pk.pending;
        bool special = false;
        for (int i = lane; i < count; i += N) { const u32 m = list[i]; special |= m == k0 || m == k1 || m == counter || m == ex || rg::gives_check(p, ci, m); }
        return w_ballot<N>(special) != 0;
    }
    __device__ inline void retain(Picker& pk, u32 k0, u32 k1, u32 counter) {
        const BPos p = R.cur;
        const CheckInfo ci = check_info(p);
        for (int l = 0; l < 2; l++) {
            u32* q = L->Q + R.v.base + (l ? room4(pk.nu) : 0);
            const int n = l ? pk.nq : pk.np;
            int kept = 0;
            w_sync<N>();
            for (int r = 0; r < n; r += N) {
                const int i = r + lane;
                bool keep = false;
                u32 v = 0;
                if (i < n) { v = q[i]; const u32 m = quiet_move(v); keep = m == k0 || m == k1 || m == counter || rg::gives_check(p, ci, m); }
                const u32 here = w_ballot<N>(keep);
                if (keep) ((int*)L->scratch)[kept + __popc(here & ((1u << lane) - 1))] = (int)v;
                kept += __popc(here);
            }
            w_sync<N>();
            bool tie = false;  // two of one score: the list stays as it was
            if (kept > 1) {
                for (int i = lane; i < kept; i += N) for (int j = 0; j < i; j++) tie |= (u32)((int*)L->scratch)[j] >> 15 == (u32)((int*)L->scratch)[i] >> 15;
                tie = w_ballot<N>(tie) != 0;
            }
            if (tie) continue;
            for (int i = lane; i < kept; i += N) q[i] = (u32)((int*)L->scratch)[i];
            if (l) pk.nq = (u8)kept; else pk.np = (u8)kept;
        }
        w_sync<N>();
    }
    __device__ inline u32 pick(Picker& pk, u32 tt_move) {
        const int ng = pk.ng, np = pk.np, nq = pk.nq, nb = pk.nb, base = R.v.base, tbase = R.v.tbase;
        const bool first = pk.tt_pending != 0;
        u32 mv = 0;
        int stage = SG_TT;
        w_apart<N>();
        if (first) { pk.tt_pending = 0; mv = tt_move; }
        else if (ng) { mv = w_take_capture<N>(L->A + tbase, 1, ng, lane); pk.ng = (u8)(ng - 1); stage = SG_GOOD; }
        else if (np | nq) {
            const bool first_list = np != 0;
            mv = w_take_quiet<N>(L->Q + base + (first_list ? 0 : room4(pk.nu)), first_list ? np : nq, lane);
            if (first_list) pk.np = (u8)(np - 1); else pk.nq = (u8)(nq - 1);
            stage = first_list ? SG_PRIORITY : SG_QUIET;
        } else if (nb) { mv = w_take_capture<N>(L->A + tbase + pk.nt - 1, -1, nb, lane); pk.nb = (u8)(nb - 1); stage = SG_BAD; }
        pk.stage = (u8)stage;
        return mv;
    }
    // kind ANY: only, is there a legal move at all? One call of the generator for both, it is large.
    __device__ inline u64 gen(Picker& pk, int kind, u32 tt_move, int& count) {
        const bool list = kind != ANY, caps = kind == CAPTURES || kind == PROBCUT;
        const BPos p = R.cur;
        const int base = R.v.base, tbase = R.v.tbase;
        u64 lost[3] = {0, 0, 0};
        WMaps m;
        m.all = 0;
        const WMoves o = w_gen<N>(p, caps, list ? tt_move : 0, nullptr, moves, L->Q + base, list ? RG_ARENA - base : 0, list && !caps ? &m : nullptr, lane);
        const int n = count = o.nt + o.nu + o.found;
        if (!list) return 0;
        if (caps) {
            const u64 them = side_of(p, p.stm ^ 1), guarded = pawn_att(pawns(p) & them, p.stm ^ 1) & them;
            lost[0] = guarded & pawns(p);
            lost[1] = guarded & (pawns(p) | knights(p) | bishops(p));
            lost[2] = lost[1] | (guarded & rooks(p));
        } else {
            Threats t;
            t.pawn = m.pawn; t.minor = m.minor; t.rook = m.rook; t.pad = m.all;
            W_LANE0(L->T[fp] = t)
        }
        w_apart<N>();
        pk.n = (short)n;
        if (!n) return m.all;
        if (base + room4(2 * n) > RG_ARENA || tbase + n > RG_TACTICS || o.nt > W_LIST) { W_LANE0(L->overflow = 2) finished = true; return m.all; }
        int ng = 0, nb = 0;
        for (int r = 0; r < o.nt; r += N) {  // the captures' exchange values
            const int i = r + lane;
            int what = 0;  // 1 good, 2 bad, 0 left out
            Ent e;
            e.sc = 0; e.mv = 0;
            if (i < o.nt) {
                const u32 mv = moves[i];
                const int mover = kind_at(p, mfrom(mv));
                const u64 gone = !caps ? 0 : mover == KNIGHT || mover == BISHOP ? lost[0] : mover == ROOK ? lost[1] : mover == QUEEN ? lost[2] : 0;
                if (!((gone >> mto(mv)) & 1)) {
                    const int v = see(p, mv);
                    if (!caps || v >= 0) {
                        e.sc = capture_rank(p, mv, v);
                        if (!caps && g.capture) e.sc += w[cap_at(g, p, mv)] / CAPTURE_DIV;
                        e.mv = mv;
                        what = v >= 0 ? 1 : 2;
                    }
                }
            }
            const u32 goods = w_ballot<N>(what == 1), bads = w_ballot<N>(what == 2), below = (1u << lane) - 1;
            if (what == 1) L->A[tbase + ng + __popc(goods & below)] = e;
            if (what == 2) L->A[tbase + o.nt - 1 - nb - __popc(bads & below)] = e;
            ng += __popc(goods); nb += __popc(bads);
        }
        w_sync<N>();
        const int arena = base + room4(2 * n), most = R.max_arena;
        w_apart<N>();
        if (arena > most) R.max_arena = arena;
        pk.nt = (u8)o.nt; pk.nu = pk.pending = (u8)o.nu; pk.ng = (u8)ng; pk.nb = (u8)nb; pk.np = pk.nq = 0; pk.stage = 0; pk.tt_pending = o.found;
        return m.all;
    }
    __device__ inline void score(Picker& pk, u32 k0, u32 k1, u32 counter, u32 prev) {
        const BPos p = R.cur;
        const int us = p.stm, count = pk.pending, base = R.v.base, second = base + room4(pk.nu), row = g.cont_bits ? cont_row(p, prev) : -1;
        u32* list = L->Q;
        const Threats t = L->T[fp];
        const u64 all = g.threat ? t.pad : 0;
        int np = 0, nq = 0;
        w_sync<N>();
        for (int r = 0; r < count; r += N) {
            const int i = r + lane;
            bool good = false;
            u32 out = 0;
            if (i < count) {
                const u32 m = list[base + i];
                const int from = mfrom(m), to = mto(m), kind = kind_at(p, from);
                out = quiet_entry(m, w[hist_at(g, us, all, m)], row < 0 ? 0 : w[cont_at(g, row, kind, to)], k0, k1, counter, escape_of(lesser_of(kind, t.pawn, t.minor, t.rook), from, to), good);
            }
            const u32 goods = w_ballot<N>(good), here = count - r >= N ? w_all<N>() : (1u << (count - r)) - 1, below = (1u << lane) - 1;
            if (i < count) list[good ? base + np + __popc(goods & below) : second + nq + __popc(~goods & below)] = out;
            np += __popc(goods); nq += __popc(here & ~goods);
            w_sync<N>();
        }
        pk.pending = 0; pk.np = (u8)np; pk.nq = (u8)nq;
    }

    // ---- the root ----
    __device__ inline int next_depth(int n) {
        const int depth = L->D;
        if (depth >= g.max_depth || (depth && L->plain != 1 && (L->plain ? n == 1 || over_soft(L, L->own_soft, 1, n, nodes - L->spent)
                                                                         : over_soft(L, RG_LIMIT(soft, soft_limit), RG_LIMIT(rule, soft_rule), n, nodes)))) return 0;
        W_LANE0(L->D = depth + 1)
        return depth + 1;
    }
    __device__ inline int last_score() { return L->best_score; }
    __device__ inline u32 root_move_first(u32 tt_move) { return tt_move; }
    __device__ inline u32 root_move(int i) { return L->R[i]; }
    __device__ inline void root_mark() { if (RG_LIMIT(rule, soft_rule) || L->plain == 2) W_LANE0(L->root_from = nodes) }
    __device__ inline void root_count(u32 mv, int n) { if (RG_LIMIT(rule, soft_rule) || L->plain == 2) W_LANE0(L->RN[root_slot(L, n, mv)] += nodes - L->root_from) }
    __device__ inline void set_window_move(u32 mv) { W_LANE0(L->res.move = mv) }
    __device__ inline u32 window_move() { return L->res.move; }
    __device__ inline void store_root(int depth, int score, int bound, u32 mv) {
        Slot* const set = w_set(g, (Slot*)w, R.cur.key);
        WEntry<N> x;
        w_sync<N>();
        w_entry<N>(g, set, x, true, lane);
        w_store<N>(g, set, x, R.age, R.cur.key, depth, to_tt(score, 0), false, 0, bound, mv, true, lane);
        w_sync<N>();
    }
    __device__ inline void depth_done(int score, u32 mv, int n) {
        const int stable = L->stable, had = L->best_score, depth = L->D;
        const u32 old = L->best_move;
        W_LANE0(L->before = had; L->best_score = score; L->stable = mv && mv != old ? 0 : stable + 1; L->completed = depth)
        if (!mv) return;
        W_LANE0(L->best_move = mv)
        int at = -1;
        for (int i = lane; i < n; i += N) if (L->R[i] == mv) at = i;
        at = w_max<N>(at);
        if (at > 0) { const u32 head = L->R[0]; W_LANE0(L->R[at] = head; L->R[0] = mv) }
    }
    __device__ inline void no_move(bool check) { W_LANE0(L->completed = 0; L->best_score = 0; L->res.score = check ? -MATE : 0; L->overflow = 4) }
    __device__ inline void order_root(u32 tt_move, int n) {
        const BPos p = R.cur;
        const WMaps mp = w_threats<N>(p, p.stm ^ 1, occ_of(p), lane);
        w_sync<N>();
        for (int i = lane; i < n; i += N) {
            const u32 m = L->R[i];
            const int from = mfrom(m); const bool capture = rg::is_capture(p, m);
            const u64 lesser = lesser_of(kind_at(p, from), mp.pawn, mp.minor, mp.rook);
            const int s = r_root_score(tt_move && m == tt_move, capture, capture ? w_see(p, m) : 0, w[hist_at(g, p.stm, g.threat ? mp.all : 0, m)], move_bonus(m), escape_of(lesser, from, mto(m)));
            L->scratch_mv[i] = (u16)m;
            ((int*)L->scratch)[i] = (s + 40000) << 8 | (255 - i);  // the old order decides between equals
        }
        w_sync<N>();
        u32 top = 0;
        for (int i = lane; i < n; i += N) {
            const int key = ((int*)L->scratch)[i];
            int at = 0;
            for (int j = 0; j < n; j++) at += ((int*)L->scratch)[j] > key;
            L->R[at] = L->scratch_mv[i];
            if (!at) top = L->scratch_mv[i];
        }
        top = w_or<N>(top);
        const u32 has = L->best_move;
        if (!has) W_LANE0(L->best_move = top)
        w_sync<N>();
    }
};

// A frame put away, and back to the caller: its frame and position, and the entry the node leaves, all asked for together.
template <int N>
__device__ inline void gen_push(Lane* L, int fp, const GenFrame& f, u32 lane) { w_copy<N>((GenFrame*)L->F + fp, &f, sizeof(GenFrame), lane); }
template <int N, class G>
__device__ inline void gen_return(Lane* L, const G& g, short* w, Room& R, int& fp, u32 lane) {
    const int back = R.v.ply - R.v.up;
    const bool put = R.put;
    Slot* const set = w_set(g, (Slot*)w, R.cur.key);
    w_sync<N>();
    WEntry<N> x;
    w_entry<N>(g, set, x, put, lane);
    fp--;
    constexpr u32 OF_FRAME = sizeof(GenFrame) / sizeof(Piece), ROUNDS = (OF_FRAME + N - 1) / N, IN_POS = sizeof(BPos) / sizeof(Piece), OF_POS = (IN_POS + N - 1) / N;
    Piece up[ROUNDS], before[OF_POS];
#ifndef GPU_EMU
#pragma unroll
#endif
    for (u32 k = 0; k < ROUNDS; k++) if (lane + k * N < OF_FRAME) up[k] = ((const Piece*)((const GenFrame*)L->F + fp))[lane + k * N];
#ifndef GPU_EMU
#pragma unroll
#endif
    for (u32 k = 0; k < OF_POS; k++) if (lane + k * N < IN_POS) before[k] = ((const Piece*)(L->P + back))[lane + k * N];
    if (put) w_store<N>(g, set, x, R.age, R.cur.key, R.put_depth, R.put_score, R.put_eval, R.put_raw, R.put_bound, R.put_move, R.put_pv, lane);
    w_sync<N>();
#ifndef GPU_EMU
#pragma unroll
#endif
    for (u32 k = 0; k < ROUNDS; k++) if (lane + k * N < OF_FRAME) ((Piece*)&R.v)[lane + k * N] = up[k];
#ifndef GPU_EMU
#pragma unroll
#endif
    for (u32 k = 0; k < OF_POS; k++) if (lane + k * N < IN_POS) ((Piece*)&R.cur)[lane + k * N] = before[k];
    R.v.ply = (u8)back; R.put = 0;
    w_sync<N>();
}
}  // namespace rg
