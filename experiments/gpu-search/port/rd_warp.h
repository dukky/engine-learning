// The search of rd_lane.h with the 32 threads of a warp playing ONE game together, the net included: same tables, same results.
// Include rd_lane.h and cuda/net_fast.h first; built with -DRG_WARPGAME (cuda/warp.h has the kernel).
//
// Rules of this file. Every thread of the warp runs all of it, so a branch is taken by all or by none unless it says otherwise.
// A plain variable is the same in all threads ("common"); one that differs by thread is computed from `lane`. The open node and what
// belongs to the search as a whole stand once a warp, in shared memory (Room). The CPU stand-in runs the threads one after another
// between two exchanges, so there each thread has a Room of its own, and memory that all see is written by one thread alone, with
// w_sync() before it (all have read) and after it (it is written). On a card before Volta a warp goes in step and these cost nothing. Later ones
// (RTX 5090) let threads run apart: there w_sync() is an instruction, and w_apart() stands wherever the shared Room is read and then changed.
#pragma once

#ifdef RG_WSUB
#define W_SUB_PASS , D->sub
#define W_SUBD(k) { u32* const marks = D->sub; W_SUB(k) }
#else
#define W_SUB_PASS
#define W_SUBD(k)
#endif
namespace rg {
typedef u32 __attribute__((may_alias)) Word;  // a word of any structure
typedef u64 __attribute__((may_alias)) Word64;
#ifdef GPU_EMU
#define W_CONST static const
#else
#define W_CONST __constant__ const
#endif
#define W_ALL 0xffffffffu
#if defined(GPU_EMU) && !defined(W_APART)
#define W_OWN  // the stand-in: a Room a thread. With -DW_APART the threads of a game share one as on the card, and each runs as far ahead as it can
#endif
#ifdef W_BUSY  // the stand-in counts how many threads have work of their own, by kind of shared work
struct WBusy { const char* name; unsigned long long threads, times; };
static WBusy w_busy[12] = {{"generation: pieces"}, {"captures' exchange"}, {"quiets scored"}, {"list picked from"}, {"table loads"}, {"key numbers"}, {"check lines"}, {"earlier positions"}, {"histories changed"}, {"corrections"}, {"emit"}, {"store: entries"}};
static struct WBusyEnd { ~WBusyEnd() { for (auto& b : w_busy) if (b.times) fprintf(stderr, "BUSY %-20s %5.1f of 32 threads, %llu times\n", b.name, 32.0 * b.threads / b.times, b.times / 32); } } w_busy_end;
#define W_AT_WORK(k, on) { w_busy[k].threads += (on) ? 1 : 0; w_busy[k].times++; }
#else
#define W_AT_WORK(k, on)
#endif
// N: threads a game has, 32 or, when several games share a warp, 16 or 8 neighbours. What follows is among those; games of a warp that are in
// different steps take turns, and a thread never looks at one of another game.
template <int N> __device__ inline u32 w_base() { return N == 32 ? 0 : threadIdx.x & 31 & ~(u32)(N - 1); }
template <int N> __host__ __device__ constexpr u32 w_all() { return N == 32 ? W_ALL : (1u << (N & 31)) - 1; }
template <int N> __device__ inline u32 w_mask() { return N == 32 ? W_ALL : ((1u << (N & 31)) - 1) << w_base<N>(); }  // must name just the threads that come
template <int N> __device__ inline void w_sync() {
#ifdef GPU_EMU
    __syncwarp();
#elif __CUDA_ARCH__ >= 700  // threads of a warp may run apart there
    __syncwarp(w_mask<N>());
#else  // a warp's instructions go in order; only the compiler must not move loads and stores over this
    asm volatile("" : : : "memory");
#endif
}
// Between reading what the threads of a game share and changing it. Cards before Volta need nothing here: a warp goes in step. On later ones, and in the
// stand-in with -DW_APART, a thread may run ahead, and one that comes after would read what is already changed (x++ would count twice).
template <int N> __device__ inline void w_apart() {
#if defined(W_APART) || (!defined(GPU_EMU) && __CUDA_ARCH__ >= 700)
    w_sync<N>();
#endif
}
template <int N> __device__ inline u32 w_ballot(bool v) { const u32 b = __ballot_sync(w_mask<N>(), v); return N == 32 ? b : b >> w_base<N>() & ((1u << (N & 31)) - 1); }
template <int N> __device__ inline u32 w_from(u32 v, int t) { return __shfl_sync(w_mask<N>(), v, (int)w_base<N>() + t); }
template <int N> __device__ inline u64 w_from64(u64 v, int t) { const u32 lo = w_from<N>((u32)v, t), hi = w_from<N>((u32)(v >> 32), t); return (u64)hi << 32 | lo; }
template <int N> __device__ inline u32 w_or(u32 v) { for (int o = N / 2; o; o >>= 1) v |= __shfl_xor_sync(w_mask<N>(), v, o); return v; }
template <int N> __device__ inline u32 w_xor(u32 v) { for (int o = N / 2; o; o >>= 1) v ^= __shfl_xor_sync(w_mask<N>(), v, o); return v; }
template <int N> __device__ inline int w_sum(int v) { for (int o = N / 2; o; o >>= 1) v += __shfl_xor_sync(w_mask<N>(), v, o); return v; }
template <int N> __device__ inline int w_max(int v) { for (int o = N / 2; o; o >>= 1) { const int x = __shfl_xor_sync(w_mask<N>(), v, o); v = v > x ? v : x; } return v; }
template <int N> __device__ inline u64 w_or64(u64 v) { const u32 lo = w_or<N>((u32)v), hi = w_or<N>((u32)(v >> 32)); return (u64)hi << 32 | lo; }
template <int N> __device__ inline u64 w_xor64(u64 v) { const u32 lo = w_xor<N>((u32)v), hi = w_xor<N>((u32)(v >> 32)); return (u64)hi << 32 | lo; }
template <int N> __device__ inline u32 w_before(u32 v, u32 lane, u32& total) {  // sum over the threads before this one
    u32 s = v;
    for (int o = 1; o < N; o <<= 1) { const u32 y = __shfl_up_sync(w_mask<N>(), s, o); if (lane >= (u32)o) s += y; }
    total = w_from<N>(s, N - 1);
    return s - v;
}
__device__ inline int w_nth(u64 x, int n) {  // the square of set bit n (from 0), which must be there
    u32 w = (u32)x;
    int at = 0, c = __popc(w);
    if (n >= c) { n -= c; at = 32; w = (u32)(x >> 32); }
    for (int s = 16; s; s >>= 1) {
        c = __popc(w & ((1u << s) - 1));
        if (n >= c) { n -= c; at += s; w >>= s; }
    }
    return at;
}

constexpr int W_LIST = 128;  // captures and promotions of a position; a search that ever had more would stop and say so
struct Room {
    Frame f;         // the open node
    BPos cur;        // and its position
    BPos next;       // the position after the move being played (PH_GO to PH_REDUCE)
    CorrAt c;        // its correction entries, from PH_BODY to PH_EVALED
    int at, after;   // PH_EVALWAIT evaluates the position at ply `at` and goes on with phase `after`
    int value;       // the evaluation it found
    int put_depth, put_score, put_bound;  // PH_STORE: what the open node leaves in the hash table before it returns
    u32 put_move, put_pv;
    int live;        // 0: the search has not begun, and only the Lane is filled
    int fp, phase, ret;
    u32 nodes;
    int ngame, null_idx, age, max_fp, max_arena, evals;
    int se2;         // the evaluation two plies before (NO_EVAL: none), from PH_BODY to PH_EVALED
};
#ifndef W_MGROUPS
#define W_MGROUPS 1  // and on those that make the moves: 1, 2 or 4
#endif
#ifndef W_GROUPS
#define W_GROUPS 1  // games a warp on the processors that walk the trees: 1, 2 or 4
#endif
struct Desk {  // a warp's shared memory
#ifdef RG_WSUB
    u32 sub[32];
#endif
    struct ForNet { u32 share[NW_LIST]; };                                   // the net's list of inputs
    struct ForMoves { u16 mv[W_LIST]; };                                     // a game's moves being made or sorted
    union {
#ifndef W_OWN  // in the stand-in each thread has a Room of its own
        Room walkers[W_GROUPS];
        struct { Room room[W_MGROUPS]; ForMoves moves[W_MGROUPS]; } movers;
        struct { Room room; nf::Kept kept; union { ForNet net; ForMoves moves[W_MGROUPS]; }; };  // kept: what a game's accumulators hold
#else
        struct { ForMoves moves[W_MGROUPS]; } movers;
        struct { nf::Kept kept; union { ForNet net; ForMoves moves[W_MGROUPS]; }; };
#endif
    };
};

// The futility bound (futility_of) is worked out once a node, in PH_GEN, and kept in Frame::est, which this search does not use otherwise: W_ONCE.
#ifndef W_ONCE
#define W_ONCE 1
#endif
#if W_ONCE
#define W_FUTILITY(p) ((int)f.est)
#else
#define W_FUTILITY(p) futility_of(f, p, par)
#endif
// ---- frames and positions, 16 bytes a thread and load (W_QUADS), or a word ----
#ifndef W_QUADS
#define W_QUADS 1
#endif
struct alignas(16) Word4 { u32 a, b, c, d; } __attribute__((may_alias));
#if W_QUADS
typedef Word4 Piece;
#else
typedef Word Piece;
#endif
template <int N>
__device__ inline void w_copy(void* to, const void* from, u32 bytes, u32 lane) {
    for (u32 i = lane; i < bytes / sizeof(Piece); i += N) ((Piece*)to)[i] = ((const Piece*)from)[i];
}
template <int N>
__device__ inline void w_push(Lane* L, int fp, const Frame& f, u32 lane) {
    w_copy<N>(L->F + fp, &f, sizeof(Frame), lane);
}
template <int N>
__device__ inline void w_pop(const Lane* L, int fp, int ply, Frame& f, BPos& p, u32 lane) {
#ifdef W_OWN
    w_sync<N>();
    f = L->F[fp]; p = L->P[ply];
    w_sync<N>();
#else
    w_copy<N>(&f, L->F + fp, sizeof(Frame), lane);
    w_copy<N>(&p, L->P + ply, sizeof(BPos), lane);
    w_sync<N>();
#endif
}
template <int N>
__device__ inline void w_put_pos(Lane* L, int ngame, int ply, const BPos& d, u32 lane) {  // the position at `ply` and its key in the line
    w_sync<N>();
    if (lane == 0) { L->P[ply] = d; L->K[ngame + ply] = d.key; }
    w_sync<N>();
}

// ---- lines ----
// The numbers of the key sequence for all games (0 for none).
static inline std::vector<u64> w_table() {
    std::vector<u64> t;
    t.push_back(0);
    for (u32 n = 1; n <= 793; n++) t.push_back(zob(n));
    return t;
}
// The squares attacked by the piece of kind k on sq; each thread its own.
__device__ inline u64 w_reach(int k, int sq, u64 occ) {
    u64 r = 0;
    if (k == BISHOP || k == QUEEN) r = bishop_att(sq, occ);
    if (k == ROOK || k == QUEEN) r |= rook_att(sq, occ);
    if (k == KNIGHT) r = knight_att(BIT(sq));
    if (k == KING) r = king_att(BIT(sq));
    return r;
}
__device__ inline u64 w_whole_line(int a, int b) {  // the line through two squares that share one
    return (a & 7) == (b & 7) ? file_line(a) : (a >> 3) == (b >> 3) ? rank_line(a) : ((a & 7) < (b & 7)) == (a < b) ? diag_mask(a) : anti_mask(a);
}
// Is the side to move in check? The four lines from the king by a thread each.
template <int N>
__device__ inline bool w_in_check(const BPos& p, u32 lane) {
    const u64 occ = occ_of(p), them = side_of(p, p.stm ^ 1);
    const int k = CTZ(kings(p) & ~them);
    const u64 kb = BIT(k);
    if ((pawn_att(kb, p.stm) & pawns(p) & them) | (knight_att(kb) & knights(p) & them)) return true;
    bool hit = false;
    for (int l = N > 4 ? lane & 3 : lane; l < 4; l += N) {
        const u64 mask = l == 0 ? diag_mask(k) : l == 1 ? anti_mask(k) : l == 2 ? file_line(k) & ~kb : rank_line(k) & ~kb, from = (l < 2 ? diag_sliders(p) : ortho_sliders(p)) & them;
        hit |= (line_att(occ, mask, k) & from) != 0;
    }
    return w_ballot<N>(hit) != 0;
}
struct WMaps { u64 pawn, minor, rook, all; };
// What side `by` attacks, by the least of its pieces: a thread a piece.
template <int N>
__device__ inline WMaps w_threats(const BPos& p, int by, u64 occ, u32 lane) {
    const u64 mine = side_of(p, by), pieces = mine & ~pawns(p);
    const u32 n = POPC(pieces);
    WMaps m;
    m.pawn = pawn_att(pawns(p) & mine, by);
    u64 minor = 0, rook = 0, more = 0;
    for (u32 t = lane; t < n; t += N) {
        const int s = w_nth(pieces, t), k = kind_at(p, s);
        const u64 r = w_reach(k, s, occ);
        if (k <= BISHOP) minor |= r; else if (k == ROOK) rook |= r; else more |= r;
    }
    m.minor = m.pawn | w_or64<N>(minor);
    m.rook = m.minor | w_or64<N>(rook);
    m.all = m.rook | w_or64<N>(more);
    return m;
}

// ---- a move made: the parts of the key by a thread each ----
template <int N>
__device__ inline void w_make(const BPos& src, u32 m, BPos& d, const u64* table, u32 lane) {
    const int us = src.stm, from = mfrom(m), to = mto(m), kind = mkind(m);
    const int pc = kind_at(src, from), cap = kind == 5 ? PAWN : kind_at(src, to);
    const int cap_sq = kind == 5 ? (us == 0 ? to - 8 : to + 8) : to, placed = kind >= 1 && kind <= 4 ? kind : pc;
    BPos q = src;
    if (cap >= 0) lift(q, cap_sq);
    lift(q, from);
    place(q, us, placed, to);
    const int rf = to > from ? to + 1 : to - 2, rt = to > from ? to - 1 : to + 1;
    if (kind == 6) { lift(q, rf); place(q, us, ROOK, rt); }
    q.hm = pc == PAWN || cap >= 0 ? 0 : src.hm + 1;
    q.ep = 64;
    if (pc == PAWN && (to - from == 16 || from - to == 16) && ep_capturable(q, to, us ^ 1)) q.ep = (u8)((from + to) >> 1);
    const int castle = src.castle & ~(rights_lost(from) | rights_lost(to));
    q.castle = (u8)castle;
    q.stm = (u8)(us ^ 1);
    const auto piece = [](int c, int k, int sq) { return (u32)((c * 6 + k) * 64 + sq + 1); };
    u64 part = 0;
    for (u32 k = lane; k < 10; k += N) {  // which numbers of the key sequence are this thread's
        u32 n = 0;
        if (k == 0) n = 793;
        if (k == 1) n = piece(us, pc, from);
        if (k == 2) n = piece(us, placed, to);
        if (k == 3 && cap >= 0) n = piece(us ^ 1, cap, cap_sq);
        if (kind == 6) { if (k == 4) n = piece(us, ROOK, rf); if (k == 5) n = piece(us, ROOK, rt); }
        if (k == 6 && src.ep < 64) n = 784u + (src.ep & 7) + 1;
        if (k == 7 && q.ep < 64) n = 784u + (q.ep & 7) + 1;
        if (castle != src.castle) { if (k == 8) n = 768u + src.castle + 1; if (k == 9) n = 768u + (u32)castle + 1; }
        part ^= __ldg(table + n);
    }
    q.key = src.key ^ w_xor64<N>(part);
    d = q;
}

// ---- corrections: twelve hashes by a thread each ----
W_CONST u64 w_corr_mul[12] = {0x04ABCDAB2DBC1C77ull, 0x1854234621EBEA3Bull, 0x21709310D5842321ull, 0x64374F030C657BB7ull, 0xEB4995A65D3437A3ull, 0x8D6E3FF40D57462Full,
                              0xE9686BEFA32F445Full, 0x99A4FA061C160B2Bull, 0x753B4FAC0276969Bull, 0x07F4651D4E08B4EFull, 0x83EEEB6E10D13959ull, 0xE2D49E4A4CAE7BE7ull};
template <int N, class G>
__device__ inline void w_corr_index(const G& g, const BPos& p, u32 prev, CorrAt& c, u32 lane) {
    c.slot[0] = c.slot[1] = c.slot[2] = c.slot[3] = 0;
    c.cont = (short)cont_row(p, prev);
    c.pad = 0; c.eval = 0;
    if (!g.corr_bits) return;
    u32 a = 0, b = 0;
    for (u32 k = lane; k < 12; k += N) {
        const int kind = k >> 1, black = k & 1;
        const u32 h = (u32)(corr_hash(of_kind(p, kind) & side_of(p, black), w_corr_mul[k]) >> 48);
        if (kind == PAWN) a ^= h;
        else {
            if (black) b ^= h; else a ^= h << 16;
            if (kind == KNIGHT || kind == BISHOP || kind == KING) b ^= h << 16;
        }
    }
    a = w_xor<N>(a); b = w_xor<N>(b);
    const int s = 16 - g.corr_bits;
    c.slot[0] = (u16)((a & 0xffff) >> s); c.slot[1] = (u16)(a >> 16 >> s);
    c.slot[2] = (u16)((b & 0xffff) >> s); c.slot[3] = (u16)(b >> 16 >> s);
}
template <class G>
__device__ inline u32 w_corr_place(const G& g, const CorrAt& c, int stm, int k) {  // k 0-4
    return k == 4 ? g.o_ccorr + (u32)(stm * 768 + imax(c.cont, 0)) : corr_at(g, stm, k, c.slot[k & 3]);
}
template <int N, class G>
__device__ inline void w_corr_update(const G& g, short* w, const CorrAt& c, const BPos& p, int depth, int best, u32 best_move, int bound, u32 lane) {
    if (!g.corr_bits || iabs(best) >= 25000 - MAXP) return;
    if (best_move && (promo_kind(best_move) >= 0 || is_capture(p, best_move))) return;
    if (bound == LOWER && best <= c.eval) return;
    if (bound == UPPER && best >= c.eval) return;
    const int bonus = iclamp((best - c.eval) * depth / 5, -(1105 / 4), 1105 / 4);
    w_sync<N>();
    for (u32 k = lane; k < (c.cont >= 0 ? 5u : 4u); k += N) {
        short* at = w + w_corr_place(g, c, p.stm, k);
        const int v = *at;
        *at = (short)iclamp(v + bonus - v * iabs(bonus) / 1105, -1105, 1105);
    }
    w_sync<N>();
}
template <int N> struct WEntry { u64 key[N >= 8 ? 1 : 8 / N], data[N >= 8 ? 1 : 8 / N]; };
template <class G>
__device__ inline Slot* w_set(const G& g, Slot* tt, u64 key) { return tt + (g.tt8 ? (size_t)e8_set(key, g.tt8) * 4 : (size_t)(key & ((1ull << g.tt_bits) - 1)) << 2); }
// What the tables know of a position, all loaded at once: the hash entry (0: none), an evaluation from the cache (NO_EVAL: none), and the
// sum of its corrections (if c is given).
template <int N, class G>
__device__ inline u64 w_probe(const G& g, const Slot* tt, const short* w, u64 key, int stm, const CorrAt* c, int& eval, int& corr, const int* se2_at, int& se2, u32 lane) {
    // Words 0-7 of the hash table, 8-9 of the evaluation cache, five corrections, and the evaluation two plies before: dealt to the threads in turn.
    constexpr int OF_SET = 8 > N ? 8 / N : 1, OTHERS = N >= 16 ? 1 : 8 / N;
    const u64* const set = (const u64*)w_set(g, (Slot*)tt, key);
    const u64* const cache = (const u64*)((const EvalPair*)(w + g.o_eval) + ((u32)key & g.eval_mask));
    u64 x[OF_SET], y[OTHERS];
    int part[OTHERS], weight[OTHERS];
#ifndef GPU_EMU
#pragma unroll
#endif
    for (int r = 0; r < OF_SET; r++) { const int k = lane + r * N; x[r] = k < 8 ? *(const Word64*)(set + k) : 0; }
#ifndef GPU_EMU
#pragma unroll
#endif
    for (int r = 0; r < OTHERS; r++) {
        const int m = (N >= 16 ? (int)lane - 8 : (int)lane + r * N);
        const void* at = nullptr;
        part[r] = weight[r] = 0;
        if (m >= 0 && m < 2) at = cache + m;
        else if (m == 7) { if (se2_at) { at = (const void*)((size_t)se2_at & ~(size_t)7); part[r] = (size_t)se2_at & 4 ? 1 : 0; } }
        else if (c && g.corr_bits && m >= 2 && m < 7 && (m < 6 || c->cont >= 0)) {
            const int k = m - 2;
            const u32 i = w_corr_place(g, *c, stm, k);
            at = (const u64*)w + (i >> 2);
            part[r] = i & 3;
            weight[r] = k == 0 ? 59 : k == 3 ? 47 : k == 4 ? 42 : 50;
        }
        y[r] = at ? *(const Word64*)at : 0;
    }
    int sum = 0, best = 0, cached = 0;  // best: 9 - the place of the first entry that is this position's, 0 none; the same for the cache
    u64 mine = 0;
    u32 value = 0, before = 0;
    for (int r = OF_SET - 1; r >= 0; r--) {
        const int k = lane + r * N;
        bool hit;
        if (g.tt8) hit = k < 8 && x[r] >> 43 == (key & E8_KEY) && e8_depth(x[r]) >= 0;
        else {  // odd words are the data, even ones the key
            const u32 lo = __shfl_xor_sync(w_mask<N>(), (u32)x[r], 1), hi = __shfl_xor_sync(w_mask<N>(), (u32)(x[r] >> 32), 1);
            hit = k < 8 && (k & 1) && (x[r] ^ ((u64)hi << 32 | lo)) == key && e_depth(x[r]) >= 0;
        }
        if (hit) { best = 9 - k; mine = x[r]; }
    }
    for (int r = OTHERS - 1; r >= 0; r--) {
        const int m = (N >= 16 ? (int)lane - 8 : (int)lane + r * N);
        sum += weight[r] * (int)(short)(y[r] >> (16 * part[r]));
        if (m >= 0 && m < 2 && (u32)(y[r] >> 32) == (u32)(key >> 32) && !(((u32)y[r] ^ (u32)key) >> 16)) { cached = 2 - m; value = (u32)y[r]; }
        if (m == 7) before = (u32)(y[r] >> (32 * part[r]));
    }
    corr = c ? w_sum<N>(sum) >> 10 : 0;
    se2 = se2_at ? (int)w_from<N>(before, N >= 16 ? 15 : 7 % N) : NO_EVAL;
    best = w_max<N>(best);
    u64 e = 0;
    if (best) { e = w_from64<N>(mine, (9 - best) % N); if (g.tt8) e = e8_wide(e); }
    cached = w_max<N>(cached);
    eval = cached ? (int)(short)w_from<N>(value, N >= 16 ? 10 - cached : (2 - cached) % N) : NO_EVAL;
    return e;
}
// Into the hash table as tt_store does it: a thread an entry, and the one whose entry gives way writes. `x`: this thread's entry (w_entry), loaded before.
template <int N, class G>
__device__ inline void w_entry(const G& g, const Slot* set, WEntry<N>& x, bool on, u32 lane) {
#ifndef GPU_EMU
#pragma unroll
#endif
    for (int r = 0; r < (N >= 8 ? 1 : 8 / N); r++) {
        const u32 k = lane + r * N;
        x.key[r] = x.data[r] = 0;
        if (!on) continue;
        if (g.tt8) { if (k < 8) x.data[r] = ((const Word64*)set)[k]; }
        else if (k < 4) { x.key[r] = set[k].key; x.data[r] = set[k].data; }
    }
}
template <int N, class G>
__device__ inline void w_store(const G& g, Slot* set, const WEntry<N>& x, int age, u64 key, int depth, int score, bool has_eval, int raw, int bound, u32 best, bool pv, u32 lane) {
    int rank = 1 << 20, place = 0, d = 0;
    u64 old = 0;
    bool same = false;
    for (int r = 0; r < (N >= 8 ? 1 : 8 / N); r++) {
        const u32 k = lane + r * N;
        if (k >= (g.tt8 ? 8u : 4u)) break;
        const u64 o = x.data[r];
        const int depth_ = g.tt8 ? e8_depth(o) : e_depth(o);
        const bool same_ = depth_ >= 0 && (g.tt8 ? o >> 43 == (key & E8_KEY) : (x.key[r] ^ o) == key);
        const int v = g.tt8 ? depth_ - 10 * ((age - (int)((o >> 39) & 7)) & 7) : depth_ - 10 * ((age - (int)((o >> 59) & 15)) & 15);
        const int rank_ = (same_ ? 0 : depth_ < 0 ? 1 << 4 : (v + 1000) << 4) | (int)k;  // the same position, else the first empty one, else the least worth
        if (rank_ < rank) { rank = rank_; place = k; d = depth_; old = o; same = same_; }
    }
    if (-w_max<N>(-rank) != rank || rank == 1 << 20) return;
    if (g.tt8) {
        const int cd = iclamp(depth, 0, 61);
        if (same && bound != EXACT && (int)((old >> 39) & 7) == (age & 7) && cd + 4 <= d) return;
        u64 mv = best & 0x7fff;
        if (same && !mv) mv = old & 0x7fff;
        pv = pv || (same && ((old >> 42) & 1));
        ((Word64*)set)[place] = mv | (u64)(u16)iclamp(score, -32767, 32767) << 15 | (u64)(cd + 1) << 31 | (u64)bound << 37 | (u64)(age & 7) << 39 | (u64)pv << 42 | (key & E8_KEY) << 43;
    } else {
        const int cd = iclamp(depth, 0, 254);
        if (same && bound != EXACT && (int)((old >> 59) & 15) == age && cd + 4 <= d) return;
        if (same && !best) best = (u32)(old & 0xffff);
        pv = pv || (same && (old >> 63));
        const int sc = iclamp(score, -32767, 32767), se = has_eval ? iclamp(raw, -32768, 32767) : -32768;
        const u64 data = (u64)best | (u64)(u16)sc << 17 | (u64)(u16)se << 33 | (u64)(cd + 1) << 49 | (u64)bound << 57 | (u64)age << 59 | (u64)pv << 63;
        Slot n;
        n.key = key ^ data; n.data = data;
        set[place] = n;
    }
}

// 1 if the position is repeated, 2 if it can be by the side to move (asked with `may`): past_scan, a thread an earlier position.
template <int N, class G>
__device__ inline int w_past(const G& g, const Lane* L, int ngame, int null_idx, const BPos& p, int ply, u32 except, bool may, u32 lane) {
    const int last = ngame + ply, clock = p.hm;
    const int far_even = clock < 4 ? 0 : imin((clock & ~1) + 2, last & ~1), far_odd = may ? imin(imin(clock, last - null_idx), last) : 0;
    const int far = imax(far_even, far_odd);
    bool up = false;
    for (int i = 2; i <= far; i += N) {
        const int d = i + lane;
        W_AT_WORK(7, d <= far)
        bool same = false;
        if (d <= far) {
            const u64 x = p.key ^ L->K[last - d];
            if (!(d & 1)) same = d <= far_even && !x;
            else if (d <= far_odd && cycle_filtered(g.cycles, x)) {
                const u32 m = cycle_lookup(g.cycles, x);
                if (m && cycle_playable(p, m, except)) up = true;
            }
        }
        if (w_ballot<N>(same)) return 1;
    }
    return far_odd >= 3 && w_ballot<N>(up) ? 2 : 0;
}

// ---- histories: many entries changed, in the order of the threads where two are the same ----
template <int N>
__device__ inline void w_gravity(short* w, u32 at, bool on, int delta, int n, u32 lane) {  // n: threads that may be on, the first ones
    W_AT_WORK(8, on)
    int turn = 0;
    const u32 id = on ? at : 0x80000000u | lane;
    for (int o = 1; o < n; o++) { const u32 y = __shfl_up_sync(w_mask<N>(), id, o); if (lane >= (u32)o && y == id) turn++; }
    for (int t = 0;; t++) {
        w_sync<N>();
        if (on && turn == t) gravity(w[at], delta);
        w_sync<N>();
        if (!w_ballot<N>(on && turn > t)) break;
    }
}

// ---- legal moves in Rustduck's order ----
struct WMoves { int nt, nu; bool found; };  // tactical moves (in Desk::mv) and quiet ones (at q), both without the table's move; was that there?
// Each thread adds the moves code + to * mul, for every square `to` of its set, behind those of the threads before it.
template <int N>
__device__ inline void w_emit(WMoves& o, u16* list, u32* q, int room, u64 them, u32 ttm, u64 set, u32 code, u32 mul, bool force, u32 lane) {
    bool hit = false;
    if (ttm && ((set >> mto(ttm)) & 1) && code + mto(ttm) * mul == ttm) { hit = true; set ^= BIT(mto(ttm)); }
    if (w_ballot<N>(hit)) o.found = true;
    W_AT_WORK(10, set)
    u64 c = force ? set : set & them, u = set ^ c;
    u32 total;
    const u32 at = w_before<N>((u32)POPC(c) | (u32)POPC(u) << 16, lane, total);
    int i = o.nt + (int)(at & 0xffff), j = o.nu + (int)(at >> 16);
    for (; c; c &= c - 1, i++) if (i < W_LIST) list[i] = (u16)(code + (u32)CTZ(c) * mul);
    for (; u; u &= u - 1, j++) if (j < room) q[j] = code + (u32)CTZ(u) * mul;
    o.nt += total & 0xffff; o.nu += total >> 16;
}
#ifdef GPU_EMU
#define W_RARE __device__ inline
#else
#define W_RARE __device__ __noinline__
#endif
struct WGen { u64 occ, them, evasion, pinned; int k, checks; };
// Promotions, pawns that are pinned, and en passant: seldom there, so in plain order.
template <int N>
W_RARE void w_pawns_rare(WMoves& o, const BPos& p, const WGen& a, bool caps, u32 ttm, u16* list, u32* q, int room, u32 lane) {
    const int us = p.stm, e = us ^ 1, fwd = us == 0 ? 8 : -8;
    const u64 empty = ~a.occ, pw = pawns(p) & a.occ & ~a.them, promo_rank = us == 0 ? 0xFFull << 48 : 0xFFull << 8, third = us == 0 ? 0xFFull << 16 : 0xFFull << 40;
    if (a.checks < 2) {
        u64 pp = pw & a.pinned, one = pw & ~a.pinned & promo_rank;  // first the free pawns' promotions, then pinned pawn after pinned pawn
        for (bool first = true; first || pp; first = false) {
            u64 allowed = a.evasion;
            if (!first) { const int sq = CTZ(pp); pp &= pp - 1; one = BIT(sq); allowed &= w_whole_line(a.k, sq); }
            if (!one) continue;
            const u64 push = up(one, us, 8, 8) & empty;
            const u64 west = up(one & ~FILE_A, us, 7, 9) & a.them & allowed, east = up(one & ~FILE_H, us, 9, 7) & a.them & allowed;
            if (one & promo_rank) {
                for (int d = 0; d < 3; d++) {  // a thread a move: squares in order, queen first
                    const u64 t = d == 0 ? push & allowed : d == 1 ? west : east;
                    const int delta = d == 0 ? fwd : d == 1 ? (us == 0 ? 7 : -9) : us == 0 ? 9 : -7, n = POPC(t);
                    for (int r = 0; r < 4 * n; r += N) {
                        const int i = (r + (int)lane) >> 2, piece = 4 - (lane & 3);
                        u64 set = 0;
                        u32 code = 0;
                        if (i < n && (piece == 4 || d || !caps)) { const int to = w_nth(t, i); set = BIT(to); code = mv_make(to - delta, 0, piece); }
                        w_emit<N>(o, list, q, room, a.them, ttm, set, code, 64, piece == 4, lane);
                    }
                }
            } else {
                u64 set = 0;
                if (!caps && lane == 0) set = push & allowed;
                if (!caps && lane == 1) set = up(push & third, us, 8, 8) & empty & allowed;
                if (lane == 2) set = west;
                if (lane == 3) set = east;
                const int delta = lane == 0 ? fwd : lane == 1 ? 2 * fwd : lane == 2 ? (us == 0 ? 7 : -9) : us == 0 ? 9 : -7;
                w_emit<N>(o, list, q, room, a.them, ttm, set, 0x8000u - delta, 65, false, lane);
            }
        }
    }
    if (p.ep < 64)
        for (u64 from = pawn_att(BIT(p.ep), e) & pw; from; from &= from - 1) {
            const int sq = CTZ(from), cap = us == 0 ? p.ep - 8 : p.ep + 8;
            const u64 occ2 = (a.occ & ~BIT(sq) & ~BIT(cap)) | BIT(p.ep);
            if (!attacked_by(p, a.k, e, a.them & ~BIT(cap), occ2)) w_emit<N>(o, list, q, room, a.them, ttm, lane ? 0 : BIT(p.ep), mv_make(sq, 0, 5), 64, true, lane);
        }
}
// The moves of gen_to(p, caps), split into tactical and quiet; `threats` (if wanted) as threat_maps of the opponent. A thread a piece, in turns if
// there are more pieces than threads: first the opponent's, then ours.
template <int N>
__device__ inline WMoves w_gen(const BPos& p, bool caps, u32 ttm, Desk* D, u16* list, u32* q, int room, WMaps* threats, u32 lane) {
    const int us = p.stm, e = us ^ 1;
    WGen a;
    a.occ = occ_of(p); a.them = side_of(p, e);
    const u64 own = a.occ & ~a.them, empty = ~a.occ, pw = pawns(p) & own;
    const int k = a.k = CTZ(kings(p) & own);
    const u64 kb = BIT(k), foes = a.them & ~pawns(p);
    const int ne = POPC(foes);
    // what the opponent attacks, by the least of its pieces; checks and pins
    u64 minor = 0, rook = 0, more = 0, way = 0, pin = 0;
    int checks = 0;
    for (int t = lane; t < ne; t += N) {
        const int f = w_nth(foes, t), fk = kind_at(p, f);
        const u64 r = w_reach(fk, f, a.occ);
        W_AT_WORK(0, true)
        if (fk <= BISHOP) minor |= r; else if (fk == ROOK) rook |= r; else more |= r;
        const u64 to_king = fk >= BISHOP && fk <= QUEEN ? ((fk != ROOK ? empty_bishop(f) : 0) | (fk != BISHOP ? empty_rook(f) : 0)) & kb : 0;
        u64 line = 0;
        if (to_king) {
            line = between(k, f);
            const u64 b = line & a.occ;
            if (b && !(b & (b - 1))) pin |= b & own;
            line |= kb;
        }
        if (r & kb) { checks++; way |= line | BIT(f); }
    }
    W_SUBD(12)
    const u64 pawn_checks = pawn_att(kb, us) & pawns(p) & a.them;
    const bool pieces_check = w_ballot<N>(checks != 0) != 0;
    a.checks = POPC(pawn_checks) + (pieces_check ? w_sum<N>(checks) : 0);
    a.pinned = w_ballot<N>(pin != 0) ? w_or64<N>(pin) : 0;
    a.evasion = a.checks == 0 ? ~0ull : a.checks > 1 ? 0 : pawn_checks ? pawn_checks : w_or64<N>(way);
    W_SUBD(13)
    const u64 pawn_map = pawn_att(pawns(p) & a.them, e);
    u64 all;
    if (threats) {
        threats->pawn = pawn_map;
        threats->minor = pawn_map | w_or64<N>(minor);
        threats->rook = threats->minor | w_or64<N>(rook);
        threats->all = all = threats->rook | w_or64<N>(more);
    } else all = pawn_map | w_or64<N>(minor | rook | more);
    u64 unsafe = all;
    if (a.checks) {  // through where the king stands
        u64 through = 0;
        for (int t = lane; t < ne; t += N) { const int f = w_nth(foes, t); through |= w_reach(kind_at(p, f), f, a.occ & ~kb); }
        unsafe = pawn_map | w_or64<N>(through);
    }
    W_SUBD(14)
    // Our side: 0-3 the free pawns' four sets, then knights, sliders and king, then castling, in the generator's order.
    const u64 kn = knights(p) & own, sl = (diag_sliders(p) | ortho_sliders(p)) & own;
    const int nk = POPC(kn), king_at = 4 + nk + POPC(sl), kr = us == 0 ? 1 : 4, base = us == 0 ? 0 : 56;
    const bool castles = !caps && !a.checks && (p.castle & (kr * 3)) && k == base + 4;
    const int items = king_at + (castles ? 3 : 1);
    const u64 target = caps ? a.them : ~own, promo_rank = us == 0 ? 0xFFull << 48 : 0xFFull << 8;
    WMoves o;
    o.nt = o.nu = 0; o.found = false;
    const bool rare = (pw & (promo_rank | a.pinned)) || p.ep < 64;
    for (int part = rare ? 0 : 1; part < 2; part++) {  // the pawns' sets, the seldom ones, the pieces; or all at once
        for (int r = 0; r < (part ? items : 4); r += N) {
            const int t = r + (int)lane;
            u64 set = 0;
            u32 code = 0, mul = 64;
            if (t < 4) {
                if (!rare || !part) {
                    const u64 normal = pw & ~a.pinned & ~promo_rank, third = us == 0 ? 0xFFull << 16 : 0xFFull << 40;
                    const u64 single = up(normal, us, 8, 8) & empty;
                    const int fwd = us == 0 ? 8 : -8;
                    int delta = fwd;
                    if (t == 0) set = caps ? 0 : single;
                    if (t == 1) { set = caps ? 0 : up(single & third, us, 8, 8) & empty; delta = 2 * fwd; }
                    if (t == 2) { set = up(normal & ~FILE_A, us, 7, 9) & a.them; delta = us == 0 ? 7 : -9; }
                    if (t == 3) { set = up(normal & ~FILE_H, us, 9, 7) & a.them; delta = us == 0 ? 9 : -7; }
                    set &= a.evasion;
                    code = 0x8000u - (u32)delta; mul = 65;
                }
            } else if (part && t <= king_at) {
                const int s = t == king_at ? k : t - 4 < nk ? w_nth(kn, t - 4) : w_nth(sl, t - 4 - nk);
                W_AT_WORK(0, true)
                set = w_reach(kind_at(p, s), s, a.occ) & target;
                if (t == king_at) set &= ~unsafe;
                else {
                    set &= a.evasion;
                    if (a.pinned & BIT(s)) set &= w_whole_line(k, s);
                }
                code = 0x8000u | (u32)s;
            } else if (part && t < items) {
                const int side = t - king_at - 1, right = kr << side, corner = side ? base : base + 7;
                const int x = side ? base + 3 : base + 5, y = side ? base + 2 : base + 6;
                const u64 gap = (side ? 0x0Eull : 0x60ull) << base;
                if ((p.castle & right) && (rooks(p) & own & BIT(corner)) && !(a.occ & gap) && !((all >> x | all >> y) & 1)) set = BIT(y);
                code = 0x8000u | (u32)k | 6u << 12;
            }
            w_emit<N>(o, list, q, room, a.them, ttm, set, code, mul, false, lane);
        }
        W_SUBD(15)
        if (!part) w_pawns_rare<N>(o, p, a, caps, ttm, list, q, room, lane);
    }
    w_sync<N>();
    W_SUBD(16)
    return o;
}

// ---- move lists: a thread an entry ----
template <int N>
__device__ inline u32 w_take_quiet(u32* q, int n, u32 lane) {  // four entries a thread and load; what lies behind the list is not looked at
    int best = -1;
    u32 mv = 0, last = 0;
    bool has_last = false;
    w_sync<N>();
    for (int r = 0; r < n; r += 4 * N) {
        const int i = r + 4 * (int)lane;
        W_AT_WORK(3, i < n)
        if (i >= n) continue;
        const Quad e = *(const Quad*)(q + i);
        const u32 v[4] = {e.a, e.b, e.c, e.d};
        for (int k = 0; k < 4 && i + k < n; k++) {
            const int key = (int)((v[k] >> 15) << 8) | (255 - i - k);
            if (key > best) { best = key; mv = v[k]; }
            if (i + k == n - 1) { last = v[k]; has_last = true; }
        }
    }
    const int top = w_max<N>(best), at = 255 - (top & 255);
    mv = w_from<N>(mv, (at >> 2) % N);
    if (at != n - 1 && has_last) q[at] = last;  // the last entry fills the gap
    w_sync<N>();
    return quiet_move(mv);
}
template <int N>
__device__ inline u32 w_take_capture(Ent* a, int dir, int n, u32 lane) {
    int best = -2147483647 - 1;
    Ent v;
    v.sc = 0; v.mv = 0;
    u32 mv = 0;
    w_sync<N>();
    for (int r = 0; r < n; r += N) {
        const int i = r + lane;
        W_AT_WORK(3, i < n)
        if (i < n) { v = a[dir * i]; const int key = v.sc * 128 + (127 - i); if (key > best) { best = key; mv = v.mv; } }
    }
    const int top = w_max<N>(best), at = 127 - (top & 127);
    mv = w_from<N>(mv, at & (N - 1));
    if (at != n - 1 && lane == (u32)((n - 1) & (N - 1))) a[dir * at] = v;
    w_sync<N>();
    return mv;
}

// ---- calls ----
template <int N>
__device__ inline void w_open_lists(Frame& f) {  // open_lists; nothing of the frame that the caller still wants to read may be read after it
    const bool root = f.mode == M_ROOT;
    const int base = f.base + room4(imax(2 * room4(f.nu), f.n)), tbase = f.tbase + f.nt;
    w_apart<N>();
    if (!root) { f.base = (short)base; f.tbase = (short)tbase; }
}
template <int N>
__device__ inline void w_call_neg(Lane* L, int& fp, Frame& f, int resume, int depth, int alpha, int beta, int ply, u32 prev, bool allow, int known, bool cut, u32 lane) {
    f.resume = (u8)resume;
    w_push<N>(L, fp++, f, lane);
    w_sync<N>();
    const int xs = resume >= RR_FIRST ? 0 : resume >= R_FIRST && resume <= R_FULL && f.ext > 0 ? imin(255, f.xs + f.ext) : f.xs;
    const u32 ex = resume == R_SE ? f.cur : 0;
    w_open_lists<N>(f);
    f.xs = (u8)xs; f.ex = (u16)ex;
    f.mode = M_NEG; f.depth = (short)depth; f.alpha = alpha; f.beta = beta; f.ply = (u8)ply; f.prev = (u16)prev;
    f.allow_null = allow; f.known = (signed char)known; f.cut = cut;
}
template <int N>
__device__ inline void w_call_qs(Lane* L, int& fp, Frame& f, int resume, int alpha, int beta, int ply, u32 prev, bool known, u32 lane) {
    f.resume = (u8)resume;
    w_push<N>(L, fp++, f, lane);
    w_sync<N>();
    w_open_lists<N>(f);
    f.ex = 0;
    f.mode = M_QS; f.alpha = alpha; f.beta = beta; f.ply = (u8)ply; f.prev = (u16)prev; f.known = known;
}
W_RARE int w_see(const BPos& p, u32 m) { return see(p, m); }

#ifdef GPU_EMU
#define W_NOW() stand_in_clock()
#else
#define W_NOW() (u32)clock()
#endif
// Processors with a part each: the kernel's hot code is three times the instruction cache, so a processor whose warps only walk the tree, or only make
// moves, or only evaluate, need not fetch it again and again. A game whose next phase belongs to another part goes to that part's ring.
enum Part { W_WALK, W_NET, W_MOVES, W_PARTS };
#if defined(RG_WHERE) && !defined(GPU_EMU)
__constant__ u32* w_where;
#endif
#ifndef W_STEP_NAMES
#define W_STEP_NAMES {"enter", "body", "net", "evaled", "probcut", "next", "move", "reduce", "after", "return", "ret", "root", "rootnext", "rootafter", "rootend", "go", "gen", "score", "futile", "fifty", "knights", "stale", "rootorder", "store"}
#endif
#ifndef W_ROOTS
#define W_ROOTS W_WALK  // who takes the root's steps; W_MOVES cost 6% with searches of 5,000 nodes and gave nothing at 25,000
#endif
W_CONST u8 w_part[PH_COUNT] = {
    /* ENTER BODY EVALWAIT EVALED PROBCUT NEXT MOVE REDUCE AFTER RETURN */ W_WALK, W_WALK, W_NET, W_WALK, W_WALK, W_WALK, W_WALK, W_WALK, W_WALK, W_WALK,
    /* RET ROOT ROOTNEXT ROOTAFTER ROOTEND GO */ W_WALK, W_ROOTS, W_ROOTS, W_ROOTS, W_ROOTS, W_WALK,
    /* GEN SCORE FUTILE FIFTY KNIGHTS STALE ROOTORDER */ W_MOVES, W_MOVES, W_MOVES, W_MOVES, W_MOVES, W_MOVES, W_MOVES, /* STORE */ W_WALK};
// Games waiting for a part, by number + 1. Who gives and who takes each draw a number and meet at that place of the ring; a warp that finds its
// place still empty waits there. When a launch ends, ring_rest_k puts the games left into a row again, so numbers drawn in vain do no harm.
// The next number is drawn just before a game is written back, so that both waits are one.
struct Rings { struct alignas(16) Ends { u32 head, tail, pad[2]; } of[W_PARTS]; };
// Its length: more than the games that can wait and those given while others are already leaving, or one left behind would be written over.
// And more than the games that can wait plus the groups of threads that stand with a number drawn (W_PLACES): else two of them share a place and both take
// the same game. An RTX 5090 has 43,520 such groups with 16 games a warp; with 8,192 places it crashed there, while a GTX 1080 Ti never has more than 7,168.
#ifndef W_PLACES
#define W_PLACES 65536
#endif
__host__ __device__ inline u32 w_ring(u32 count) { return 2 * count + W_PLACES; }
template <int N>
__device__ inline void w_give(Rings* r, u32* ids, u32 count, int part, int id, u32 lane) {
    w_apart<N>();
    __threadfence();  // the game's state, which all threads wrote, before its number
    w_apart<N>();     // and thread 0 gives it away when all have come so far
    if (lane == 0) {
        *(volatile u32*)(ids + part * w_ring(count) + atomicAdd(&r->of[part].tail, 1u) % w_ring(count)) = (u32)id + 1;
    }
}
template <int N>
__device__ inline u32 w_draw(Rings* r, int part, u32 lane) { return lane == 0 ? atomicAdd(&r->of[part].head, 1u) : 0; }  // thread 0 has it
template <int N>
__device__ inline int w_take(u32* ids, u32 count, int part, u32 number, u32 lane) {  // -1: not there yet
    u32 got = 0;
    if (lane == 0) {
        volatile u32* at = ids + part * w_ring(count) + number % w_ring(count);
        got = *at;
        if (got) *at = 0;
    }
    got = w_from<N>(got, 0);
#if !defined(GPU_EMU) && __CUDA_ARCH__ >= 700
    // From Volta on a processor keeps what it loads in a cache of its own that does not hear of the others' stores: the fence makes it forget what it
    // knew of this game when it had it last. (Pascal does not keep such loads there.)
    if (got) { w_apart<N>(); __threadfence(); w_apart<N>(); }
#endif
    return (int)got - 1;
}

#define W_EVALUATE_SHIPPED(ply_) nf::evaluate_warp(net, now, p.stm, ply_, accs + (size_t)id * NW_STRIDE, &D->kept, D->net.share, lane W_SUB_PASS)
#if NW_ANY
#define W_EVALUATE(ply_) (net.any ? nf::evaluate_any(net, now, p.stm, ply_, accs + (size_t)id * NW_STRIDE, &D->kept, D->net.share, lane) : W_EVALUATE_SHIPPED(ply_))
#else
#define W_EVALUATE(ply_) W_EVALUATE_SHIPPED(ply_)
#endif

// Games of one part's ring, played by N threads until `budget` clock cycles have passed: a game is taken, goes on until its next phase is another part's
// or its search has ended, and is given away. PART: W_WALK or W_MOVES, or -1 for all of it (then N is 32 and no processor has a part).
__host__ __device__ constexpr int w_part_of(int phase) {  // w_part for the compiler
    return phase == PH_EVALWAIT ? W_NET : phase == PH_GEN || phase == PH_SCORE || phase == PH_FUTILE || phase == PH_FIFTY || phase == PH_KNIGHTS || phase == PH_STALE || phase == PH_ROOTORDER ||
           (W_ROOTS == W_MOVES && (phase == PH_ROOT || phase == PH_ROOTNEXT || phase == PH_ROOTAFTER || phase == PH_ROOTEND)) ? W_MOVES : W_WALK;
}
#ifdef RG_MATCH
__device__ inline size_t w_cache_of(int id, const u32* who) {
#ifdef RG_SHARE
    return (size_t)id;
#else
    return (size_t)id * 2 + (who[id] & 1);
#endif
}
#else
__device__ inline size_t w_cache_of(int id) { return (size_t)id; }
#endif
__device__ inline int w_part_of_now(int phase) { return w_part[phase]; }
template <int PART, int N>
__device__ inline void warp_play(Lane* lanes, u32 count, short* tables, const StepCfg& STEP_CFG, u32* ctr, Done* done, u32 budget, u32 begun, Rings* rings, u32* ids, Room* rooms WHO_PARAM,
                                 NETS_PARAM, int4* accs, nf::Kept* heads, EvalPair* cache, u32 stride, u32 eval_mask, Desk* D, u32 group, u32 lane W_PROF_PARAM) {
    constexpr int HOME = PART < 0 ? (int)W_WALK : PART, W_ROLE = HOME;
    (void)W_ROLE;
#ifdef W_OWN
    Room room = {};
#else
    Room& room = PART == W_WALK ? D->walkers[group] : PART == W_MOVES ? D->movers.room[group] : D->room;
#endif
    u16* const moves = PART == W_MOVES ? D->movers.moves[group].mv : D->moves[0].mv;
    static_assert(sizeof(Room) % 16 == 0 && sizeof(Frame) % 16 == 0 && sizeof(BPos) == 48 && sizeof(nf::Kept) % 16 == 0, "copied 16 bytes at a time");
    Frame& f = room.f;
    BPos& cur = room.cur;
    int id = -1, fp = 0, phase = PH_COUNT, ret = 0;
    u32 nodes = 0, number = w_draw<N>(rings, HOME, lane), idle = 0;  // idle: cycles without a game
    bool holds = false;  // the accumulators' list is in shared memory
    Lane* L = lanes;
    short* w = tables;
    const Params* par = nullptr;
#ifdef RG_SHARE
    StepCfg g = g_all;
#endif
#ifdef W_CHECK  // on the card: do the threads of a game agree, and is what they hold possible? Tells and stops
#define W_AGREE(where)                                                                                                                          \
    {                                                                                                                                           \
        const bool odd_ = w_from<N>((u32)id, 0) != (u32)id || w_from<N>((u32)fp, 0) != (u32)fp || w_from<N>((u32)phase, 0) != (u32)phase ||      \
                          w_from<N>((u32)ret, 0) != (u32)ret || w_from<N>(nodes, 0) != nodes;                                                  \
        const bool out_ = id < 0 || id >= (int)count || fp < 0 || fp >= RG_FRAMES || phase < 0 || phase >= PH_COUNT || f.ply > RG_PLY + 1 || f.base < 0 || f.base > RG_ARENA || f.tbase < 0 || f.tbase > RG_TACTICS; \
        const u32 o_ = w_ballot<N>(odd_), u_ = w_ballot<N>(out_);                                                                               \
        if (o_ | u_) {                                                                                                                          \
            if (threadIdx.x % N < 2) printf("%s: slot %u group %u lane %u odd %x out %x id %d fp %d phase %d ret %d nodes %u ply %d base %d tbase %d number %u\n", where, blockIdx.x, group, lane, o_, u_, id, fp, phase, ret, nodes, f.ply, f.base, f.tbase, number); \
            return;                                                                                                                             \
        }                                                                                                                                       \
    }
#else
#define W_AGREE(where)
#endif
#define W_PUT(x, v) { const auto v_ = (v); w_sync<N>(); if (lane == 0) x = v_; w_sync<N>(); }
#define W_KEEP(depth_, score_, bound_, move_, pv_) { room.put_depth = (depth_); room.put_score = (score_); room.put_bound = (bound_); room.put_move = (move_); room.put_pv = (pv_); phase = PH_STORE; }
#define W_WANT(ply_, key_, then_) { room.at = (ply_); room.after = (then_); phase = PH_EVALWAIT; }
#ifdef RG_WPROF
#ifdef RG_WSUB
#define W_VISIT_SUB(t) D->sub[31] = t;
#else
#define W_VISIT_SUB(t)
#endif
#define W_VISIT(p) if (lane == 0) { const u32 now = (u32)clock(); atomicAdd(prof + (was == PH_COUNT ? 4 * PH_COUNT + 42 + W_ROLE : 2 * was), (unsigned long long)(now - since)); if (was != PH_COUNT) atomicAdd(prof + 2 * was + 1, 1ull); since = now; was = (p); W_VISIT_SUB(now) }
#define W_PASS(p) w_apart<N>(); if (was != (int)(p)) W_VISIT(p) W_TOGETHER(p)
#ifdef GPU_EMU
#define W_TOGETHER(p)
#else  // how many games of the warp take the step at once: the first of them adds it up
#define W_TOGETHER(p) { u32 here_; asm volatile("vote.ballot.b32 %0, 1;" : "=r"(here_)); if ((threadIdx.x & 31) == (u32)__ffs((int)here_) - 1) { atomicAdd(prof + 2 * PH_COUNT + 40 + 2 * (p), (unsigned long long)__popc(here_)); atomicAdd(prof + 2 * PH_COUNT + 41 + 2 * (p), 32ull); } }
#endif
#elif defined(RG_WHERE) && !defined(GPU_EMU)
// For a program that hangs: every group of threads writes into the host's memory which step it is in and with which game, so that it can be read while the card is still busy.
#define W_HERE(p, game, group_) if (lane == 0) { ((volatile u32*)w_where)[blockIdx.x * 16 + (group_)] = ((u32)(game) + 1) << 8 | (u32)(p); __threadfence_system(); }
#define W_VISIT(p) W_HERE(p, id, W_AT_GROUP)
#define W_PASS(p) w_apart<N>(); W_HERE(p, id, W_AT_GROUP)
#else
#define W_VISIT(p)
#define W_PASS(p) w_apart<N>();
#endif
#ifndef W_HERE
#define W_HERE(p, game, group_)
#endif
#define W_AT_GROUP group
#ifdef RG_WPROF
    u32 since = begun;
    int was = PH_COUNT;
#endif
#ifdef RG_WSUB
    for (int i = lane; i < 32; i += N) D->sub[i] = 0;
    w_sync<N>();
#endif
    // One round for all games of the warp, in which each takes the steps it needs. No game has a way of its own through this loop: if one that waits for
    // work could go round by itself, the compiler might let it, and the others of the warp would stand still meanwhile.
    bool done_here = false, none = false;  // the time is over and this place empty; no game was there last time
    u32 looked = begun;
    for (;;) {
        bool fresh = false;
        const u32 at_ = W_NOW();
        if (id < 0 && !done_here) {
            if (none) idle += at_ - looked;
            if (w_from<N>(at_ - begun, 0) >= budget) done_here = true;
            else {
                id = w_take<N>(ids, count, HOME, number, lane);
                fresh = id >= 0; none = !fresh;
#ifdef GPU_EMU
                done_here = !fresh;  // blocks run one after another: nobody will bring any
#endif
            }
        }
        looked = at_;
#ifdef GPU_EMU  // (the stand-in's games of a warp cannot vote together)
        if (done_here) break;
#else
        if (!__ballot_sync(W_ALL, !done_here)) break;
        if (!__ballot_sync(W_ALL, id >= 0)) while ((u32)clock() - at_ < 200u) {}
#endif
        if (fresh) {
            L = lanes + id;
#ifdef RG_MATCH
            const u32 mine = who[id], side = mine & 1;
#endif
#ifdef RG_SHARE
            g.o_eval = g_all.o_eval + (1 - side) * g_all.o_eval;
            w = tables + (size_t)id * words_of_lane(g_all) + side * g_all.o_eval;
#elif defined(RG_MATCH)
            w = tables + ((size_t)id * 2 + side) * g.words;
#else
            w = tables + (size_t)id * g.words;
#endif
#if defined(RG_TUNE) && defined(RG_MATCH)
            par = STEP_CFG.par + (mine >> 16);
#else
            par = STEP_CFG.par;
#endif
#ifdef W_OWN
            w_sync<N>();
            room = rooms[id];
            w_sync<N>();
            if (!room.live) room = {};
#else
            w_copy<N>(&room, rooms + id, sizeof(Room), lane);
            w_sync<N>();
#endif
            const bool unborn = !room.live;
            w_apart<N>();
            if ((PART != W_WALK || W_ROOTS == W_WALK) && unborn) {  // a new search, which begins among the makers of moves: from what lane_start has written
                room.live = 1;
                room.fp = L->fp; room.phase = L->phase; room.ret = L->ret; room.nodes = L->nodes;
                room.ngame = L->ngame; room.null_idx = L->null_idx; room.age = L->age; room.max_fp = L->max_fp; room.max_arena = L->max_arena;
                w_pop<N>(L, room.fp, L->F[room.fp].ply, f, cur, lane);
            }
            w_apart<N>();
            fp = room.fp; phase = room.phase; ret = room.ret; nodes = room.nodes;
            w_apart<N>();
            room.evals = 0;
            holds = false;
            W_AGREE("taken")
        }
        if (id >= 0) do {
        bool finished = false, stop = false;
        W_VISIT(phase)
        // The steps stand in the order a search usually takes them, so that games of a warp that are in different ones meet again.
#define W_ON(p) ((PART < 0 || PART == w_part_of(p)) && phase == (p))
        // first what a game comes back to from the net
        W_AGREE("before PH_EVALED")
        if (W_ON(PH_EVALED)) do {
            W_PASS(phase)
            const int ply = f.ply, alpha = f.alpha, beta = f.beta;
            int depth = f.depth;
            f.raw = (short)room.value;
            const int corrected = iclamp(scale_eval(f.raw, cur.hm) + room.c.eval, -CORR_BOUND, CORR_BOUND);
            CorrAt c = room.c;
            c.eval = corrected;
            w_sync<N>();
            if (lane == 0) L->C[fp] = c;
            const int se = refine(f.tt, corrected, ply);
            f.se = (short)se;
            if (f.mode == M_QS) {
                if (se >= beta) {
                    ret = se;
                    phase = side_of(cur, cur.stm) & ~(pawns(cur) | kings(cur)) ? PH_RETURN : PH_STALE;
                    break;
                }
                f.best = imax(f.best, se);
                if (se > alpha) f.alpha = se;
                f.pick = PK_QCAPS;
                phase = PH_GEN;
                break;
            }
            const bool zw = beta - alpha <= 1, ex = f.ex != 0;
            W_PUT(L->se[ply], se)
            f.improving = ply >= 2 && room.se2 != NO_EVAL && se > room.se2;
            if (!ex && zw && depth <= 2 && se + (depth == 1 ? 117 : 226) <= alpha) {
                f.mode = M_QS;  // the net's value is in the cache or in the table
                phase = PH_BODY;
                break;
            }
            if (!ex && zw && depth <= 7 && iabs(beta) < MATE - 1000) {
                int margin = depth == 1 ? 43 : depth == 2 ? PAR(TP_RFP2) : PAR(TP_RFP3) + (depth - 3) * PAR(TP_RFPD);
                if (f.improving) margin -= margin / 4;
                margin = by_fullness(margin, PAR(TP_FULLPCT), cur);
                if (se - margin >= beta) { ret = se; phase = PH_RETURN; break; }
            }
            if (!f.tt_move && depth >= 4) f.depth = (short)--depth;
            if (f.allow_null && !ex && depth >= 3 && zw && se >= beta + 7 && (side_of(cur, cur.stm) & ~(pawns(cur) | kings(cur)))) {
                BPos d;
                make_null(cur, d);
                w_put_pos<N>(L, room.ngame, ply + 1, d, lane);
                f.null_save = (short)room.null_idx;
                w_apart<N>();
                room.null_idx = room.ngame + ply + 1;
                w_call_neg<N>(L, fp, f, R_NULL, depth - 1 - (PAR(TP_NMP) + depth * 259) / 1024, -beta, -beta + 1, ply + 1, 0, false, 0, !f.cut, lane);
                cur = d;
                phase = PH_ENTER;
                break;
            }
            phase = PH_PROBCUT;
        } while (0);
        W_AGREE("before PH_PROBCUT")
        if (W_ON(PH_PROBCUT)) do {
            W_PASS(phase)
            const int beta = f.beta, depth = f.depth;
            f.pick = PK_MAIN;
            if (g.probcut && !f.ex && beta - f.alpha <= 1 && depth >= 5 && iabs(beta) < MATE - MAXP * 2 &&
                !(f.tt && e_depth(f.tt) >= depth - 3 && from_tt(e_score(f.tt), f.ply) < beta + PAR(TP_PCM)))
                f.pick = PK_PROBCUT;
            phase = PH_GEN;
        } while (0);
        if (W_ON(PH_STORE) || W_ON(PH_RETURN)) do {
            W_PASS(phase)
            const int back = f.ply - (f.ex == 0);  // the parent's ply: a singular verification stays at its own
            Slot* const set = w_set(g, (Slot*)w, cur.key);
            const bool put = phase == PH_STORE;
            w_sync<N>();
            WEntry<N> x;  // the entries and the parent are on their way together
            w_entry<N>(g, set, x, put, lane);
            fp--;
#ifdef W_OWN
            const Frame up = L->F[fp];
            const BPos before = L->P[back];
            w_sync<N>();
#else
            constexpr u32 OF_FRAME = sizeof(Frame) / sizeof(Piece), ROUNDS = (OF_FRAME + N - 1) / N, IN_POS = sizeof(BPos) / sizeof(Piece), OF_POS = (IN_POS + N - 1) / N;
            Piece up[ROUNDS], before[OF_POS];
#pragma unroll
            for (u32 k = 0; k < ROUNDS; k++) if (lane + k * N < OF_FRAME) up[k] = ((const Piece*)(L->F + fp))[lane + k * N];
#pragma unroll
            for (u32 k = 0; k < OF_POS; k++) if (lane + k * N < IN_POS) before[k] = ((const Piece*)(L->P + back))[lane + k * N];
#endif
            if (put) w_store<N>(g, set, x, room.age, cur.key, room.put_depth, room.put_score, !f.check, f.raw, room.put_bound, room.put_move, room.put_pv, lane);
            if (f.floor0) ret = imax(ret, 0);
            w_sync<N>();
#ifdef W_OWN
            f = up; cur = before;
#else
#pragma unroll
            for (u32 k = 0; k < ROUNDS; k++) if (lane + k * N < OF_FRAME) ((Piece*)&f)[lane + k * N] = up[k];
#pragma unroll
            for (u32 k = 0; k < OF_POS; k++) if (lane + k * N < IN_POS) ((Piece*)&cur)[lane + k * N] = before[k];
            w_sync<N>();
#endif
            phase = PH_RET;
        } while (0);
        W_AGREE("before PH_RET")
        if (W_ON(PH_RET)) do {
            W_PASS(phase)
            const int ply = f.ply, score = -ret, alpha = f.alpha, beta = f.beta, depth = f.depth, resume = f.resume;
            const u32 mv = f.cur;
            w_apart<N>();
            int again = -1, d = 0, a = 0, b = 0;  // the same move once more: resume, depth, window
            bool cut = false;
            switch (resume) {
            case R_NULL:
                room.null_idx = f.null_save;
                if (score >= beta) { ret = score >= MATE - MAXP ? beta : score; phase = PH_RETURN; }
                else phase = PH_PROBCUT;
                break;
            case R_PCQ:
                phase = PH_NEXT;
                if (score >= beta + PAR(TP_PCM)) { again = R_PCN; d = depth - 4; a = -(beta + PAR(TP_PCM)); b = a + 1; cut = !f.cut; }
                break;
            case R_PCN:
                phase = PH_NEXT;
                if (score >= beta + PAR(TP_PCM)) {
                    W_KEEP(depth - 3, to_tt(score, ply), LOWER, mv, f.tt_pv)
                    ret = score;
                }
                break;
            case R_SE: {
                const int s_tt = from_tt(e_score(f.tt), ply), sb = s_tt - PAR(TP_SEM) * depth / 16;
                phase = PH_MOVE;
                if (ret < sb) f.ext = beta - f.alpha0 <= 1 && sb - ret > PAR(TP_SEDBL) ? 2 : 1;
                else if (sb >= beta && beta - alpha <= 1) { ret = sb; phase = PH_RETURN; }
                else if (s_tt >= beta) f.ext = -1;
                break;
            }
            case R_RED:
            case RR_RED:
                if (score > alpha) { again = resume + 1; d = depth - 1; a = -alpha - 1; b = -alpha; cut = resume == RR_RED || !f.cut; break; }
                ret = score;
                phase = resume == R_RED ? PH_AFTER : PH_ROOTAFTER;
                break;
            case R_QS:
                phase = PH_NEXT;
                if (score >= beta) {
                    W_KEEP(0, to_tt(score, ply), LOWER, mv, false)
                    ret = score;
                    break;
                }
                f.best = imax(f.best, score);  // (the same whoever comes first)
                if (score > alpha) { f.alpha = score; f.best_move = (u16)mv; }
                break;
            case R_ZW:
            case RR_ZW:
                if (score > alpha && score < beta) { again = resume + 1; d = depth - 1; a = -beta; b = -alpha; break; }
                // fall through
            default:
                ret = score;
                phase = resume >= RR_FIRST ? PH_ROOTAFTER : PH_AFTER;
            }
            if (again >= 0) {
                w_call_neg<N>(L, fp, f, again, d, a, b, ply + 1, mv, true, f.gives, cut, lane);
                cur = L->P[ply + 1];
                phase = PH_ENTER;
            }
        } while (0);
        W_AGREE("before PH_AFTER")
        if (W_ON(PH_AFTER)) do {  // a move of the main list has its score
            W_PASS(phase)
            const int ply = f.ply, score = ret, us = cur.stm, depth = f.depth;
            const u32 mv = f.cur;
            const bool quiet = f.quiet;
            u16* tried = L->tried + f.base;
            const int best_ = f.best, alpha_ = f.alpha, idx_ = f.idx, ntq_ = f.ntq, ntc_ = f.ntc;
            const BPos p = cur;
            w_apart<N>();
            if (score > best_) { f.best = score; f.best_move = (u16)mv; }
            if (score > alpha_) f.alpha = score;
            if (f.alpha < f.beta) {
                const bool capture = !quiet && is_capture(p, mv);
                if (quiet || capture) {
                    const int at = quiet ? ntq_ : f.n - 1 - ntc_;
                    w_sync<N>();
                    if (lane == 0) tried[at] = (u16)mv;
                    if (quiet) f.ntq = (u8)(ntq_ + 1); else f.ntc = (u8)(ntc_ + 1);
                }
                f.idx = (u8)(idx_ + 1);
                phase = PH_NEXT;
                break;
            }
            const int bonus = imin(154 * depth, 1132);
            w_sync<N>();
            if (g.capture) {
                const int lead = !quiet && is_capture(p, mv), n = f.ntc + lead;  // this move first, then the captures tried before
                for (int r = 0; r < n; r += N) {
                    const int i = r + lane;
                    u32 at = 0;
                    if (i < n) at = cap_at(g, p, i < lead ? mv : tried[f.n - 1 - (i - lead)]);
                    w_gravity<N>(w, at, i < n, i < lead ? bonus : -bonus, imin(n - r, N), lane);
                }
            }
            if (quiet) {
                if (f.prev && g.counter && lane == 0) w[g.o_counter + (us << 12 | mfrom(f.prev) << 6 | mto(f.prev))] = (short)mv;
                if (lane == 0) { const u32 k = *(const Word*)L->kill[ply]; if ((k & 0xffff) != mv) *(Word*)L->kill[ply] = k << 16 | mv; }
                w_sync<N>();
                const u64 threats = g.threat ? f.thr_all : 0;
                const int row = g.cont_bits ? cont_row(p, f.prev) : -1, n = f.ntq + 1;
                for (int r = 0; r < n; r += N) {
                    const int i = r + lane;
                    u32 at = 0, ct = 0;
                    if (i < n) {
                        const u32 m = i ? tried[i - 1] : mv;
                        at = hist_at(g, us, threats, m);
                        if (row >= 0) ct = cont_at(g, row, kind_at(p, mfrom(m)), mto(m));
                    }
                    w_gravity<N>(w, at, i < n, i ? -bonus : bonus, imin(n - r, N), lane);
                    if (row >= 0) w_gravity<N>(w, ct, i < n, i ? -bonus : bonus, imin(n - r, N), lane);
                }
            }
            ret = f.alpha;
            phase = PH_RETURN;
            if (!f.ex) {
                if (!f.check) w_corr_update<N>(g, w, L->C[fp], p, depth, f.best, f.best_move, LOWER, lane);
                W_KEEP(depth, to_tt(ret, ply), LOWER, f.best_move, f.tt_pv)
            }
        } while (0);
        W_AGREE("before PH_ROOTAFTER")
        if (W_ON(PH_ROOTAFTER)) do {
            W_PASS(phase)
            if (RG_LIMIT(rule, soft_rule) || L->plain == 2) {
                w_sync<N>();
                if (lane == 0) L->RN[root_slot(L, f.n, f.cur)] += nodes - L->root_from;
                w_sync<N>();
            }
            const int best_ = f.best, alpha_ = f.alpha, idx_ = f.idx;
            w_apart<N>();
            if (ret > best_) { f.best = ret; f.best_move = f.cur; }
            if (ret > alpha_) f.alpha = ret;
            f.idx = (u8)(idx_ + 1);
            phase = f.alpha >= f.beta || f.idx >= f.n ? PH_ROOTEND : PH_ROOTNEXT;
        } while (0);
        W_AGREE("before PH_ROOTEND")
        if (W_ON(PH_ROOTEND)) do {
            W_PASS(phase)
            const int s = f.best, bound = s <= f.alpha0 ? UPPER : s >= f.beta ? LOWER : EXACT;
            w_sync<N>();
            { Slot* const set = w_set(g, (Slot*)w, cur.key); WEntry<N> x; w_entry<N>(g, set, x, true, lane); w_store<N>(g, set, x, room.age, cur.key, f.depth, to_tt(s, 0), false, 0, bound, bound == UPPER ? 0 : f.best_move, true, lane); }
            w_sync<N>();
            phase = PH_ROOT;
            const int depth = L->D, wa = L->wa, wb = L->wb;
            const int fails = L->fails + 1;
            if (depth >= 4 && s <= wa) { W_PUT(L->fails, fails) W_PUT(L->wa, -root_edge(-wa, -s, 2 * PAR(TP_ASP), fails)) break; }
            if (depth >= 4 && s >= wb) { W_PUT(L->fails, fails) W_PUT(L->wb, root_edge(wb, s, 2 * PAR(TP_ASP), fails)) break; }
            const int stable = L->stable, had = L->best_score;
            const u32 old = L->best_move, bm = f.best_move;
            W_PUT(L->before, had)
            W_PUT(L->best_score, s)
            W_PUT(L->stable, bm && bm != old ? 0 : stable + 1)
            if (bm) {
                W_PUT(L->best_move, bm)
                int at = -1;
                for (int i = lane; i < f.n; i += N) if (L->R[i] == bm) at = i;
                at = w_max<N>(at);
                if (at > 0) { const u32 head_ = L->R[0]; w_sync<N>(); if (lane == 0) { L->R[at] = head_; L->R[0] = bm; } w_sync<N>(); }
            }
            W_PUT(L->completed, depth)
        } while (0);
        W_AGREE("before PH_ROOT")
        if (W_ON(PH_ROOT)) do {
            W_PASS(phase)
            if (!f.n) {
                W_PUT(L->completed, 0)
                W_PUT(L->best_score, 0)
                W_PUT(L->res.score, f.known ? -MATE : 0)
                W_PUT(L->overflow, 4u)
                finished = true;
                break;
            }
            int depth = L->D;
            if (depth == L->completed) {
                if (depth >= g.max_depth || (depth && L->plain != 1 && (L->plain ? f.n == 1 || over_soft(L, L->own_soft, 1, f.n, nodes - L->spent)
                                                                                 : over_soft(L, RG_LIMIT(soft, soft_limit), RG_LIMIT(rule, soft_rule), f.n, nodes)))) { finished = true; break; }
                depth++;
                int wa = -INF, wb = INF;
                const int before = L->best_score;
                if (depth >= 4 && before > -INF) { wa = before - PAR(TP_ASP); wb = before + PAR(TP_ASP); }
                W_PUT(L->D, depth)
                W_PUT(L->fails, 0)
                W_PUT(L->wa, wa)
                W_PUT(L->wb, wb)
            }
            f.alpha = f.alpha0 = L->wa; f.beta = L->wb; f.depth = (short)depth;
            CorrAt c;
            w_corr_index<N>(g, cur, 0, c, lane);
            int had, corr;
            const u64 e = w_probe<N>(g, (Slot*)w, w, cur.key, cur.stm, &c, had, corr, nullptr, room.se2, lane);
            f.tt = e;
            f.tt_move = (u16)e;
            f.check = f.known;
            phase = PH_ROOTORDER;
            if (f.check) { W_PUT(L->se[0], NO_EVAL) break; }
            room.c = c;
            if (e && e_eval(e) != -32768) room.value = e_eval(e);
            else if (had != NO_EVAL) room.value = had;
            else W_WANT(0, cur.key, PH_ROOTORDER)
        } while (0);
        W_AGREE("before PH_ROOTNEXT")
        if (W_ON(PH_ROOTNEXT)) do {
            W_PASS(phase)
            w_sync<N>();
            f.cur = (u16)L->R[f.idx];
            if (RG_LIMIT(rule, soft_rule) || L->plain == 2) W_PUT(L->root_from, nodes)
            f.test = 0;
            phase = PH_GO;
        } while (0);
        W_AGREE("before PH_NEXT")
        if (W_ON(PH_NEXT)) do {
            W_PASS(phase)
            const int pick = f.pick, ng = f.ng, np = f.np, nq = f.nq, nb = f.nb;
            const bool main = pick == PK_MAIN, first = f.tt_pending != 0;
            u32 mv = 0;
            int stage = SG_TT;
            w_apart<N>();
            if (first) { f.tt_pending = 0; mv = f.tt_move; }
            else if (ng) { mv = w_take_capture<N>(L->A + f.tbase, 1, ng, lane); f.ng = (u8)(ng - 1); stage = SG_GOOD; }
            else if (f.pending) { phase = PH_SCORE; break; }
            else if (np | nq) {
                const bool first_list = np != 0;
                mv = w_take_quiet<N>(L->Q + f.base + (first_list ? 0 : room4(f.nu)), first_list ? np : nq, lane);
                if (first_list) f.np = (u8)(np - 1); else f.nq = (u8)(nq - 1);
                stage = first_list ? SG_PRIORITY : SG_QUIET;
            } else if (nb) { mv = w_take_capture<N>(L->A + f.tbase + f.nt - 1, -1, nb, lane); f.nb = (u8)(nb - 1); stage = SG_BAD; }
            f.cur = (u16)mv;
            f.stage = (u8)stage;
            if (!main) {
                if (!mv) {
                    if (pick == PK_PROBCUT) { f.pick = PK_MAIN; phase = PH_GEN; break; }
                    ret = f.best == -INF ? f.alpha : f.best;
                    W_KEEP(0, to_tt(ret, f.ply), ret <= f.alpha0 ? UPPER : EXACT, f.best_move ? f.best_move : f.tt_move, false)
                    break;
                }
                f.test = pick == PK_PROBCUT || (pick == PK_QCAPS && stage == SG_TT);
                f.thr = pick == PK_PROBCUT ? f.beta + PAR(TP_PCM) - f.se : 0;
                phase = PH_GO;
                break;
            }
            if (!mv) {  // all moves done
                const int best = f.best;
                phase = PH_RETURN;
                if (f.ex) { ret = best == -INF ? f.alpha : best; break; }
                const int bound = best <= f.alpha0 ? UPPER : EXACT;
                if (!f.check) w_corr_update<N>(g, w, L->C[fp], cur, f.depth, best, f.best_move, bound, lane);
                W_KEEP(f.depth, to_tt(best, f.ply), bound, bound == UPPER ? 0 : f.best_move, f.tt_pv)
                ret = best;
                break;
            }
            const u32 ex = f.ex;
            if (mv == ex) break;
            f.ext = 0;
            f.passed = 0;
            phase = PH_MOVE;
            const u64 e = f.tt;
            if (g.singular && stage == SG_TT && !ex && (int)f.xs * 8 < 4 * f.ply && f.depth >= 7 && e_bound(e) != UPPER && e_depth(e) >= f.depth - 3) {
                const int s = from_tt(e_score(e), f.ply);
                if (iabs(s) < MATE - MAXP) {
                    const int sb = s - PAR(TP_SEM) * f.depth / 16;
                    w_call_neg<N>(L, fp, f, R_SE, (f.depth - 1) / 2 - f.check, sb - 1, sb, f.ply, f.prev, false, f.check, f.cut, lane);
                    phase = PH_ENTER;
                }
            }
        } while (0);
        W_AGREE("before PH_MOVE")
        if (W_ON(PH_MOVE)) do {
            W_PASS(phase)
            const u32 mv = f.cur;
            const int stage = f.stage, depth = f.depth, idx = f.idx;
            const bool quiet = stage == SG_TT ? !(mkind(mv) == 4 || is_capture(cur, mv)) : stage == SG_PRIORITY || stage == SG_QUIET;
            const bool exempt = quiet && (mv == f.k0 || mv == f.k1 || mv == f.counter);
            const bool prunable = !f.check && f.beta - f.alpha <= 1;
            f.quiet = quiet; f.exempt = exempt;
            f.test = 0;
            phase = PH_NEXT;  // when the move is left out
            if (quiet && !exempt && prunable) {
                if (depth <= 3 && f.best > -(MATE - 1000) && idx >= lmp_limit(depth)) { f.nq = 0; break; }
                if (depth <= 8 && idx > 0 && !f.passed && W_FUTILITY(cur) <= f.alpha) { phase = PH_FUTILE; break; }
                if (idx > 0 && depth <= 8 && f.best > -(MATE - 1000)) {
                    const bool safe = !(f.thr_all & (BIT(mfrom(mv)) | BIT(mto(mv))));
                    if (!safe) { f.test = 1; f.thr = -(PAR(TP_SEEQ) * depth * depth); }
                }
            }
            if (stage == SG_BAD && prunable && depth <= 6 && idx > 0 && f.best > -(MATE - 1000)) {
                const int victim = kind_at(cur, mto(mv));
                const bool trade = depth == 1 && kind_at(cur, mfrom(mv)) == ROOK && (victim == KNIGHT || victim == BISHOP);
                if (!trade) { f.test = 1; f.thr = -96 * depth - (g.capture ? w[cap_at(g, cur, mv)] : 0) / 64; }
            }
            phase = PH_GO;
        } while (0);
        W_AGREE("before PH_GO")
        if (W_ON(PH_GO)) do {  // plays f.cur
            W_PASS(phase)
            const int ply = f.ply;
            const u32 mv = f.cur;
            const bool lost = f.test && !see_ge(cur, mv, f.thr);
            W_SUBD(7)
            if (lost) { phase = PH_NEXT; break; }
            BPos d;
            w_make<N>(cur, mv, d, g.table, lane);
            W_SUBD(8)
            room.next = d;
            w_put_pos<N>(L, room.ngame, ply + 1, d, lane);
            W_SUBD(9)
            const bool gives = w_in_check<N>(d, lane);
            W_SUBD(10)
            f.gives = gives;
            phase = PH_ENTER;
            const int alpha = f.alpha, beta = f.beta, depth = f.depth, idx = f.idx;
            if (f.mode != M_ROOT && f.pick == PK_MAIN && idx) {
                phase = PH_REDUCE;
                if (f.quiet && !f.check && depth >= 3 && idx >= 3 && !gives) {
                    const int had = eval_find(g, w, d.key);
                    if (had != NO_EVAL) room.value = had;
                    else W_WANT(ply + 1, d.key, PH_REDUCE)
                }
                break;
            }
            if (f.mode == M_ROOT) {
                const int red = idx >= 4 && depth >= 5;
                if (!idx) w_call_neg<N>(L, fp, f, RR_FIRST, depth - 1, -beta, -alpha, 1, mv, true, gives, false, lane);
                else w_call_neg<N>(L, fp, f, red ? RR_RED : RR_ZW, depth - 1 - red, -alpha - 1, -alpha, 1, mv, true, gives, true, lane);
            } else if (f.pick == PK_PROBCUT) w_call_qs<N>(L, fp, f, R_PCQ, -(beta + PAR(TP_PCM)), -(beta + PAR(TP_PCM)) + 1, ply + 1, mv, gives, lane);
            else if (f.pick != PK_MAIN) w_call_qs<N>(L, fp, f, R_QS, -beta, -alpha, ply + 1, mv, gives, lane);
            else w_call_neg<N>(L, fp, f, R_FIRST, depth - 1 + f.ext, -beta, -alpha, ply + 1, mv, true, gives, beta - f.alpha0 <= 1 && !f.cut, lane);
            cur = d;
        } while (0);
        W_AGREE("before PH_REDUCE")
        if (W_ON(PH_REDUCE)) do {
            W_PASS(phase)
            const int ply = f.ply, depth = f.depth, idx = f.idx, us = cur.stm;
            const u32 mv = f.cur;
            const bool gives = f.gives, pv = f.beta - f.alpha0 > 1;
            int red = 0;
            if (f.quiet && !f.check && depth >= 3 && idx >= 3) {
                int r = RG_LMR(imin(depth, 63) * 64 + imin(idx, 63));
                if (PAR(TP_FULL)) r += PAR(TP_FULL) * fullness(cur) / 22;
                if (depth >= 5 && idx >= 7) r += PAR(TP_EXTRA);
                if (gives) r -= 963;
                bool good = f.exempt;
                if (!good) {
                    const int row = g.cont_bits ? cont_row(cur, f.prev) : -1;
                    const int h = w[hist_at(g, us, g.threat ? f.thr_all : 0, mv)], ch = row < 0 ? 0 : w[cont_at(g, row, kind_at(cur, mfrom(mv)), mto(mv))];
                    good = h > 0 || ch > 0;
                }
                if (good) r -= PAR(TP_PRIO);
                if (f.cut) r += PAR(TP_CUT);
                if (f.tt_pv && !pv) r -= PAR(TP_TTPV);
                if (!f.improving) r += 304;
                if (!gives && -room.value > f.alpha - 13) r -= PAR(TP_CHILD);
                r += 512;
                r = r >= 0 ? r / 1024 : -((-r + 1023) / 1024);
                red = iclamp(r, 0, imax(depth - 2, 0));
            }
            w_call_neg<N>(L, fp, f, red ? R_RED : R_ZW, imax(depth - 1 - red, 0), -f.alpha - 1, -f.alpha, ply + 1, mv, true, gives, red || !f.cut, lane);
            cur = room.next;
            phase = PH_ENTER;
        } while (0);
        W_AGREE("before PH_ENTER")
        if (W_ON(PH_ENTER)) do {
            W_PASS(phase)
            if (w_from<N>(W_NOW() - begun, 0) >= budget) { stop = true; break; }
            const int ply = f.ply;
            nodes++;
            if (nodes >= RG_LIMIT(limit, node_limit)) { finished = true; break; }
            if (ply >= RG_PLY || fp >= RG_FRAMES - 1) { W_PUT(L->overflow, 1u) finished = true; break; }
            if (fp > room.max_fp) room.max_fp = fp;
            f.floor0 = f.qfloor0 = 0;
            f.n = 0; f.nu = f.nt = 0;
            phase = PH_RETURN;
            ret = 0;
            const int past = cur.hm >= 100 ? 0 : w_past<N>(g, L, room.ngame, room.null_idx, cur, ply, f.ex, f.alpha < 0, lane);
            if (cur.hm >= 100) phase = f.known ? PH_FIFTY : PH_RETURN;  // mate outranks the claim
            else if (past & 1) {}
            else if (insufficient(cur)) { if (POPC(knights(cur)) == 2) phase = PH_KNIGHTS; }
            else if (past) {
                if (f.beta > 0) {
                    f.alpha = 0;
                    if (f.mode == M_NEG) f.floor0 = 1;
                    else f.qfloor0 = 1;
                    phase = PH_BODY;
                }
            } else phase = PH_BODY;
        } while (0);
        W_AGREE("before PH_BODY")
        if (W_ON(PH_BODY)) do {  // to the static evaluation; also a node handed on to quiescence
            W_PASS(phase)
            const int ply = f.ply;
            int depth = f.depth, alpha = f.alpha, beta = f.beta;
            const bool check = f.known != 0;
            const u32 ex = f.ex;
            const bool neg = f.mode == M_NEG;
            w_apart<N>();
            f.check = check;
            if (neg) {
                depth += check;
                alpha = imax(alpha, -MATE + ply);
                beta = imin(beta, MATE - ply - 1);
                f.alpha = alpha; f.beta = beta;
                if (alpha >= beta) { ret = alpha; phase = PH_RETURN; break; }
                if (depth <= 0) {
                    if (!ex) f.mode = M_QS;
                    else depth = 1;
                }
                f.depth = (short)depth;
            }
            f.alpha0 = alpha;
            W_SUBD(20)
            CorrAt c;
            if (!check) w_corr_index<N>(g, cur, f.prev, c, lane);
            int had, corr;
            W_SUBD(21)
            const u64 e = w_probe<N>(g, (Slot*)w, w, cur.key, cur.stm, check ? nullptr : &c, had, corr, f.mode == M_NEG && ply >= 2 ? L->se + ply - 2 : nullptr, room.se2, lane);
            W_SUBD(22)
            f.tt = e;
            f.tt_move = (u16)e;
            const bool pv = beta - alpha > 1;
            f.tt_pv = pv || (e >> 63);
            if (e) {
                const bool usable = f.mode == M_QS || (!ex && !pv && e_depth(e) >= (!(u16)e && depth >= 4 ? depth - 1 : depth));
                const int s = from_tt(e_score(e), ply), b = e_bound(e);
                if (usable && (b == EXACT || (b == LOWER && s >= beta) || (b == UPPER && s <= alpha)) && e_fits(e, cur.hm)) {
                    ret = f.mode == M_QS && f.qfloor0 ? imax(s, 0) : s;
                    phase = PH_RETURN;
                    break;
                }
            }
            f.best = f.qfloor0 ? 0 : -INF;
            f.best_move = 0;
            f.improving = 0;
            if (check) {
                if (f.mode == M_NEG) {
                    W_PUT(L->se[ply], NO_EVAL)
                    if (!f.tt_move && depth >= 4) f.depth = (short)(depth - 1);
                    f.pick = PK_MAIN;
                } else f.pick = PK_QEVADE;
                phase = PH_GEN;
                break;
            }
            c.eval = corr;  // the sum until the evaluation is known
            room.c = c;
            phase = PH_EVALED;
            if (e && e_eval(e) != -32768) room.value = e_eval(e);
            else if (had != NO_EVAL) room.value = had;
            else W_WANT(ply, cur.key, PH_EVALED)
        } while (0);
        W_AGREE("before PH_EVALWAIT")
        if (W_ON(PH_EVALWAIT)) do {  // the net
            W_PASS(phase)
            const int ply = room.at;
            const BPos& p = ply == f.ply ? cur : room.next;
            nf::Planes now;
            now.q0 = p.q0; now.q1 = p.q1; now.q2 = p.q2; now.blk = p.blk;
            const u64 key = p.key;
            if (!holds) {
                w_sync<N>();
                w_copy<32>(&D->kept, heads + id, sizeof(nf::Kept), lane);
                w_sync<N>();
                holds = true;
            }
#ifdef RG_MATCH
            const nf::Net& net = nets.n[who[id] >> 1 & (MAX_NETS - 1)];
#endif
            const int v = W_EVALUATE(ply);
            w_sync<N>();
            { const int n_ = room.evals; w_apart<N>(); room.evals = n_ + 1; }
            if (lane == 0) eval_store(cache + w_cache_of(id WHO_PASS) * stride, eval_mask, key, v);
            room.value = v;
            phase = room.after;
        } while (0);
        W_AGREE("before PH_ROOTORDER")
        if (W_ON(PH_ROOTORDER)) do {
            W_PASS(phase)
            if (!f.check) {
                f.raw = (short)room.value;
                const int se = refine(f.tt, corr_apply(g, w, room.c, cur.stm, scale_eval(f.raw, cur.hm)), 0);
                w_sync<N>();
                if (lane == 0) { L->C[0] = room.c; L->se[0] = se; }
                w_sync<N>();
            }
            const WMaps mp = w_threats<N>(cur, cur.stm ^ 1, occ_of(cur), lane);
            const int n = f.n;
            w_sync<N>();
            for (int i = lane; i < n; i += N) {
                const u32 m = L->R[i];
                const int from = mfrom(m), pk = promo_kind(m), k = kind_at(cur, from);
                int s;
                if (f.tt_move && m == f.tt_move) s = 2000000;
                else if (is_capture(cur, m)) s = 1000000 + w_see(cur, m) * 12;
                else {
                    s = (pk >= 0 ? piece_value(pk) : 0) - 100 + (mkind(m) == 6 ? 10 : 0) + w[hist_at(g, cur.stm, g.threat ? mp.all : 0, m)];
                    const u64 lesser = k == KNIGHT || k == BISHOP ? mp.pawn : k == ROOK ? mp.minor : k == QUEEN ? mp.rook : 0;
                    if (((lesser >> from) & 1) && !((lesser >> mto(m)) & 1)) s += 8085;
                }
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
            if (!L->best_move) W_PUT(L->best_move, top)
            f.idx = 0;
            f.best = -INF;
            f.best_move = 0;
            phase = PH_ROOTNEXT;
        } while (0);
        W_AGREE("before PH_GEN")
        if (W_ON(PH_GEN) || W_ON(PH_FIFTY) || W_ON(PH_STALE)) do {
            W_PASS(phase)
            const int ply = f.ply, us = cur.stm, base = f.base, tbase = f.tbase;
            const bool list = phase == PH_GEN;  // else only: is there any legal move?
            const int pick = f.pick;
            const bool caps = list && (pick == PK_QCAPS || pick == PK_PROBCUT);
            const BPos p = cur;
            u64 lost[3] = {0, 0, 0};  // squares where a minor piece, a rook, a queen would surely be lost
            WMaps m;
            const WMoves o = w_gen<N>(p, caps, list ? f.tt_move : 0, D, moves, L->Q + base, list ? RG_ARENA - base : 0, list && !caps ? &m : nullptr, lane);
            const int n = o.nt + o.nu + o.found;
            if (!list) {  // PH_FIFTY in check: mated or a draw; PH_STALE: `ret` stands unless it is stalemate
                if (phase == PH_FIFTY) ret = n ? 0 : -MATE + ply;
                else if (!n) ret = 0;
                phase = PH_RETURN;
                break;
            }
            if (caps) {
                const u64 them = side_of(p, us ^ 1), guarded = pawn_att(pawns(p) & them, us ^ 1) & them;
                lost[0] = guarded & pawns(p);
                lost[1] = guarded & (pawns(p) | knights(p) | bishops(p));
                lost[2] = lost[1] | (guarded & rooks(p));
            } else {
                f.thr_all = m.all;
                Threats t;
                t.pawn = m.pawn; t.minor = m.minor; t.rook = m.rook; t.pad = 0;
                w_sync<N>();
                if (lane == 0) L->T[fp] = t;
                w_sync<N>();
            }
            if (!n) {
                w_apart<N>();
                if (pick == PK_PROBCUT) { f.pick = PK_MAIN; break; }  // again, for all moves
                phase = PH_RETURN;
                if (f.check) ret = -MATE + ply;
                else if (pick == PK_MAIN) ret = 0;
                else {
                    ret = f.best;
                    if (!(side_of(p, us) & ~(pawns(p) | kings(p)))) phase = PH_STALE;
                }
                break;
            }
            f.n = (short)n;
            if (base + room4(2 * n) > RG_ARENA || tbase + n > RG_TACTICS || o.nt > W_LIST) { W_PUT(L->overflow, 2u) finished = true; break; }
            const int tactical = o.nt, nu = o.nu;
            int ng = 0, nb = 0;
            W_SUBD(17)
            for (int r = 0; r < tactical; r += N) {  // the captures' exchange values
                const int i = r + lane;
                W_AT_WORK(1, i < tactical)
                int what = 0;  // 1 good, 2 bad, 0 left out
                Ent e;
                e.sc = 0; e.mv = 0;
                if (i < tactical) {
                    const u32 mv = moves[i];
                    const int mover = kind_at(p, mfrom(mv)), to = mto(mv);
                    const u64 gone = !caps ? 0 : mover == KNIGHT || mover == BISHOP ? lost[0] : mover == ROOK ? lost[1] : mover == QUEEN ? lost[2] : 0;
                    if (!((gone >> to) & 1)) {
                        const int v = see(p, mv);
                        if (!caps || v >= 0) {
                            const int vk = mkind(mv) == 5 ? PAWN : kind_at(p, to);
                            const int victim = vk >= 0 ? piece_value(vk) : 0, attacker = piece_value(mover);
                            e.sc = v >= 0 ? (victim * 16 + v) * 1024 - imin(attacker, 1023) : v * 16 + victim - attacker;
                            if (!caps && g.capture) e.sc += w[cap_at(g, p, mv)] / 8;
                            e.mv = mv;
                            what = v >= 0 ? 1 : 2;
                        }
                    }
                }
                const u32 goods = w_ballot<N>(what == 1), bads = w_ballot<N>(what == 2), below = (1u << lane) - 1;
                if (what == 1) L->A[tbase + ng + __popc(goods & below)] = e;
                if (what == 2) L->A[tbase + tactical - 1 - nb - __popc(bads & below)] = e;
                ng += __popc(goods); nb += __popc(bads);
            }
            w_sync<N>();
            W_SUBD(18)
            f.nt = (u8)tactical;
            if (base + room4(2 * n) > room.max_arena) room.max_arena = base + room4(2 * n);
            f.nu = f.pending = (u8)nu; f.ng = (u8)ng; f.nb = (u8)nb; f.np = f.nq = 0;
            f.tt_pending = o.found;
            f.idx = f.ntq = f.ntc = 0;
            f.counter = f.k0 = f.k1 = 0;
            if (f.pick == PK_MAIN) {
                f.counter = f.prev && g.counter ? (u16)w[g.o_counter + (us << 12 | mfrom(f.prev) << 6 | mto(f.prev))] : 0;
                { const u32 k = *(const Word*)L->kill[ply]; f.k0 = (u16)k; f.k1 = (u16)(k >> 16); }
                f.best = -INF;
                f.best_move = 0;
                const int bound = f.check ? 0 : futility_of(f, p, par);  // fits: no evaluation is beyond CORR_BOUND, and the margin adds some hundreds
                f.est = (short)bound;
                f.futile = !f.check && f.beta - f.alpha <= 1 && f.depth <= 8 && bound <= f.alpha;
            }
            phase = PH_NEXT;
        } while (0);
        W_AGREE("before PH_SCORE")
        if (W_ON(PH_SCORE)) do {  // the quiets, when the good captures are used up: all pointless, or scored
            W_PASS(phase)
            const int us = cur.stm, count = f.pending, base = f.base, second = base + room4(f.nu);
            const bool main = f.pick == PK_MAIN;
            const BPos p = cur;
            u32* list = L->Q;
            const int best_ = f.best;
            w_sync<N>();
            phase = PH_NEXT;
            f.pending = 0;
            if (main && f.futile && f.idx > 0) {
                const CheckInfo ci = check_info(p);
                bool special = false;
                for (int i = lane; i < count; i += N) {
                    const u32 m = list[base + i];
                    special |= m == f.k0 || m == f.k1 || m == f.counter || m == f.ex || gives_check(p, ci, m);
                }
                if (!w_ballot<N>(special)) {
                    if (best_ <= -(MATE - 1000) || f.idx < lmp_limit(f.depth)) f.best = imax(best_, W_FUTILITY(p));
                    break;
                }
            }
            const Threats t = L->T[fp];
            const u64 all = g.threat ? f.thr_all : 0;
            const int row = main && g.cont_bits ? cont_row(p, f.prev) : -1;
            int np = 0, nq = 0;
            for (int r = 0; r < count; r += N) {
                const int i = r + lane;
                bool good = false;
                u32 out = 0;
                W_AT_WORK(2, i < count)
                if (i < count) {
                    const u32 m = list[base + i];
                    const int from = mfrom(m), to = mto(m), kind = kind_at(p, from), special = mkind(m);
                    const int h = w[hist_at(g, us, all, m)], ch = row < 0 ? 0 : w[cont_at(g, row, kind, to)];
                    const bool k0 = m == f.k0, k1 = m == f.k1, ctr = m == f.counter;
                    int score = h + ch - 100 + (k0 ? 30000 : ctr ? 20000 : k1 ? 10000 : 0);
                    if (special == 6) score += 10;
                    else if (special >= 1 && special <= 4) score += piece_value(special);
                    const u64 lesser = kind == KNIGHT || kind == BISHOP ? t.pawn : kind == ROOK ? t.minor : kind == QUEEN ? t.rook : 0;
                    const int esc = (lesser >> from) & ~(lesser >> to) & 1 ? 8085 : 0;
                    good = k0 || k1 || ctr || h > 0 || ch > 0;
                    out = pack_quiet((good ? score : imax(score, h)) + esc, m);
                }
                const u32 goods = w_ballot<N>(good), here = count - r >= N ? w_all<N>() : (1u << (count - r)) - 1, below = (1u << lane) - 1;
                if (i < count) list[good ? base + np + __popc(goods & below) : second + nq + __popc(~goods & below)] = out;
                np += __popc(goods); nq += __popc(here & ~goods);
                w_sync<N>();
            }
            f.np = (u8)np; f.nq = (u8)nq;
        } while (0);
        W_AGREE("before PH_FUTILE")
        if (W_ON(PH_FUTILE)) do {  // a quiet move too far below alpha: only a check can still matter
            W_PASS(phase)
            const BPos p = cur;
            const CheckInfo ci = check_info(p);
            if (gives_check(p, ci, f.cur)) { f.passed = 1; phase = PH_MOVE; break; }
            phase = PH_NEXT;
            const bool futile = f.futile;
            w_apart<N>();
            f.best = imax(f.best, W_FUTILITY(p));
            if (!futile) break;
            f.futile = 0;  // of the quiets left, only refutations and checks can still matter
            for (int l = 0; l < 2; l++) {
                u32* q = L->Q + f.base + (l ? room4(f.nu) : 0);
                const int n = l ? f.nq : f.np;
                int kept = 0;
                w_sync<N>();
                for (int r = 0; r < n; r += N) {
                    const int i = r + lane;
                    bool keep = false;
                    u32 v = 0;
                    if (i < n) { v = q[i]; const u32 m = quiet_move(v); keep = m == f.k0 || m == f.k1 || m == f.counter || gives_check(p, ci, m); }
                    const u32 kept_here = w_ballot<N>(keep);
                    if (keep) ((int*)L->scratch)[kept + __popc(kept_here & ((1u << lane) - 1))] = (int)v;
                    kept += __popc(kept_here);
                }
                w_sync<N>();
                bool tie = false;  // two of one score: the list stays as it was
                if (kept > 1) {
                    for (int i = lane; i < kept; i += N) for (int j = 0; j < i; j++) tie |= (u32)((int*)L->scratch)[j] >> 15 == (u32)((int*)L->scratch)[i] >> 15;
                    tie = w_ballot<N>(tie) != 0;
                }
                if (tie) continue;
                for (int i = lane; i < kept; i += N) q[i] = (u32)((int*)L->scratch)[i];
                if (l) f.nq = (u8)kept; else f.np = (u8)kept;
            }
            w_sync<N>();
        } while (0);
        W_AGREE("before PH_KNIGHTS")
        if (W_ON(PH_KNIGHTS)) do {
            W_PASS(phase)
            w_sync<N>();
            if (lane == 0) ret = two_knights(cur, f.ply, L->scratch_mv);
            ret = (int)w_from<N>((u32)ret, 0);
            phase = PH_RETURN;
        } while (0);
        if (!finished && !stop && (PART < 0 || w_part_of_now(phase) == PART)) break;  // on it goes, in the next round
        // the game is written back and goes to whom it concerns
        if (holds) w_copy<N>(heads + id, &D->kept, sizeof(nf::Kept), lane);
        number = w_draw<N>(rings, HOME, lane);
        room.fp = fp; room.phase = phase; room.ret = ret; room.nodes = nodes;
        w_sync<N>();
#ifdef W_OWN
        if (lane == 0) rooms[id] = room;
#else
        w_copy<N>(rooms + id, &room, sizeof(Room), lane);
#endif
        if (lane == 0) {
            if (PART < 0) atomicAdd(&ctr[C_SPLIT], (u32)room.evals);
            L->nodes = nodes;
            if (finished) {
                L->max_fp = room.max_fp; L->max_arena = room.max_arena;
                L->res.move = L->best_move;
                if (L->overflow != 4) L->res.score = L->completed > 0 ? L->best_score : 0;
                L->res.nodes = nodes;
                L->res.depth = L->completed;
                L->state = 0;
                Done d;
                d.r = L->res; d.lane = id; d.overflow = L->overflow; d.max_fp = room.max_fp; d.max_arena = room.max_arena; d.spent = L->spent;
                done[atomicAdd(&ctr[C_DONE], 1u) % (2 * count)] = d;
            }
        }
        w_sync<N>();
        if (!finished) w_give<N>(rings, ids, count, PART < 0 ? HOME : w_part_of_now(phase), id, lane);
        id = -1;
        W_HERE(254, -1, group)
        } while (0);
    }
    W_HERE(255, -1, group)
    if (lane == 0) atomicAdd(&ctr[C_IDLE + HOME], idle / (32 / N) >> 8);
#undef W_ON
#undef W_WANT
#ifdef RG_WSUB
    for (int i = lane; i < 31; i += N) atomicAdd(prof + 2 * PH_COUNT + i, (unsigned long long)D->sub[i]);
#endif
#undef W_PUT
}
// The part of the net: a warp an evaluation. Only what it needs of a game is loaded, and only its answer written.
__device__ inline void warp_net(u32 count, const StepCfg& STEP_CFG, u32* ctr, u32 budget, u32 begun, Rings* rings, u32* ids, Room* rooms WHO_PARAM, NETS_PARAM, int4* accs, nf::Kept* heads,
                                EvalPair* cache, u32 stride, u32 eval_mask, Desk* D, u32 lane W_PROF_PARAM) {
    u32 number = w_draw<32>(rings, W_NET, lane), served = 0, idle = 0;
#undef W_AT_GROUP
#define W_AT_GROUP 0
    constexpr int W_ROLE = W_NET;
    (void)W_ROLE;
#ifdef RG_WPROF
    u32 since = begun;
    int was = PH_COUNT;
#endif
#ifdef RG_WSUB
    for (int i = lane; i < 32; i += 32) D->sub[i] = 0;
    w_sync<32>();
#endif
    for (;;) {
        if (w_from<32>(W_NOW() - begun, 0) >= budget) break;
        const int id = w_take<32>(ids, count, W_NET, number, lane);
        if (id < 0) {
#ifdef GPU_EMU
            break;
#else
            const u32 pause = (u32)clock();
            while (w_from<32>((u32)clock() - pause, 0) < 200u) {}
            idle += (u32)clock() - pause;
#ifdef RG_WPROF
            W_VISIT(PH_COUNT)
#else
            W_HERE(254, -1, 0)
#endif
            continue;
#endif
        }
        W_VISIT(PH_EVALWAIT)
        Room* const R = rooms + id;
        const int at = R->at, ply = R->f.ply, after = R->after;
#if W_QUADS
        BPos here, there;
        for (int i = 0; i < 3; i++) { ((Word4*)&here)[i] = ((const Word4*)&R->cur)[i]; ((Word4*)&there)[i] = ((const Word4*)&R->next)[i]; }
#else
        const BPos here = R->cur, there = R->next;
#endif
        w_copy<32>(&D->kept, heads + id, sizeof(nf::Kept), lane);
        w_sync<32>();
        const BPos& p = at == ply ? here : there;
        nf::Planes now;
        now.q0 = p.q0; now.q1 = p.q1; now.q2 = p.q2; now.blk = p.blk;
#ifdef RG_MATCH
        const u32 mine = who[id];
        const nf::Net& net = nets.n[mine >> 1 & (MAX_NETS - 1)];
#endif
        const int v = W_EVALUATE(at);
        number = w_draw<32>(rings, W_NET, lane);
        w_copy<32>(heads + id, &D->kept, sizeof(nf::Kept), lane);
        if (lane == 0) {
            eval_store(cache + w_cache_of(id WHO_PASS) * stride, eval_mask, p.key, v);
            R->value = v; R->phase = after;
        }
        served++;
        w_give<32>(rings, ids, count, w_part_of_now(after), id, lane);
    }
    W_HERE(255, -1, 0)
    if (lane == 0) { atomicAdd(&ctr[C_SPLIT], served); atomicAdd(&ctr[C_IDLE + W_NET], idle >> 8); }
#ifdef RG_WSUB
    for (int i = lane; i < 31; i += 32) atomicAdd(prof + 2 * PH_COUNT + i, (unsigned long long)D->sub[i]);
#endif
}
}  // namespace rg
