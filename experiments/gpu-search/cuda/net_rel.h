// The net of 29 December (engine net/desc/h1024.net): 1,024 neurons a side, 512 of them also with a row for each pair of pieces where one attacks or defends
// the other ("relations", 75,040 rows). For net_warp.h, in the place of its evaluate_warp; built with -DNW_REL=1 -DRN_H=1024. --net PIECES,ROWS:LAYOUT+skip
//
// Neurons 0-255 and 512-767 have relations. A pair is neuron j with j + 512, so the first of the two rounds of 256 pairs has them all and the second none.
// - Accumulators are whole: bias in, piece rows shifted, relations added, and 0x8000 on top, which makes every value 0 to 65,535 (the engine's test
//   `no_position_overflows` shows that 16 bits are enough). Two values share a word, word = low + 65536 * high as an integer; everything is added to whole words, and
//   as only the last sum has to fit, no step needs to care for carries on the way.
// - Which relations changed: those of the kept position and of the new one that touch a square whose content differs, where touching means that it is the attacker's, the
//   victim's or one between them. No relation is of this kind in both positions, so nothing has to be compared. Each is found from its lowest such square,
//   by looking out from it in eight directions and by eight knight's jumps: a thread a direction, four squares at once.
#pragma once
#include "../chess.h"
namespace nf {
#ifdef RG_WSUB
#define W_SUB_HAND , marks
#else
#define W_SUB_HAND
#endif
static_assert(rn::H == 1024 && !NW_ANY && !NW_FAR, "build with -DRN_H=1024 and without NW_ANY; accumulators kept by king block (NW_FAR) were tried and cost 1%");
// ---- the shape (net/desc/h1024.net); rn::H and the layers' widths are in port/rd_net.h, the king map comes with --net ----
constexpr int REL_ROWS = 75040;                    // relations: attacker's side, kind, from, to; victim's side, kind (no kings)
constexpr int REL_COLUMNS = 512;                   // the first quarter and the third of the neurons, so that whole pairs have them
constexpr int REL_VICTIMS = 10, REL_A_SIDE = 3752; // victims a pair of squares; pairs of squares a side
constexpr int FIRST = 16;                          // neurons of the first small layer, the last of them straight to the result
// ---- what follows from it: a thread has 8 pairs a round ----
constexpr int NR = rn::HALF / 256, RR = REL_COLUMNS / 512;  // rounds of 256 pairs; those with relations come first
// ---- choices ----
// The net's list in shared memory (NW_LIST words) while rows are looked for, before it holds inputs: pairs, boards, then each side's rows. One side's inputs
// are at most 512 and are written when its rows have been read, so the second side's rows come behind them.
constexpr u32 REL_MOST = 256, AT_PAIRS = 0, AT_BOARDS = REL_MOST;   // relations that change at once (a position has some 90 at most; 88 were seen)
__device__ constexpr u32 at_rows(u32 q) { return 512 + q * 256; }   // rows of pieces, at most 64, then those of relations
#ifndef NW_EARLY
#define NW_EARLY 0
#endif
#ifndef NW_INPUTS_AT
#define NW_INPUTS_AT 2  // and of inputs' weights
#endif
#ifndef NW_ROWS_AT
#define NW_ROWS_AT 2    // rows of pieces asked for at once
#endif
#ifndef NW_REL_AT
#define NW_REL_AT 4     // and of relations
#endif
static_assert(RR == 1 && REL_COLUMNS == 512 && rn::HALF <= 512, "the relations' part is written for one round");
#ifndef NW_BY_PIECE
#define NW_BY_PIECE 12  // from so many changed squares on, relations are looked for piece by piece
#endif

template <class UP>
static Net make_rel(ng::HostNet& s, UP up) {
    if (!cheap_fits(s)) { fprintf(stderr, "this program is built for nets like h1024 (net_rel.h)\n"); exit(1); }
    const size_t columns = 512, bytes = REL_ROWS * columns;
    if (s.rel.size() != 16 + bytes || memcmp(s.rel.data(), "RDRL", 4) || s.rel[6] + 256u * s.rel[7] != columns) { fprintf(stderr, "this net needs its relations' rows, 512 columns: --net PIECES,ROWS:LAYOUT\n"); exit(1); }
    for (size_t j = 0; j < s.ft_b.size(); j++) s.ft_b[j] = (int16_t)(s.ft_b[j] ^ 0x8000);
    // the place of a value in a thread's 16 bytes: words 0-3 of a round's first halves, then their partners; two bytes of a word belong to one word of sums
    const auto place = [](int w, int h) { return (w / 2) * 4 + (w & 1) + 2 * h; };
    const auto neuron = [](int r, int t, int w, int h) { return (r * 32 + t) * 8 + (w & 3) * 2 + h + (w >= 4 ? rn::HALF : 0); };
    std::vector<u8> ft(s.rows8.size() + rn::H, 0x80), rel(bytes + columns, 0x80);  // the last row of each: nothing, for places left over
    for (size_t f = 0; f < (size_t)s.lay.blocks * 768; f++)
        for (int r = 0; r < NR; r++) for (int t = 0; t < 32; t++) for (int w = 0; w < 8; w++) for (int h = 0; h < 2; h++)
            ft[f * rn::H + (r * 32 + t) * 16 + place(w, h)] = (u8)s.rows8[f * rn::H + neuron(r, t, w, h)] ^ 0x80;
    for (size_t f = 0; f < REL_ROWS; f++)
        for (int t = 0; t < 32; t++) for (int w = 0; w < 8; w++) for (int h = 0; h < 2; h++) {
            const int j = neuron(0, t, w, h);
            rel[f * columns + t * 16 + place(w, h)] = s.rel[16 + f * columns + (j < 256 ? j : j - 256)] ^ 0x80;
        }
    std::vector<int16_t> bias, w1;
    for (int r = 0; r < NR; r++) for (int half = 0; half < 2; half++) for (int t = 0; t < 32; t++) for (int w = 0; w < 4; w++) for (int h = 0; h < 2; h++)
        bias.push_back(s.ft_b[neuron(r, t, w + 4 * half, h)]);
    for (int b = 0; b < rn::OUT; b++) for (int p = 0; p < 2; p++) for (int j = 0; j < rn::HALF; j++) for (int k = 0; k < 16; k++)
        w1.push_back(s.w1[(size_t)(b * rn::H1 + k) * rn::H + p * rn::HALF + j]);
    // number of a pair (attacker's kind and square, victim's square) among those of its side; the other side's pawns are kind 6
    std::vector<unsigned short> pair(7 * 4096, 0xffff);
    for (int side = 0; side < 2; side++)
        for (int k = 0, n = 0; k < 6; k++)
            for (int a = 0; a < 64; a++) {
                const u64 b = BIT(a), to = k == 0 ? (a < 8 || a > 55 ? 0 : pawn_att(b, side)) : k == 1 ? knight_att(b) : k == 5 ? king_att(b) : (k != 3 ? bishop_att(a, 0) : 0) | (k != 2 ? rook_att(a, 0) : 0);
                for (int v = 0; v < 64; v++) if (to >> v & 1) { if (!side || !k) pair[(side ? 6 : k) * 4096 + a * 64 + v] = (unsigned short)n; n++; }
            }
    Net n;
    memset(&n, 0, sizeof n);
    n.shift = s.shift; n.skip = s.skip_from;
    for (int b = 0; b < rn::OUT; b++) { n.out_b[b] = s.out_b[b]; n.out_scale[b] = (double)s.out_b[b] / (double)(255 * 64); }
    n.ft = (const int4*)up(ft.data(), ft.size());
    n.bias = (const int4*)up(bias.data(), bias.size() * 2);
    n.w1 = (const int4*)up(w1.data(), w1.size() * 2);
    n.tail = (const float*)up(s.tail.data(), s.tail.size() * 4);
    n.none = s.lay.blocks * 768;
    n.rel = (const int4*)up(rel.data(), rel.size());
    n.rel_pair = (const unsigned short*)up(pair.data(), pair.size() * 2);
    return n;
}

__device__ inline int rel_top(u64 x) {  // the highest bit; -1 if there is none
    const u32 hi = (u32)(x >> 32), lo = (u32)x;
    return hi ? 63 - __clz((int)hi) : 31 - __clz((int)lo);
}
__device__ inline u32 rel_prefix(u32 mine, u32& total, u32 lane) {  // the thread's first place; total: of all. Two counts of 16 bits can go together
    u32 at = mine;
    for (int o = 1; o < 32; o <<= 1) { const u32 y = __shfl_up_sync(NF_ALL, at, o); if (lane >= (u32)o) at += y; }
    total = __shfl_sync(NF_ALL, at, 31);
    return at - mine;
}
__device__ inline int rel_nth(u64 x, int n) {  // the square of set bit n, which must be there
    u32 w = (u32)x;
    int at = 0, c = __popc(w);
    if (n >= c) { n -= c; at = 32; w = (u32)(x >> 32); }
    for (int s = 16; s; s >>= 1) { c = __popc(w & ((1u << s) - 1)); if (n >= c) { n -= c; at += s; w >>= s; } }
    return at;
}
// Two boards of a byte a square, 0 empty, else kind + 1 and 8 for Black: the new position's and the kept one's. A thread four squares.
__device__ inline void rel_boards(const Planes& pos, const Planes& from, u32* boards, u32 lane, bool first) {
    const Planes& p = lane & 16 ? from : pos;
    const int at = 4 * (lane & 7);
    const bool high = lane & 8;
    const auto four = [&](u64 plane) { const u32 b = (high ? (u32)(plane >> 32) : (u32)plane) >> at & 15; return (b | b << 7 | b << 14 | b << 21) & 0x01010101u; };
    const u32 w = four(p.q0) | four(p.q1) << 1 | four(p.q2) << 2 | four(p.blk) << 3;
    if (first || (lane & 16)) boards[lane] = w;
}
// Pairs that changed: attacker's square, victim's << 6, and 1 << 12 if it is gone. Both ways of finding them give their number, and that of the gone ones << 16.
constexpr u32 VICTIMS = 0x3e3e, KNIGHTS = 0x0404;  // sets of codes: a bit each
__device__ inline u64 rel_reach(u32 code, int s, u64 occ) {
    const u32 k = (code & 7) - 1;
    u64 r = 0;
    if (k == 2 || k == 4) r = bishop_att(s, occ);
    if (k == 3 || k == 4) r |= rook_att(s, occ);
    if (k == 1) r = knight_att(BIT(s));
    if (k == 5) r = king_att(BIT(s));
    if (k == 0) r = pawn_att(BIT(s), (int)(code >> 3));
    return r;
}
// Piece by piece, for positions far apart (mostly: from nothing). A thread a piece.
__device__ inline u32 rel_by_piece(const Planes& pos, const Planes& from, const u8* boards, u32* pairs, u32 lane) {
    const u64 d = changed(pos, from);
    u32 total = 0;
    for (u32 gone = 0; gone < 2; gone++) {  // all relations of `pos` that a changed square touches, then those of `from`
        const Planes& p = gone ? from : pos;
        const u64 occ = p.q0 | p.q1 | p.q2;
        const int n = POPC(occ);
        if (!n) break;
        u64 b = 0;
        u32 s = 0;
        if ((int)lane < n) {
            s = rel_nth(occ, lane);
            const u32 code = boards[gone * 64 + s];
            b = rel_reach(code, s, occ) & occ & ~(p.q1 & p.q2);
            // an attacker that stays: a victim counts if it is another one or was not reached before
            if (!(d >> s & 1)) { const Planes& o = gone ? pos : from; const u64 other = o.q0 | o.q1 | o.q2; b &= d | ~rel_reach(code, s, other); }
        }
        u32 found, at = (total & 0xffff) + rel_prefix(POPC(b), found, lane);
        total += gone ? found * 0x10001u : found;
        for (; b; b &= b - 1, at++) if (at < REL_MOST) pairs[at] = s | (u32)CTZ(b) << 6 | gone << 12;
    }
    return total;
}
// By directions: thread lane & 7 looks one way from changed square lane >> 3.
__device__ inline u32 rel_by_ray(const Planes& pos, const Planes& from, u64 d, const u8* boards, u32* pairs, u32 lane) {
    const u32 way = lane & 7, line = way >> 1;  // the file, the rank, the two diagonals; odd: towards lower squares
    const bool down = way & 1;
    const u32 base_lo = line == 0 ? 0x01010101u : line == 1 ? 0xffu : line == 2 ? 0x08040201u : 0x10204080u, base_hi = line == 0 ? 0x01010101u : line == 1 ? 0u : line == 2 ? 0x80402010u : 0x01020408u;
    const u64 base = (u64)base_hi << 32 | base_lo;
    const int step = line == 0 ? 8 : line == 1 ? 1 : line == 2 ? 9 : 7;
    // codes that may move along the line: from afar, and to a neighbour; a pawn only its own way, so once for the piece in the middle and once for the other
    const u32 afar = line < 2 ? 0x3030u : 0x2828u, near = afar | 0x4040u, near_out = line < 2 ? near : near | (down ? 0x200u : 2u), near_in = line < 2 ? near : near | (down ? 2u : 0x200u);
    // a knight's jump: up two and across one, up one and across two, and the same downwards
    const int jump = way == 0 ? 0x21 : way == 1 ? 0x1f : way == 2 ? 0x12 : way == 3 ? 0x0e : way == 4 ? -0x21 : way == 5 ? -0x1f : way == 6 ? -0x12 : -0x0e;
    const u64 diff = d;
    const u64 occs[2] = {pos.q0 | pos.q1 | pos.q2, from.q0 | from.q1 | from.q2};
    u32 total = 0;
    while (d) {
        u64 m = d;
        if (lane & 8) m &= m - 1;
        if (lane & 16) { m &= m - 1; m &= m - 1; }
        d &= d - 1; d &= d - 1; d &= d - 1; d &= d - 1;
        const bool on = m != 0;
        const u32 x = on ? CTZ(m) : 0, r = x >> 3, f = x & 7;
        const int by = line == 0 ? (int)f : line == 1 ? (int)(8 * r) : 8 * ((int)r + (line == 2 ? -(int)f : (int)f - 7));
        const u64 below = (1ull << x) - 1;
        u64 ray = (by >= 0 ? base << by : base >> -by) & (down ? below : ~below << 1);
        if (!on) ray = 0;
        const int differs = down ? rel_top(ray & diff) : -1;  // a changed square lower than x: what lies beyond is found from there
        const u32 t88 = x + (x & 56) + (u32)jump, t = (t88 + (t88 & 7)) >> 1 & 63;
        const bool lands = on && !(t88 & 0x88) && !(way >= 4 && ((t & 32 ? (u32)(diff >> 32) : (u32)diff) >> (t & 31) & 1));  // jumps to a lower square that changed as well are found from there
        u32 word[2][4], flags = 0;
        NW_ONCE
        for (u32 k = 0; k < 2; k++) {
            u64 seen = ray & occs[k];
            if (!down) seen &= 0 - seen;
            const int a = rel_top(seen);
            const bool sees = a > differs;  // -1: nothing there
            const u32 at = sees ? a : 0, ca = sees ? boards[k * 64 + at] : 0, cx = on ? boards[k * 64 + x] : 0, ct = lands ? boards[k * 64 + t] : 0;
            const u32 across = __shfl_xor_sync(NF_ALL, at | ca << 6, 1), cb = across >> 6;
            const bool next = (down ? (int)x - a : a - (int)x) == step;
            const u32 out = (cx ? next ? near_out : afar : 0) >> cx & VICTIMS >> ca & 1, in = (next ? near_in : afar) >> ca & VICTIMS >> cx & 1;
            const u32 past = cx ? 0 : afar >> ca & VICTIMS >> cb & 1;  // through an empty square: both ends, and the thread that looks down knows of lower changes
            const u32 jumps = KNIGHTS >> cx & VICTIMS >> ct & 1, jumped = KNIGHTS >> ct & VICTIMS >> cx & 1;
            word[k][0] = (cx ? x | at << 6 : at | (across & 63) << 6) | k << 12;
            word[k][1] = at | x << 6 | k << 12;
            word[k][2] = x | t << 6 | k << 12;
            word[k][3] = t | x << 6 | k << 12;
            flags |= (out | past | in << 1 | jumps << 2 | jumped << 3) << 4 * k;
        }
        u32 all, at = total + rel_prefix(__popc(flags) | __popc(flags >> 4) << 16, all, lane) & 0xffff;
        total += all;
        if (at > REL_MOST - 8) flags = 0;
        NW_ONCE
        for (int i = 0; i < 8; i++) if (flags >> i & 1) pairs[at++] = word[i >> 2][i & 3];
    }
    return total;
}
#ifdef NW_COUNT
static struct RelCount { double n[2] = {}, pieces[2] = {}, rels[2] = {}, same = 0, big = 0;
    void add(bool nothing, u32 p, u32 r, bool s) { n[nothing]++; pieces[nothing] += p; rels[nothing] += r; same += s; big += !nothing && p >= 10; }
    ~RelCount() { const double all = n[0] + n[1]; fprintf(stderr, "ROWS a side: from nothing %.1f%% of the sides with %.1f rows of pieces and %.1f of relations; else %.2f and %.2f (%.1f%% of all have 10 of pieces or more); both sides from one position %.1f%%\n",
        100 * n[1] / all, pieces[1] / n[1], rels[1] / n[1], pieces[0] / n[0], rels[0] / n[0], 100 * big / all, 100 * same / all); } } rel_count;
#endif
// A side's rows in the list, as the byte where each starts in its table, and 1 if it is taken off: `pieces` places for rows of pieces, then up to `all` those of
// relations, both filled up with rows of nothing to what is asked for at once. off, rel_off: what the rows' offsets add to every value.
struct Rows { u32 pieces, off, all, rel_off; };
constexpr u32 PIECE_ROW = rn::H, REL_ROW = REL_COLUMNS;  // bytes
// All rows that lead from `from` to `pos`, for side(s) `sides` (1, 2 or both), into the list.
__device__ inline Rows find_rows(const Net& net, const Planes& pos, const Planes& from, u32 sides, const u32* blocks, const u32* flips, bool first, u32* list, u32 lane W_SUB_PARAM) {
    const u64 d = changed(pos, from), add = d & (pos.q0 | pos.q1 | pos.q2), sub = d & (from.q0 | from.q1 | from.q2);
    const u8* const boards = (const u8*)(list + AT_BOARDS);
    rel_boards(pos, from, list + AT_BOARDS, lane, first);
    __syncwarp();
    Rows rows;
    const u32 plus = POPC(add), minus = POPC(sub);
    rows.pieces = (plus + minus + NW_ROWS_AT - 1) / NW_ROWS_AT * NW_ROWS_AT;
    rows.off = 128 * rows.pieces - minus << net.shift;
    const u32 found = POPC(d) >= NW_BY_PIECE ? rel_by_piece(pos, from, boards, list + AT_PAIRS, lane) : rel_by_ray(pos, from, d, boards, list + AT_PAIRS, lane);
    const u32 total = min(found & 0xffffu, 256u - 64 - NW_ROWS_AT - NW_REL_AT), places = (total + NW_REL_AT - 1) / NW_REL_AT * NW_REL_AT;
    rows.all = rows.pieces + places;
    rows.rel_off = 128 * places - (found >> 16);
    W_SUB(26)
    for (u32 i = lane; i < rows.pieces; i += 32) {  // a thread a piece
        const bool gone = i >= plus, on = i < plus + minus;
        const u32 s = on ? rel_nth(gone ? sub : add, gone ? i - plus : i) : 0, code = boards[gone * 64 + s] - 1;
        for (u32 q = 0; q < 2; q++) if (sides >> q & 1) list[at_rows(q) + i] = on ? (blocks[q] + (code >> 3 == q ? 0 : 384) + (code & 7) * 64 + (s ^ flips[q])) * PIECE_ROW | (u32)gone : net.none * PIECE_ROW;
    }
    __syncwarp();
    W_SUB(27)
    for (u32 i = lane; i < places; i += 32) {  // a thread a pair
        const bool on = i < total;
        const u32 p = on ? list[AT_PAIRS + i] : 1 << 6, a = p & 63, v = p >> 6 & 63, gone = p >> 12, ca = boards[gone * 64 + a] - 1, cv = boards[gone * 64 + v] - 1, ka = ca & 7, kv = cv & 7;
        u32 n[2] = {0, 0};
        for (u32 q = 0; q < 2; q++) if (sides >> q & 1) n[q] = __ldg(net.rel_pair + (on ? (ka == 0 && ca >> 3 != q ? 6 : ka) * 4096 + (a ^ flips[q]) * 64 + (v ^ flips[q]) : 0));
        for (u32 q = 0; q < 2; q++) if (sides >> q & 1) list[at_rows(q) + rows.pieces + i] = (on ? (((ca >> 3) ^ q) * REL_A_SIDE + n[q]) * REL_VICTIMS + ((cv >> 3) ^ q) * 5 + kv : REL_ROWS) * REL_ROW | gone;
    }
    __syncwarp();
    return rows;
}
// Rows' bytes onto a thread's sums, two a word: x are offset by 128; turned round, a byte b counts as 255 - b.
__device__ inline void rows_onto(u32* sums, const int4* x, const u32* turn, int rows) {
    NW_ONCE
    for (int j = 0; j < 4; j++) {
        u32 low = 0, high = 0;
        NW_ONCE
        for (int i = 0; i < rows; i++) {
            const u32 v = (u32)(j == 0 ? x[i].x : j == 1 ? x[i].y : j == 2 ? x[i].z : x[i].w);
            low += (v ^ turn[i]) & 0x00ff00ffu; high += (v >> 8 ^ turn[i]) & 0x00ff00ffu;
        }
        sums[2 * j] += low; sums[2 * j + 1] += high;
    }
}
__device__ inline const int4* row_at(const int4* mine, u32 r) { return (const int4*)((const char*)mine + (r & ~1u)); }  // mine: the thread's part of the table's first row
// All 32 threads together; the engine's static eval in every thread (net_warp.h).
__device__ inline int evaluate_warp(const Net& net, const Planes& pos, int stm, int ply, int4* acc, Kept* kept, u32* list, u32 lane W_SUB_PARAM) {
    const u64 occ = pos.q0 | pos.q1 | pos.q2;
    const int count = POPC(occ), bucket = min(count < 2 ? 0 : (count - 2) * rn::OUT / 32, rn::OUT - 1), here = ply & (NW_SLOTS - 1);
    const int side = lane >> 4, s = lane & 15;
    const u32 my_ctx = nw_context(pos, side, net.table);
    u32 best = 0xff00;
    if (s < NW_SLOTS && kept->ctx[side][s] == my_ctx) {
        const u32 rows = rows_between(pos, kept->at[s]);
        if (rows < (u32)count) best = rows << 8 | s;
    }
    for (int off = 8; off; off >>= 1) best = min(best, __shfl_xor_sync(NF_ALL, best, off));
    W_SUB(0)
    const int4* w1 = net.w1 + bucket * 2 * rn::HALF * 2;
    u32 flips[2], picks[2], blocks[2];
    for (int q = 0; q < 2; q++) {
        const u32 ctx = __shfl_sync(NF_ALL, my_ctx, q * 16);
        picks[q] = __shfl_sync(NF_ALL, best, q * 16);
        picks[q] = picks[q] >> 8 == 255 ? NW_SLOTS : picks[q] & 255;  // NW_SLOTS: from nothing
        blocks[q] = (ctx & 255) * 768; flips[q] = (q ? 56 : 0) ^ (ctx & 256 ? 7 : 0);
    }
    Rows rows[2];
    const bool same = picks[0] == picks[1];  // both sides mostly start from the same position
    for (int q = 0; q < 2; q++) {
        if (q && same) { rows[1] = rows[0]; break; }
        Planes from = {0, 0, 0, 0};
        if (picks[q] < NW_SLOTS) from = kept->at[picks[q]];
        rows[q] = find_rows(net, pos, from, same ? 3u : 1u << q, blocks, flips, !q, list, lane W_SUB_HAND);
    }
    W_SUB(24)
#ifdef NW_COUNT  // the stand-in counts the rows a side of an evaluation needs
    if (!lane) for (int q = 0; q < 2; q++) rel_count.add(picks[q] == NW_SLOTS, rows[q].pieces, rows[q].all - rows[q].pieces, same);
#endif
    u32 listed = 0;
    for (int q = 0; q < 2; q++) {
        const u32 slot = picks[q];
const u32 *const mine = list + at_rows(q), pieces = rows[q].pieces, all = rows[q].all;
        const int4* const src = slot < NW_SLOTS ? acc + (slot * 2 + q) * NW_SIDE + lane : net.bias + lane;
        int4* const dst = acc + (here * 2 + q) * NW_SIDE + lane;
        u32 a[NR][8];
        for (int r = 0; r < NR; r++) for (int w = 0; w < 8; w++) a[r][w] = 0;
        W_SUB(1)
        const int4 *const ft = net.ft + lane, *const rel = net.rel + lane;
        for (u32 i = 0; i < pieces; i += NW_ROWS_AT) {  // several rows at a time
            int4 x[NR][NW_ROWS_AT];
            u32 turn[NW_ROWS_AT];
            NW_ONCE
            for (u32 j = 0; j < NW_ROWS_AT; j++) {
                const u32 r = mine[i + j];
                const int4* const row = row_at(ft, r);
                NW_ONCE
                for (int k = 0; k < NR; k++) x[k][j] = __ldg(row + k * 32);
                turn[j] = 0u - (r & 1);
            }
            NW_ONCE
            for (int k = 0; k < NR; k++) rows_onto(a[k], x[k], turn, NW_ROWS_AT);
        }
        for (int r = 0; r < NR; r++) for (int w = 0; w < 8; w++) a[r][w] <<= net.shift;
        W_SUB(2)
#if NW_EARLY
        const int4 old[2 * NR] = {src[0], src[32], src[64], src[96]};
#endif
        for (u32 i = pieces; i < all; i += NW_REL_AT) {
            int4 x[NW_REL_AT];
            u32 turn[NW_REL_AT];
            NW_ONCE
            for (u32 j = 0; j < NW_REL_AT; j++) { const u32 r = mine[i + j]; x[j] = __ldg(row_at(rel, r)); turn[j] = 0u - (r & 1); }
            rows_onto(a[0], x, turn, NW_REL_AT);
        }
        W_SUB(25)
#if !NW_EARLY
        const int4 old[2 * NR] = {src[0], src[32], src[64], src[96]};
#endif
static_assert(NR == 2);
        const u32 offs[NR] = {(rows[q].off + rows[q].rel_off) * 0x10001u, rows[q].off * 0x10001u};
        const int p = q ^ stm;  // 0: the side to move
        u32 found = 0, xs[2 * NR];
        for (int r = 0; r < NR; r++) {
            const int4 o0 = old[2 * r], o1 = old[2 * r + 1];
            const u32 o[8] = {(u32)o0.x, (u32)o0.y, (u32)o0.z, (u32)o0.w, (u32)o1.x, (u32)o1.y, (u32)o1.z, (u32)o1.w};
            for (int w = 0; w < 8; w++) a[r][w] += o[w] - offs[r];
            dst[r * 64] = make_int4(a[r][0], a[r][1], a[r][2], a[r][3]);
            dst[r * 64 + 32] = make_int4(a[r][4], a[r][5], a[r][6], a[r][7]);
            xs[2 * r] = xs[2 * r + 1] = 0;
            for (int w = 0; w < 4; w++) {
                const u32 l2 = a[r][w] ^ 0x80008000u, m2 = a[r][w + 4] ^ 0x80008000u;
                for (int h = 0; h < 2; h++) {
                    const int l = nw_clip((short)(l2 >> (16 * h))), m = nw_clip((short)(m2 >> (16 * h)));
                    const u32 x = ((u32)(unsigned short)l * (unsigned short)m + 256) >> 9;
                    xs[2 * r + (w >> 1)] |= x << (8 * ((w & 1) * 2 + h));
                }
            }
            found += __popc((xs[2 * r] + 0x7f7f7f7fu & 0x80808080u) | (xs[2 * r + 1] + 0x7f7f7f7fu & 0x80808080u) >> 1);  // a product is at most 127
        }
        W_SUB(28)
        // the pairs that are not zero, behind those of the other side: at most 512 a side
        u32 total, at = listed + rel_prefix(found, total, lane);
        __syncwarp();  // this side's relations have been read
        for (int r = 0; r < NR; r++)
            for (int t = 0; t < 8; t++) {
                const u32 x = (xs[2 * r + (t >> 2)] >> (8 * (t & 3))) & 255;
                if (x) list[at++] = (((p * NR + r) * 32 + lane) * 8 + t) << 8 | x;
            }
        listed += total;
        __syncwarp();
        W_SUB(3)
    }
    int z[16];
    for (int k = 0; k < 16; k++) z[k] = 0;
    for (u32 i = lane; i < (listed + 31 & ~31u); i += 32 * NW_INPUTS_AT) {  // some inputs a wait
        int4 y[NW_INPUTS_AT][2];
        u32 e[NW_INPUTS_AT];
        NW_ONCE
        for (u32 j = 0; j < NW_INPUTS_AT; j++) {
            e[j] = i + 32 * j < listed ? list[i + 32 * j] : 0;
            const int4* const c = w1 + (e[j] >> 8) * 2;
            y[j][0] = __ldg(c); y[j][1] = __ldg(c + 1);
        }
        NW_ONCE
        for (int j = 0; j < NW_INPUTS_AT; j++) {
            const short x = e[j] & 255;
            NW_ONCE
            for (int g = 0; g < 2; g++) {
                int* const o = z + 8 * g;
                const int4 v = y[j][g];
                o[0] += x * (short)v.x; o[1] += x * (short)(v.x >> 16); o[2] += x * (short)v.y; o[3] += x * (short)(v.y >> 16);
                o[4] += x * (short)v.z; o[5] += x * (short)(v.z >> 16); o[6] += x * (short)v.w; o[7] += x * (short)(v.w >> 16);
            }
        }
    }
    __syncwarp();
    W_SUB(4)
    if (lane == 0) kept->at[here] = pos;
    if (s == 0) kept->ctx[side][here] = my_ctx;
    __syncwarp();
    // sums over the warp by halving: threads k and 16 + k end with output k
    const auto halve = [&](auto size) {
        constexpr int n = decltype(size)::value;
        const bool up = lane & n;
        NW_ONCE
        for (int k = 0; k < n; k++) {
            const int give = up ? z[k] : z[k + n], hold = up ? z[k + n] : z[k];
            z[k] = hold + __shfl_xor_sync(NF_ALL, give, n);
        }
    };
    halve(std::integral_constant<int, 8>()); halve(std::integral_constant<int, 4>()); halve(std::integral_constant<int, 2>()); halve(std::integral_constant<int, 1>());
    z[0] += __shfl_xor_sync(NF_ALL, z[0], 16);
    W_SUB(5)
    // The float tail, a thread a unit, every sum in rn::finish's order.
    const float* t = net.tail + bucket * rn::TAIL;
    const float *w2 = t + rn::H1, *b2 = w2 + rn::H1 * rn::H2, *w3 = b2 + rn::H2, *b3 = w3 + rn::H2;
    const float bias1 = __ldg(t + (lane & 15)), weight3 = __ldg(w3 + lane), bias3 = __ldg(b3);
    float z2 = __ldg(b2 + lane), m[15];
    for (int k = 0; k < 15; k++) m[k] = __ldg(w2 + k * rn::H2 + lane);
    const float inv = 1.0f / (float)(65025.0f / 512.0f * 64.0f);
    float c = (float)z[0] * inv + bias1;
    const float past = __shfl_sync(NF_ALL, c, 15);
    c = c < 0.0f ? 0.0f : c > 1.0f ? 1.0f : c;
    const float u = c * c;
    for (int k = 0; k < 15; k++) z2 += m[k] * __shfl_sync(NF_ALL, u, k);  // the sixteenth goes straight to the result
    c = z2 < 0.0f ? 0.0f : z2 > 1.0f ? 1.0f : z2;
    float u3 = weight3 * (c * c);
    for (int o = 16; o; o >>= 1) u3 += __shfl_xor_sync(NF_ALL, u3, o);
    float top = bias3 + u3;
    top += past;
    const double y = (net.out_scale[bucket] + (double)top) * 400.0;
    double r = y < 0 ? -floor(-y + 0.5) : floor(y + 0.5);
    if (r > 20000) r = 20000;
    if (r < -20000) r = -20000;
    W_SUB(6)
    return (int)r / 2;
}
}  // namespace nf
