// The net for a warp that has a game to itself (port/rd_warp.h), with the scores of net_fast.h. There a warp waits for one load after another
// while others work; here nobody else hides a wait, so what can be loaded together is, and the code is kept short.
//   - the positions of the kept accumulators stand in shared memory (Kept), one a ply, both sides together
//   - accumulators are sums of rows without bias and shift, 16 bits a value with SUM_UP added, so that rows are added in place
//   - two rows a wait; the non-zero inputs of both sides in one list; the last layer's weights all at once
// For nets that net_cheap.h takes; with -DNW_ANY=1 also for other shapes, by evaluate_any. Include net_fast.h and net_cheap.h first.
#pragma once

namespace nf {
#ifndef NW_SLOTS
#define NW_SLOTS 8                       // plies kept, a power of two, at most 16
#endif
#ifndef NW_FAR
#define NW_FAR 0        // (4: 10% fewer rows and yet 1.3% slower on a GTX 1080 Ti) a side's accumulators kept by king block besides those by ply, 0 or a power of two: a king that goes from block to block, or a new
#endif                  // search, then starts from an old position of that block and not from nothing. They stay from move to move and from game to game.
#ifndef NW_FAR_FROM
#define NW_FAR_FROM 10  // looked at only when the nearest by ply is at least so many rows away
#endif
#define NW_SIDE (rn::H / 8)  // int4s of one side's accumulator
#define NW_STRIDE ((NW_SLOTS + NW_FAR) * 2 * NW_SIDE + NW_FAR * 2 * 3)   // int4s a game: accumulators by ply, by block, and what the latter are of (Far)
#define NW_LIST 1024
constexpr u32 SUM_UP = 0x2000;           // 32 rows of -128..127 stay within
#ifndef NW_FOLD
#define NW_FOLD 1       // files e to h are turned onto d to a
#endif
#ifndef NW_ANY
#define NW_ANY 0  // 1: also nets of other shapes (evaluate_any): the first small layer up to 32 wide, a linear output, rows of 10 or 16 bits
#endif
#ifdef NW_COUNT
static struct NwCount { unsigned long long sides[2] = {}, rows[2] = {}, waits = 0, by[32] = {};
    ~NwCount() { const double n = sides[0] + sides[1]; fprintf(stderr, "ROWS a side: %.2f, waits %.2f; from nothing %.1f%% of the sides with %.1f rows, else %.2f; share of sides by rows:", (rows[0] + rows[1]) / n, waits / n, 100 * sides[1] / n, (double)rows[1] / sides[1], (double)rows[0] / sides[0]);
        for (int i = 0; i < 32; i++) fprintf(stderr, " %d:%.1f", i, 100 * by[i] / n); fprintf(stderr, "\n"); } } nw_count;
#endif
#ifndef NW_CLIP
#define NW_CLIP 14  // bits: 1, all biases asked for at once (no gain); 2, the card's own conversion with saturation (+0.6% where the net limits);
#endif              // 4, both halves of a word get their bias in one addition; 8, the products that are not zero counted four at a time
#ifdef NW_GEN
#define NW_EARLY_SUMS (shape::FIRST <= 16 ? 16 : 32)
#else
#define NW_EARLY_SUMS (NW_ANY ? 32 : 16)
#endif
struct alignas(16) Kept { Planes at[NW_SLOTS]; u32 ctx[2][NW_SLOTS]; int early[NW_EARLY_SUMS]; };  // ctx ~0: none
struct alignas(16) Far { Planes at; u32 tag, pad[3]; };  // tag: king block and mirror, and which net's it is (Net::serial); 0 none
#ifdef GPU_EMU
static u8 nw_layouts[8][760];
#else
__constant__ u8 nw_layouts[8][760];  // the king layouts of the nets in use (ng::Layout): 208 bytes `side`, 40 `count`, 512 `block`; Net::skip has the number
#endif

#ifdef NW_GEN
template <class UP>
static Net make_card(ng::HostNet& s, UP up);  // net_card.h
#else
static_assert(rn::H == 1536, "the kernels here are for 1,536 neurons; others: cuda/netcard.py");
#endif
template <class UP>
static Net make_warp(ng::HostNet& s, UP up) {
#ifdef NW_GEN
    const bool any = false;
#else
    const bool any = !cheap_fits(s);
#endif
    if (any && !NW_ANY) { fprintf(stderr, "this program is built for nets like the shipped one (net_warp.h); others need -DNW_ANY=1\n"); exit(1); }
    static std::vector<std::vector<u8>> known;
    std::vector<u8> mine((const u8*)s.lay.side, (const u8*)s.lay.side + 208);
    mine.insert(mine.end(), (const u8*)s.lay.count, (const u8*)s.lay.count + 40);
    mine.insert(mine.end(), (const u8*)s.lay.block, (const u8*)s.lay.block + 512);
    size_t which = 0;
    while (which < known.size() && known[which] != mine) which++;
    if (which == known.size()) {
        if (which == 8) { fprintf(stderr, "more than 8 king layouts in one run\n"); exit(1); }
        known.push_back(mine);
#ifdef GPU_EMU
        memcpy(nw_layouts[which], mine.data(), 760);
#else
        cudaMemcpyToSymbol(nw_layouts, mine.data(), 760, which * 760);
#endif
    }
#ifdef NW_GEN
    { static int nets = 0; Net n = make_card(s, up); n.table = (int)which; n.serial = ++nets & 0x3fff; return n; }
#endif
    if (any) { Net n = make_any(s, up); n.table = (int)which; n.any = 1; return n; }
    int most = 0;
    for (int16_t b : s.ft_b) most = std::max(most, std::abs((int)b));
    if ((NW_CLIP & 4) && (s.shift > 2 || most + (32 * 128 << s.shift) >= 32768)) { fprintf(stderr, "this net's biases need a program built with -DNW_CLIP=10\n"); exit(1); }
    for (size_t j = 0; j + 1 < s.ft_b.size(); j += 2) {  // two neighbours share a word
        // SUM_UP is taken off again. NW_CLIP & 4: and 0x8000 added, so that a sum is never negative; then the lower half always carries into the upper one if its
        // bias is negative and never if not, whatever is added to it, and one plain addition does both halves.
        const int up = (NW_CLIP & 4 ? 0x8000 : 0) - (int)(SUM_UP << s.shift), low = s.ft_b[j] + up;
        s.ft_b[j] = (int16_t)low; s.ft_b[j + 1] = (int16_t)(s.ft_b[j + 1] + up - ((NW_CLIP & 4) && low < 0));
    }
    Net n = make_cheap(s, up);
    static int nets = 0;
    n.table = (int)which; n.any = 0; n.serial = ++nets & 0x3fff;
    return n;
}
__device__ inline int nw_clip(short v) {
#if (NW_CLIP & 2) && !defined(GPU_EMU)
    u32 r;
    asm("cvt.sat.u8.s16 %0, %1;" : "=r"(r) : "h"(v));
    return (int)r;
#else
    return clamp255(v);
#endif
}
__device__ inline u32 nw_context(const Planes& p, int persp, int layout) {
    const u64 occ = p.q0 | p.q1 | p.q2, mine = persp ? p.blk : occ & ~p.blk, opp = occ & ~mine;
    const u64 minor = p.q1 & ~p.q2, rook = p.q2 & ~(p.q0 | p.q1), queen = p.q0 & p.q2, king = p.q1 & p.q2;
    const u32 faced = 3 * POPC(minor & opp) + 5 * POPC(rook & opp) + 9 * POPC(queen & opp);
    const int s = CTZ(king & mine) ^ (persp ? 56 : 0);
    const int sel = nw_layouts[layout][((queen & opp) ? 104 : 0) + (faced < 103 ? faced : 103)] + nw_layouts[layout][208 + POPC(occ)];
    return nw_layouts[layout][248 + sel * 64 + s] | (NW_FOLD && (s & 7) >= 4 ? 256u : 0u);
}
#ifdef GPU_EMU
#define NW_ONCE
#else
#define NW_ONCE _Pragma("unroll")
#endif
// So many non-zero inputs on one side that the other's might not fit in the list: their sums first, a thread an output. Hardly ever.
#ifdef GPU_EMU
__device__ inline
#else
__device__ __noinline__
#endif
void nw_early(const int4* w1, const u32* list, u32 n, int* early, u32 lane, u32 outputs = 16) {
    __syncwarp();
    if (lane < outputs) {
        int sum = 0;
        for (u32 i = 0; i < n; i++) sum += (int)(list[i] & 255) * ((const short*)(w1 + (list[i] >> 8) * (outputs / 8)))[lane];
        early[lane] = sum;
    }
    __syncwarp();
}
#ifndef NW_GEN
// All 32 threads together; the engine's static eval in every thread. acc: NW_STRIDE int4s; list: NW_LIST words of shared memory.
__device__ inline int evaluate_warp(const Net& net, const Planes& pos, int stm, int ply, int4* acc, Kept* kept, u32* list, u32 lane W_SUB_PARAM) {
    const u64 occ = pos.q0 | pos.q1 | pos.q2;
    const int count = POPC(occ), bucket = min(count < 2 ? 0 : (count - 2) * rn::OUT / 32, rn::OUT - 1), here = ply & (NW_SLOTS - 1);
    // threads 0-15 look for White's nearest accumulator, 16-31 for Black's
    const int side = lane >> 4, s = lane & 15;
    const u32 my_ctx = nw_context(pos, side, net.table);
    u32 best = 0xff00;
    if (s < NW_SLOTS && kept->ctx[side][s] == my_ctx) {
        const u32 rows = rows_between(pos, kept->at[s]);
        if (rows < (u32)count) best = rows << 8 | s;
    }
    for (int off = 8; off; off >>= 1) best = min(best, __shfl_xor_sync(NF_ALL, best, off));
    W_SUB(0)
    const int4* w1 = net.w1 + bucket * 2 * 768 * 2;
    u32 listed = 0;
    bool split = false;
    for (int q = 0; q < 2; q++) {
        const u32 ctx = __shfl_sync(NF_ALL, my_ctx, q * 16), pick = __shfl_sync(NF_ALL, best, q * 16);
        const int slot = pick & 255;
        bool known = pick >> 8 != 255;
        Planes from = {0, 0, 0, 0};
        if (known) from = kept->at[slot];
        const int4 *src = acc + (slot * 2 + q) * 192 + lane, *bias = net.bias + lane;
#if NW_FAR
        const bool look = pick >> 8 >= NW_FAR_FROM;
        const u32 far_tag = 1u << 31 | (u32)net.serial << 16 | ctx;
        const int far_at = (int)((ctx ^ ctx >> 8 ^ (u32)net.serial) & (NW_FAR - 1)) + q * NW_FAR;
        Far* const far = (Far*)(acc + (NW_SLOTS + NW_FAR) * 2 * 192) + far_at;
        if (look && far->tag == far_tag) {
            const Planes there = far->at;
            if (rows_between(pos, there) < min(pick >> 8, (u32)count)) { known = true; from = there; src = acc + (NW_SLOTS * 2 + far_at) * 192 + lane; }
        }
#endif
        u32 a[3][8];
        if (known)
            for (int r = 0; r < 3; r++) {
                const int4 x = src[r * 64], y = src[r * 64 + 32];
                a[r][0] = x.x; a[r][1] = x.y; a[r][2] = x.z; a[r][3] = x.w; a[r][4] = y.x; a[r][5] = y.y; a[r][6] = y.z; a[r][7] = y.w;
            }
        else for (int r = 0; r < 3; r++) for (int w = 0; w < 8; w++) a[r][w] = SUM_UP * 0x10001u;
        const u64 d = changed(pos, from);
        u64 add = d & occ, sub = d & (from.q0 | from.q1 | from.q2);
        const u32 off = (128u * POPC(add) + 127u * POPC(sub)) * 0x10001u;
#ifdef NW_COUNT  // the stand-in counts the rows a side of an evaluation needs
        if (!lane) { const int n = POPC(add) + POPC(sub); nw_count.sides[!known]++; nw_count.rows[!known] += n; nw_count.waits += (n + 1) / 2; nw_count.by[min(n, 31)]++; }
#endif
        const u32 base = (ctx & 255) * 768, flip = (q ? 56 : 0) ^ (ctx & 256 ? 7 : 0);
        W_SUB(1)
        while (add | sub) {  // two rows at a time; an odd one left over is paired with none
            const int4* row[2];
            u32 sign[2];
            bool two = false;
            for (int i = 0; i < 2; i++) {
                const bool plus = add != 0;
                if (i) two = (add | sub) != 0;
                const u64 b = plus ? add : sub;
                const int sq = (b ? CTZ(b) : 0);
                if (plus) add &= add - 1; else sub &= sub - 1;
                const u64 p0 = plus ? pos.q0 : from.q0, p1 = plus ? pos.q1 : from.q1, p2 = plus ? pos.q2 : from.q2, pb = plus ? pos.blk : from.blk;
                const u32 kind = ((u32)(p0 >> sq) & 1) + 2 * ((u32)(p1 >> sq) & 1) + 4 * ((u32)(p2 >> sq) & 1) - 1;
                row[i] = net.ft + (base + (((u32)(pb >> sq) & 1) == (u32)q ? 0 : 384) + kind * 64 + (sq ^ flip)) * 96 + lane;
                sign[i] = plus ? 0x80808080u : 0x7f7f7f7fu;
            }
            if (!two) row[1] = row[0];
            const int4 x0 = __ldg(row[0]), x1 = __ldg(row[0] + 32), x2 = __ldg(row[0] + 64), y0 = __ldg(row[1]), y1 = __ldg(row[1] + 32), y2 = __ldg(row[1] + 64);
            const u32 w0[3][4] = {{(u32)x0.x, (u32)x0.y, (u32)x0.z, (u32)x0.w}, {(u32)x1.x, (u32)x1.y, (u32)x1.z, (u32)x1.w}, {(u32)x2.x, (u32)x2.y, (u32)x2.z, (u32)x2.w}};
            const u32 w1[3][4] = {{(u32)y0.x, (u32)y0.y, (u32)y0.z, (u32)y0.w}, {(u32)y1.x, (u32)y1.y, (u32)y1.z, (u32)y1.w}, {(u32)y2.x, (u32)y2.y, (u32)y2.z, (u32)y2.w}};
            const u32 take = two ? 0x00ff00ffu : 0;
            for (int r = 0; r < 3; r++) for (int j = 0; j < 4; j++) {
                const u32 u = w0[r][j] ^ sign[0], v = w1[r][j] ^ sign[1];
                a[r][2 * j] += (u & 0x00ff00ffu) + (v & take);
                a[r][2 * j + 1] += (u >> 8 & 0x00ff00ffu) + (v >> 8 & take);
            }
        }
        W_SUB(2)
        int4* dst = acc + (here * 2 + q) * 192 + lane;
        const u32 room = (0xffffu >> net.shift) * 0x10001u;
        const int p = q ^ stm;  // 0: the side to move
        u32 found = 0, xs[6];
#if NW_CLIP & 1  // all six at once
        int4 bi[6];
        for (int k = 0; k < 6; k++) bi[k] = __ldg(bias + k * 32);
#endif
        for (int r = 0; r < 3; r++) {
            for (int w = 0; w < 8; w++) a[r][w] -= off;
            dst[r * 64] = make_int4(a[r][0], a[r][1], a[r][2], a[r][3]);
            dst[r * 64 + 32] = make_int4(a[r][4], a[r][5], a[r][6], a[r][7]);
#if NW_FAR
            if (look) {
                int4* const also = acc + (NW_SLOTS * 2 + far_at) * 192 + lane;
                also[r * 64] = make_int4(a[r][0], a[r][1], a[r][2], a[r][3]);
                also[r * 64 + 32] = make_int4(a[r][4], a[r][5], a[r][6], a[r][7]);
            }
#endif
#if NW_CLIP & 1
            const int4 b0 = bi[2 * r], b1 = bi[2 * r + 1];
#else
            const int4 b0 = __ldg(bias + r * 64), b1 = __ldg(bias + r * 64 + 32);
#endif
            const u32 b[8] = {(u32)b0.x, (u32)b0.y, (u32)b0.z, (u32)b0.w, (u32)b1.x, (u32)b1.y, (u32)b1.z, (u32)b1.w};
            xs[2 * r] = xs[2 * r + 1] = 0;
            for (int w = 0; w < 4; w++) {
#if NW_CLIP & 4
                const u32 l2 = (a[r][w] << net.shift) + b[w] ^ 0x80008000u, m2 = (a[r][w + 4] << net.shift) + b[w + 4] ^ 0x80008000u;
#else
                const u32 l2 = add16((a[r][w] & room) << net.shift, b[w]), m2 = add16((a[r][w + 4] & room) << net.shift, b[w + 4]);
#endif
                for (int h = 0; h < 2; h++) {
                    const int l = nw_clip((short)(l2 >> (16 * h))), m = nw_clip((short)(m2 >> (16 * h)));
                    const u32 x = ((u32)(unsigned short)l * (unsigned short)m + 256) >> 9;
                    xs[2 * r + (w >> 1)] |= x << (8 * ((w & 1) * 2 + h));
                    if (!(NW_CLIP & 8)) found += x != 0;
                }
            }
            if (NW_CLIP & 8) found += __popc((xs[2 * r] + 0x7f7f7f7fu & 0x80808080u) | (xs[2 * r + 1] + 0x7f7f7f7fu & 0x80808080u) >> 1);  // a product is at most 127
        }
        W_SUB(28)
        // the non-zero pairs, behind those of the other side
        u32 at = found;
        for (int o = 1; o < 32; o <<= 1) {
            const u32 y = __shfl_up_sync(NF_ALL, at, o);
            if (lane >= (u32)o) at += y;
        }
        const u32 total = __shfl_sync(NF_ALL, at, 31);
        at += listed - found;
        for (int r = 0; r < 3; r++)  // (going over a bit mask of them instead cost 10%)
            for (int t = 0; t < 8; t++) {
                const u32 x = (xs[2 * r + (t >> 2)] >> (8 * (t & 3))) & 255;
                if (x) list[at++] = (((p * 3 + r) * 32 + lane) * 8 + t) << 8 | x;
            }
        listed += total;
        __syncwarp();
#if NW_FAR
        if (look && lane == 0) { far->at = pos; far->tag = far_tag; }  // all have read it: they met in between
#endif
        W_SUB(3)
        if (!q && listed > NW_LIST - 768) { nw_early(w1, list, listed, kept->early, lane); listed = 0; split = true; }
    }
    int z[16];
    for (int k = 0; k < 16; k++) z[k] = 0;
    for (u32 i = lane; i < (listed + 31 & ~31u); i += 64) {  // two inputs a wait
        const u32 e0 = i < listed ? list[i] : 0, e1 = i + 32 < listed ? list[i + 32] : 0;
        const int4 *c0 = w1 + (e0 >> 8) * 2, *c1 = w1 + (e1 >> 8) * 2;
        const int4 y[4] = {__ldg(c0), __ldg(c0 + 1), __ldg(c1), __ldg(c1 + 1)};
        for (int g = 0; g < 4; g++) {
            const short x = g < 2 ? e0 & 255 : e1 & 255;
            int* o = z + 8 * (g & 1);
            o[0] += x * (short)y[g].x; o[1] += x * (short)(y[g].x >> 16);
            o[2] += x * (short)y[g].y; o[3] += x * (short)(y[g].y >> 16);
            o[4] += x * (short)y[g].z; o[5] += x * (short)(y[g].z >> 16);
            o[6] += x * (short)y[g].w; o[7] += x * (short)(y[g].w >> 16);
        }
    }
    __syncwarp();
    W_SUB(4)
    if (lane == 0) kept->at[here] = pos;
    if (s == 0) kept->ctx[side][here] = my_ctx;
    __syncwarp();
    // Sums over the warp by halving: threads k and 16 + k end with output k.
#define NF_HALVE(n)                                                                      \
    {                                                                                    \
        const bool up = lane & (n);                                                      \
        for (int k = 0; k < (n); k++) {                                                  \
            int give = up ? z[k] : z[k + (n)], hold = up ? z[k + (n)] : z[k];            \
            z[k] = hold + __shfl_xor_sync(NF_ALL, give, (n));                            \
        }                                                                                \
    }
    NF_HALVE(8) NF_HALVE(4) NF_HALVE(2) NF_HALVE(1)
#undef NF_HALVE
    z[0] += __shfl_xor_sync(NF_ALL, z[0], 16);
    if (split) z[0] += kept->early[lane & 15];
    W_SUB(5)
    // The float tail, a thread a unit, every sum in rn::finish's order; its weights are all asked for before the first is used.
    const float* t = net.tail + bucket * rn::TAIL;
    const float *w2 = t + rn::H1, *b2 = w2 + rn::H1 * rn::H2, *w3 = b2 + rn::H2, *b3 = w3 + rn::H2;
    const float bias1 = __ldg(t + (lane & 15)), weight3 = __ldg(w3 + lane), bias3 = __ldg(b3);
    float z2 = __ldg(b2 + lane), m[15];
    for (int k = 0; k < 15; k++) m[k] = __ldg(w2 + k * rn::H2 + lane);
    const float inv = 1.0f / (float)(65025.0f / 512.0f * 64.0f);
    float c = (float)z[0] * inv + bias1;
    const float straight = __shfl_sync(NF_ALL, c, 15);
    c = c < 0.0f ? 0.0f : c > 1.0f ? 1.0f : c;
    const float u = c * c;
    for (int k = 0; k < 15; k++) z2 += m[k] * __shfl_sync(NF_ALL, u, k);  // the sixteenth goes straight to the result
    c = z2 < 0.0f ? 0.0f : z2 > 1.0f ? 1.0f : z2;
    float u3 = weight3 * (c * c);
    for (int o = 16; o; o >>= 1) u3 += __shfl_xor_sync(NF_ALL, u3, o);
    float top = bias3 + u3;
    top += straight;
    const double y = (net.out_scale[bucket] + (double)top) * 400.0;
    double r = y < 0 ? -floor(-y + 0.5) : floor(y + 0.5);
    if (r > 20000) r = 20000;
    if (r < -20000) r = -20000;
    W_SUB(6)
    return (int)r / 2;
}
#endif
#if NW_ANY
// The same for a net of any shape that make_any takes, with net_fast.h's arithmetic (accumulators with bias and shift, 16 bits that may wrap) and its scores.
__device__ inline int evaluate_any(const Net& net, const Planes& pos, int stm, int ply, int4* acc, Kept* kept, u32* list, u32 lane) {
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
    const int4* w1 = net.w1 + bucket * 2 * 768 * 4;
    u32 listed = 0;
    bool split = false;
    int lin = 0;
    for (int q = 0; q < 2; q++) {
        const u32 ctx = __shfl_sync(NF_ALL, my_ctx, q * 16), pick = __shfl_sync(NF_ALL, best, q * 16);
        const int slot = pick & 255;
        const bool known = pick >> 8 != 255;
        Planes from = {0, 0, 0, 0};
        if (known) from = kept->at[slot];
        const int4* src = known ? acc + (slot * 2 + q) * 192 : net.bias;
        const u64 d = changed(pos, from);
        u64 add = d & occ, sub = d & (from.q0 | from.q1 | from.q2);
        const int offset = net.wide == 1 ? 0 : net.wide == 2 ? -(512 * POPC(add) + 511 * POPC(sub)) : -((128 * POPC(add) + 127 * POPC(sub)) << net.shift);
        u32 v[3][8];
        for (int r = 0; r < 3; r++) for (int w = 0; w < 8; w++) v[r][w] = 0;
        const u32 base = (ctx & 255) * 768, flip = (q ? 56 : 0) ^ (ctx & 256 ? 7 : 0);
        while (add | sub) {
            const bool plus = add != 0;
            const u64 b = plus ? add : sub;
            const int sq = CTZ(b);
            if (plus) add &= add - 1; else sub &= sub - 1;
            const Planes& p = plus ? pos : from;
            const u32 kind = ((u32)(p.q0 >> sq) & 1) + 2 * ((u32)(p.q1 >> sq) & 1) + 4 * ((u32)(p.q2 >> sq) & 1) - 1;
            const u32 f = base + (((u32)(p.blk >> sq) & 1) == (u32)q ? 0 : 384) + kind * 64 + (sq ^ flip);
            if (net.wide == 1) {  // 16 bits a weight
                for (int r = 0; r < 6; r++) {
                    const int4 x = __ldg(net.ft + f * 192 + r * 32 + lane);
                    const u32 word[4] = {(u32)x.x, (u32)x.y, (u32)x.z, (u32)x.w};
                    for (int j = 0; j < 4; j++) { u32& to = v[r >> 1][4 * (r & 1) + j]; to = plus ? add16(to, word[j]) : sub16(to, word[j]); }
                }
                continue;
            }
            const bool ten = net.wide == 2;  // else 8 bits
            const int4* row = net.ft + f * (ten ? 128 : 96) + lane;
            const u32 turn = ten ? (plus ? 0u : ~0u) : plus ? 0x80808080u : 0x7f7f7f7fu;
            u32 high[3] = {0, 0, 0};
            if (ten) { const int4 hi = __ldg(row + 96); high[0] = (u32)hi.x ^ turn; high[1] = (u32)hi.y ^ turn; high[2] = (u32)hi.z ^ turn; }
            for (int r = 0; r < 3; r++) {
                const int4 x = __ldg(row + r * 32);
                const u32 word[4] = {(u32)x.x ^ turn, (u32)x.y ^ turn, (u32)x.z ^ turn, (u32)x.w ^ turn};
                for (int j = 0; j < 4; j++) {
                    const u32 two = ten ? (high[r] >> (2 * j)) & 0x03030303u : 0;
                    v[r][2 * j] += (word[j] & 0x00ff00ffu) + ((two & 0x00ff00ffu) << 8);
                    v[r][2 * j + 1] += ((word[j] >> 8) & 0x00ff00ffu) + (two & 0xff00ff00u);
                }
            }
        }
        int4* dst = acc + (here * 2 + q) * 192 + lane;
        const int p = q ^ stm;  // 0: the side to move
        const u32 off2 = (offset & 0xffff) * 0x10001u;
        u32 xs[6], found = 0;
        for (int r = 0; r < 3; r++) {
            const int4 a0 = src[r * 64 + lane], a1 = src[r * 64 + 32 + lane];
            const int4* ow = net.out_w + ((bucket * 2 + p) * 3 + r) * 64 + lane;
            const int4 o0 = __ldg(ow), o1 = __ldg(ow + 32);
            u32 a[8] = {(u32)a0.x, (u32)a0.y, (u32)a0.z, (u32)a0.w, (u32)a1.x, (u32)a1.y, (u32)a1.z, (u32)a1.w};
            const int o[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
            for (int w = 0; w < 8; w++) a[w] = add16(add16(a[w], off2), v[r][w] << net.shift);
            dst[r * 64] = make_int4(a[0], a[1], a[2], a[3]);
            dst[r * 64 + 32] = make_int4(a[4], a[5], a[6], a[7]);
            xs[2 * r] = xs[2 * r + 1] = 0;
            for (int w = 0; w < 4; w++) for (int h = 0; h < 2; h++) {
                const int l = clamp255((short)(a[w] >> (16 * h))), m = clamp255((short)(a[w + 4] >> (16 * h)));
                lin += l * (short)(o[w] >> (16 * h)) * l + m * (short)(o[w + 4] >> (16 * h)) * m;
                const u32 x = (u32)(l * m + 256) >> 9;
                xs[2 * r + (w >> 1)] |= x << (8 * ((w & 1) * 2 + h));
                found += x != 0;
            }
        }
        u32 at = found;
        for (int o = 1; o < 32; o <<= 1) { const u32 y = __shfl_up_sync(NF_ALL, at, o); if (lane >= (u32)o) at += y; }
        const u32 total = __shfl_sync(NF_ALL, at, 31);
        at += listed - found;
        for (int r = 0; r < 3; r++) for (int t = 0; t < 8; t++) {
            const u32 x = (xs[2 * r + (t >> 2)] >> (8 * (t & 3))) & 255;
            if (x) list[at++] = (((p * 3 + r) * 32 + lane) * 8 + t) << 8 | x;
        }
        listed += total;
        __syncwarp();
        if (!q && listed > NW_LIST - 768) { nw_early(w1, list, listed, kept->early, lane, 32); listed = 0; split = true; }
    }
    int z[32];
    for (int k = 0; k < 32; k++) z[k] = 0;
    for (u32 i = lane; i < listed; i += 32) {
        const int x = list[i] & 255;
        const int4* w = w1 + (list[i] >> 8) * 4;
        for (int g = 0; g < 4; g++) {
            const int4 y = __ldg(w + g);
            int* o = z + 8 * g;
            o[0] += x * (short)y.x; o[1] += x * (short)(y.x >> 16); o[2] += x * (short)y.y; o[3] += x * (short)(y.y >> 16);
            o[4] += x * (short)y.z; o[5] += x * (short)(y.z >> 16); o[6] += x * (short)y.w; o[7] += x * (short)(y.w >> 16);
        }
    }
    __syncwarp();
    if (lane == 0) kept->at[here] = pos;
    if (s == 0) kept->ctx[side][here] = my_ctx;
    __syncwarp();
    for (int n = 16; n; n >>= 1) {
        const bool up = lane & n;
        for (int k = 0; k < n; k++) { const int give = up ? z[k] : z[k + n], hold = up ? z[k + n] : z[k]; z[k] = hold + __shfl_xor_sync(NF_ALL, give, n); }
    }
    if (split) z[0] += kept->early[lane];
    int low = lin & 0xffff, high = lin >> 16;
    for (int off = 16; off; off >>= 1) { low += __shfl_xor_sync(NF_ALL, low, off); high += __shfl_xor_sync(NF_ALL, high, off); }
    const float* t = net.tail + bucket * rn::TAIL;
    const float *w2 = t + rn::H1, *b2 = w2 + rn::H1 * rn::H2, *w3 = b2 + rn::H2, *b3 = w3 + rn::H2;
    const float inv = 1.0f / (float)(65025.0f / 512.0f * 64.0f);
    float c = (float)z[0] * inv + __ldg(t + lane);
    const float straight = __shfl_sync(NF_ALL, c, net.skip & 31);
    c = c < 0.0f ? 0.0f : c > 1.0f ? 1.0f : c;
    const float u = c * c;
    float z2 = __ldg(b2 + lane);
    for (int k = 0; k < rn::H1; k++) {
        const float uk = __shfl_sync(NF_ALL, u, k);
        if (uk != 0.0f) z2 += __ldg(w2 + k * rn::H2 + lane) * uk;
    }
    c = z2 < 0.0f ? 0.0f : z2 > 1.0f ? 1.0f : z2;
    float u3 = __ldg(w3 + lane) * (c * c);
    for (int off = 16; off; off >>= 1) u3 += __shfl_xor_sync(NF_ALL, u3, off);
    float top = __ldg(b3) + u3;
    if (net.skip >= 0) top += straight;
    const long long all = ((long long)high << 16) + low;
    const double l = ((double)(all / 255) * net.out_scale[bucket] + (double)net.out_b[bucket]) / (double)(255 * 64), y = (l + (double)top) * 400.0;
    double r = y < 0 ? -floor(-y + 0.5) : floor(y + 0.5);
    if (r > 20000) r = 20000;
    if (r < -20000) r = -20000;
    return (int)r / 2;
}
#endif
}  // namespace nf
#ifdef NW_GEN
#include "net_card.h"  // the same for the shape in net_shape.h
#endif
