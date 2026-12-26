// The net for a warp that has a game to itself (port/rd_warp.h), with the scores of net_fast.h. There a warp waits for one load after another
// while others work; here nobody else hides a wait, so what can be loaded together is, and the code is kept short.
//   - the positions of the kept accumulators stand in shared memory (Kept), one a ply, both sides together
//   - accumulators are sums of rows without bias and shift, 16 bits a value with SUM_UP added, so that rows are added in place
//   - two rows a wait; the non-zero inputs of both sides in one list; the last layer's weights all at once
// For nets that net_cheap.h takes. Include net_fast.h and net_cheap.h first.
#pragma once

namespace nf {
#ifndef NW_SLOTS
#define NW_SLOTS 8                       // plies kept, a power of two, at most 16
#endif
#if NF_CHEAP & 4  // packed: three sums a word, 11, 11 and 10 bits; an accumulator that does not fit is not kept (net_cheap.h)
#define NW_SIDE 128
#else
#define NW_SIDE 192
#endif
#define NW_STRIDE (NW_SLOTS * 2 * NW_SIDE)  // int4s a game
#define NW_LIST 1024
constexpr u32 SUM_UP = 0x2000;           // 32 rows of -128..127 stay within
struct Kept { Planes at[NW_SLOTS]; u32 ctx[2][NW_SLOTS]; int early[16]; };  // ctx ~0: none
#ifdef GPU_EMU
static u8 nw_layouts[8][760];
#else
__constant__ u8 nw_layouts[8][760];  // the king layouts of the nets in use (ng::Layout): 208 bytes `side`, 40 `count`, 512 `block`; Net::skip has the number
#endif

template <class UP>
static Net make_warp(ng::HostNet& s, UP up) {
    if (!cheap_fits(s)) { fprintf(stderr, "this program is built for nets like the shipped one (net_warp.h)\n"); exit(1); }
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
    for (int16_t& b : s.ft_b) b = (int16_t)(b - (int)(SUM_UP << s.shift));  // takes SUM_UP off again
    Net n = make_cheap(s, up);
    n.skip = (int)which;  // make_cheap takes only nets whose neuron 15 goes straight to the result, so this place is free
    return n;
}
#ifndef NW_CLIP
#define NW_CLIP 2  // bits: 1, all biases asked for at once (no gain); 2, the card's own conversion with saturation (+0.6% where the net limits)
#endif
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
    return nw_layouts[layout][248 + sel * 64 + s] | ((s & 7) >= 4 ? 256u : 0u);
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
void nw_early(const int4* w1, const u32* list, u32 n, int* early, u32 lane) {
    __syncwarp();
    if (lane < 16) {
        int sum = 0;
        for (u32 i = 0; i < n; i++) sum += (int)(list[i] & 255) * ((const short*)(w1 + (list[i] >> 8) * 2))[lane];
        early[lane] = sum;
    }
    __syncwarp();
}
// All 32 threads together; the engine's static eval in every thread. acc: NW_STRIDE int4s; list: NW_LIST words of shared memory.
__device__ inline int evaluate_warp(const Net& net, const Planes& pos, int stm, int ply, int4* acc, Kept* kept, u32* list, u32 lane W_SUB_PARAM) {
    const u64 occ = pos.q0 | pos.q1 | pos.q2;
    const int count = POPC(occ), bucket = min(count < 2 ? 0 : (count - 2) * rn::OUT / 32, rn::OUT - 1), here = ply & (NW_SLOTS - 1);
    // threads 0-15 look for White's nearest accumulator, 16-31 for Black's
    const int side = lane >> 4, s = lane & 15;
    const u32 my_ctx = nw_context(pos, side, net.skip);
    u32 best = 0xff00;
    if (s < NW_SLOTS && kept->ctx[side][s] == my_ctx) {
        const u32 rows = rows_between(pos, kept->at[s]);
        if (rows < (u32)count) best = rows << 8 | s;
    }
    for (int off = 8; off; off >>= 1) best = min(best, __shfl_xor_sync(NF_ALL, best, off));
    W_SUB(0)
    const int4* w1 = net.w1 + bucket * 2 * 768 * 2;
    u32 listed = 0;
    bool split = false, fits[2] = {true, true};
    for (int q = 0; q < 2; q++) {
        const u32 ctx = __shfl_sync(NF_ALL, my_ctx, q * 16), pick = __shfl_sync(NF_ALL, best, q * 16);
        const int slot = pick & 255;
        const bool known = pick >> 8 != 255;
        Planes from = {0, 0, 0, 0};
        if (known) from = kept->at[slot];
        const int4 *src = acc + (slot * 2 + q) * NW_SIDE + lane, *bias = net.bias + lane;
        u32 a[3][8];
#if NF_CHEAP & 4
        if (known) {  // sums with 1,024, 1,024 and 512 added
            const int4 x0 = src[0], x1 = src[32], x2 = src[64], x3 = src[96];
            const u32 lo[8] = {(u32)x0.x, (u32)x0.y, (u32)x0.z, (u32)x0.w, (u32)x1.x, (u32)x1.y, (u32)x1.z, (u32)x1.w};
            const u32 hi[8] = {(u32)x2.x, (u32)x2.y, (u32)x2.z, (u32)x2.w, (u32)x3.x, (u32)x3.y, (u32)x3.z, (u32)x3.w};
            for (int w = 0; w < 8; w++) {
                a[0][w] = ((lo[w] & 0x7ffu) | (hi[w] & 0x7ffu) << 16) + (SUM_UP - 1024) * 0x10001u;
                a[1][w] = ((lo[w] >> 11 & 0x7ffu) | (hi[w] << 5 & 0x7ff0000u)) + (SUM_UP - 1024) * 0x10001u;
                a[2][w] = (lo[w] >> 22 | (hi[w] >> 6 & 0x3ff0000u)) + (SUM_UP - 512) * 0x10001u;
            }
        }
#else
        if (known)
            for (int r = 0; r < 3; r++) {
                const int4 x = src[r * 64], y = src[r * 64 + 32];
                a[r][0] = x.x; a[r][1] = x.y; a[r][2] = x.z; a[r][3] = x.w; a[r][4] = y.x; a[r][5] = y.y; a[r][6] = y.z; a[r][7] = y.w;
            }
#endif
        else for (int r = 0; r < 3; r++) for (int w = 0; w < 8; w++) a[r][w] = SUM_UP * 0x10001u;
        const u64 d = changed(pos, from);
        u64 add = d & occ, sub = d & (from.q0 | from.q1 | from.q2);
        const u32 off = (128u * POPC(add) + 127u * POPC(sub)) * 0x10001u;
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
        int4* dst = acc + (here * 2 + q) * NW_SIDE + lane;
        const u32 room = (0xffffu >> net.shift) * 0x10001u;
        const int p = q ^ stm;  // 0: the side to move
        u32 found = 0, xs[6];
#if NF_CHEAP & 4
        {
            u32 lo[8], hi[8], over = 0;
            for (int w = 0; w < 8; w++) {
                for (int r = 0; r < 3; r++) a[r][w] -= off;
                const u32 x = a[0][w] - (SUM_UP - 1024) * 0x10001u, y = a[1][w] - (SUM_UP - 1024) * 0x10001u, z = a[2][w] - (SUM_UP - 512) * 0x10001u;  // a borrow shows as a value too large
                over |= ((x | y) & 0xf800f800u) | (z & 0xfc00fc00u);
                lo[w] = (x & 0xffffu) | (y & 0xffffu) << 11 | z << 22;
                hi[w] = x >> 16 | (y >> 16) << 11 | (z >> 16) << 22;
            }
            fits[q] = !__ballot_sync(NF_ALL, over != 0);
            if (fits[q]) {
                dst[0] = make_int4(lo[0], lo[1], lo[2], lo[3]); dst[32] = make_int4(lo[4], lo[5], lo[6], lo[7]);
                dst[64] = make_int4(hi[0], hi[1], hi[2], hi[3]); dst[96] = make_int4(hi[4], hi[5], hi[6], hi[7]);
            }
        }
#endif
#if NW_CLIP & 1  // all six at once
        int4 bi[6];
        for (int k = 0; k < 6; k++) bi[k] = __ldg(bias + k * 32);
#endif
        for (int r = 0; r < 3; r++) {
#if !(NF_CHEAP & 4)
            for (int w = 0; w < 8; w++) a[r][w] -= off;
            dst[r * 64] = make_int4(a[r][0], a[r][1], a[r][2], a[r][3]);
            dst[r * 64 + 32] = make_int4(a[r][4], a[r][5], a[r][6], a[r][7]);
#endif
#if NW_CLIP & 1
            const int4 b0 = bi[2 * r], b1 = bi[2 * r + 1];
#else
            const int4 b0 = __ldg(bias + r * 64), b1 = __ldg(bias + r * 64 + 32);
#endif
            const u32 b[8] = {(u32)b0.x, (u32)b0.y, (u32)b0.z, (u32)b0.w, (u32)b1.x, (u32)b1.y, (u32)b1.z, (u32)b1.w};
            xs[2 * r] = xs[2 * r + 1] = 0;
            for (int w = 0; w < 4; w++) {
                const u32 l2 = add16((a[r][w] & room) << net.shift, b[w]), m2 = add16((a[r][w + 4] & room) << net.shift, b[w + 4]);
                for (int h = 0; h < 2; h++) {
                    const int l = nw_clip((short)(l2 >> (16 * h))), m = nw_clip((short)(m2 >> (16 * h)));
                    const u32 x = ((u32)(unsigned short)l * (unsigned short)m + 256) >> 9;
                    xs[2 * r + (w >> 1)] |= x << (8 * ((w & 1) * 2 + h));
                    found += x != 0;
                }
            }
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
    if (s == 0) kept->ctx[side][here] = fits[side] ? my_ctx : ~0u;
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
}  // namespace nf
