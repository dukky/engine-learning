// Rustduck's shipped net on a card, one warp per evaluation: finds the nearest accumulator the lane still
// holds, applies the row differences, and runs the output layers, all in one kernel. The result is
// rn::evaluate's, bit for bit. Nothing here depends on the search: a caller gives a position as four bit
// planes (kind + 1 of each square in q0..q2, Black's pieces in blk), the side to move and the ply.
//
// What makes it fast (GTX 1080 Ti):
// - The first head layer has 1,536 inputs, of which about 100 are not zero. They are collected in shared
//   memory, spread evenly over the warp, and only their weights are read.
// - Rows are added two 16-bit halves at a time, as unsigned bytes with a known offset (no carries).
// - Accumulators are found by content (stored position and input block), a side at a time. Any earlier
//   position of the lane will do, so nothing is kept in step with the search, and nothing needs clearing.
// - Every load of a warp is one contiguous stretch.
#pragma once
#ifndef GPU_EMU
#include <cuda_runtime.h>
#endif
#include <algorithm>
#include <vector>
#include "../port/rd_net.h"
#ifdef NF_GENERAL
#include "netgen.h"
#endif

namespace nf {
#if defined(NF_CHEAP) && (NF_CHEAP & 2)  // net_cheap.h
#define NF_EXTRA 8
#define NF_FAR 6
#endif
#ifndef NF_MAIN
#define NF_MAIN 4   // accumulators a side by ply (power of two)
#endif
#ifndef NF_EXTRA
#define NF_EXTRA 2  // and for positions that needed many rows, oldest replaced
#endif
#define NF_SLOTS (NF_MAIN + NF_EXTRA)  // at most 16
#ifndef NF_FAR
#define NF_FAR 8    // rows from which a position goes to the extra slots
#endif
#ifndef NF_WARPS
#define NF_WARPS 4  // warps a block
#endif
#if defined(NF_CHEAP) && (NF_CHEAP & 4)
#define NF_SIDE 128
#else
#define NF_SIDE 192                         // int4s in one side's accumulator
#endif
#define NF_STRIDE (NF_SLOTS * 2 * NF_SIDE)  // int4s a lane

struct alignas(16) Planes { u64 q0, q1, q2, blk; };
struct alignas(16) Head {       // what a lane's accumulators hold; set all bytes to 0xff at the start
    Planes at[2][NF_SLOTS];
    u32 ctx[2][NF_SLOTS];
    u32 next[2], pad[2];
#ifdef NF_CHEAP
    u32 seen[8];  // by ply: the last position that had a child evaluated
#endif
};
struct Net {
    const int4* ft;    // [BLOCKS * 768][3][32]: 16 neurons a thread
    const int4* bias;  // [3][2][32]: 8 neurons a thread, then their partners
    const int4* out_w; // [OUT][2][3][2][32]
    const int4* w1;    // [OUT][2][768 pairs][4]: 32 16-bit weights a pair
    const float* tail;
    int shift;
    int out_b[rn::OUT];
    double out_scale[rn::OUT];
#ifdef NF_TEST  // cuda/nettest.h: where rows are read and accumulators written, to time the kernel's memory traffic
    u32 row_mask;
    long long acc_out, head_out;       // from the place read to the place written, in int4s and in Heads
    unsigned long long* sums;          // rows added, rows of full refreshes, inputs not zero (only evaluate<true>)
#endif
#ifdef NF_GENERAL
    const u8* side;    // ng::Layout's three tables
    const u8* count;
    const u8* block;
    int skip;          // neuron of the first small layer that is added to the result as it is; -1 none
    int wide;          // 1, rows of 16-bit weights: ft is then [rows][3][2][32], ordered as the bias. 2, the same weights in ten
                       // bits (the trainer clips at 505): ft is [rows][4][32], the low bytes of weight + 512 as in the 8-bit
                       // form, then the two bits above them, 48 a thread. A third less to fetch.
    int serial;        // net_warp.h: every net made in this run has its own
#ifdef NW_GEN
    const unsigned short* rel_pair;  // net_card.h
    const int4* rel;
    u32 none;          // the row of pieces that is nothing
#endif
    int table, any;    // net_warp.h: number of its layout in nw_layouts; 1: evaluate_any's form
#endif
};

// ---- host: the net's arrays in the kernel's order ----
// Neuron at round r, thread, word w (0-3 the first of a pair, 4-7 its partner), half h.
static inline int neuron(int r, int lane, int w, int h) { return (r * 32 + lane) * 8 + (w & 3) * 2 + h + (w >= 4 ? rn::HALF : 0); }

template <class UP>  // up(data, bytes) copies to the card and returns the address there
static Net make_net(const rn::Net& s, UP up) {
    Net n;
    n.shift = s.shift;
    for (int b = 0; b < rn::OUT; b++) { n.out_b[b] = s.out_b[b]; n.out_scale[b] = s.out_scale[b]; }
    const size_t rows = (size_t)rn::BLOCKS * 768;
    std::vector<int8_t> ft(rows * rn::H);
    std::vector<int> from(rn::H);  // byte in a row -> neuron
    for (int r = 0; r < 3; r++)
        for (int t = 0; t < 32; t++)
            for (int w = 0; w < 8; w++)
                for (int h = 0; h < 2; h++) from[(r * 32 + t) * 16 + (w / 2) * 4 + (w & 1) + 2 * h] = neuron(r, t, w, h);
    for (size_t f = 0; f < rows; f++)
        for (int i = 0; i < rn::H; i++) ft[f * rn::H + i] = s.ft[f * rn::H + from[i]];
    auto wide = [&](const int16_t* src, std::vector<int16_t>& out) {
        for (int r = 0; r < 3; r++)
            for (int half = 0; half < 2; half++)
                for (int t = 0; t < 32; t++)
                    for (int w = 0; w < 4; w++)
                        for (int h = 0; h < 2; h++) out.push_back(src[neuron(r, t, w + 4 * half, h)]);
    };
    std::vector<int16_t> bias, out_w, w1;
    wide(s.ft_b, bias);
    for (int i = 0; i < rn::OUT * 2; i++) {
        long sum = 0;  // a thread's share of the linear output must fit 32 bits: 255 * 255 * weights
        for (int k = 0; k < rn::H; k++) sum += abs((int)s.out_w[i * rn::H + k]);
        if (sum * 65025 >= 1ll << 31) { fprintf(stderr, "output weights too large for 32-bit sums\n"); exit(1); }
        wide(s.out_w + i * rn::H, out_w);
    }
    for (int b = 0; b < rn::OUT; b++)
        for (int j = 0; j < rn::H; j++)
            for (int k = 0; k < rn::H1; k++) w1.push_back(s.w1[(size_t)(b * rn::H1 + k) * rn::H + j]);
    n.ft = (const int4*)up(ft.data(), ft.size());
    n.bias = (const int4*)up(bias.data(), bias.size() * 2);
    n.out_w = (const int4*)up(out_w.data(), out_w.size() * 2);
    n.w1 = (const int4*)up(w1.data(), w1.size() * 2);
    n.tail = (const float*)up(s.tail, (size_t)rn::OUT * rn::TAIL * 4);
    return n;
}

#ifdef NF_GENERAL
#ifdef NF_CHEAP
template <class UP>
static Net make_cheap(ng::HostNet& s, UP up);
template <class UP>
static Net make_warp(ng::HostNet& s, UP up);
#endif
// A net of any layout in netgen.h. The rows are reordered in place of a second copy to save host memory.
template <class UP>
static Net make_any(ng::HostNet& s, UP up);
template <class UP>
static Net make_net(ng::HostNet& s, UP up) {
#ifdef NF_WARPNET
    return make_warp(s, up);
#elif defined(NF_CHEAP)
    return make_cheap(s, up);
#else
    return make_any(s, up);
#endif
}
template <class UP>
static Net make_any(ng::HostNet& s, UP up) {
    Net n;
    n.shift = s.shift;
    n.wide = s.wide;
    n.skip = s.skip_from;
    for (int b = 0; b < rn::OUT; b++) { n.out_b[b] = s.out_b[b]; n.out_scale[b] = s.out_scale[b]; }
    const size_t rows = (size_t)s.lay.blocks * 768;
    auto wide = [](const int16_t* src, int16_t* out) {
        for (int r = 0; r < 3; r++)
            for (int half = 0; half < 2; half++)
                for (int t = 0; t < 32; t++)
                    for (int w = 0; w < 4; w++)
                        for (int h = 0; h < 2; h++) *out++ = src[neuron(r, t, w + 4 * half, h)];
    };
    std::vector<int16_t> one(rn::H);
    if (s.wide && !getenv("RG_ROWS16") && std::all_of(s.rows16.begin(), s.rows16.end(), [](int16_t w) { return w >= -512 && w <= 511; })) {
        n.wide = 2;
        std::vector<u32> out(rows * 512, 0);
        for (size_t f = 0; f < rows; f++) {
            const int16_t* row = &s.rows16[f * rn::H];
            u32* to = &out[f * 512];
            for (int r = 0; r < 3; r++)
                for (int t = 0; t < 32; t++)
                    for (int w = 0; w < 8; w++)
                        for (int h = 0; h < 2; h++) {
                            const u32 v = (u32)(row[neuron(r, t, w, h)] + 512), at = (u32)((w & 1) + 2 * h);  // the byte of word w / 2
                            to[(r * 32 + t) * 4 + w / 2] |= (v & 255) << (8 * at);
                            to[(96 + t) * 4 + r] |= (v >> 8) << (8 * at + 2 * (w / 2));
                        }
        }
        n.ft = (const int4*)up(out.data(), out.size() * 4);
    } else if (s.wide) {
        for (size_t f = 0; f < rows; f++) {
            memcpy(one.data(), &s.rows16[f * rn::H], rn::H * 2);
            wide(one.data(), &s.rows16[f * rn::H]);
        }
        n.ft = (const int4*)up(s.rows16.data(), s.rows16.size() * 2);
    } else {
        std::vector<int8_t> row(rn::H);
        for (size_t f = 0; f < rows; f++) {
            memcpy(row.data(), &s.rows8[f * rn::H], rn::H);
            for (int r = 0; r < 3; r++)
                for (int t = 0; t < 32; t++)
                    for (int w = 0; w < 8; w++)
                        for (int h = 0; h < 2; h++) s.rows8[f * rn::H + (r * 32 + t) * 16 + (w / 2) * 4 + (w & 1) + 2 * h] = row[neuron(r, t, w, h)];
        }
        n.ft = (const int4*)up(s.rows8.data(), s.rows8.size());
    }
    std::vector<int16_t> bias(rn::H), out_w(rn::OUT * 2 * rn::H), w1;
    wide(s.ft_b.data(), bias.data());
    for (int i = 0; i < rn::OUT * 2; i++) {
        long sum = 0;
        for (int k = 0; k < rn::H; k++) sum += abs((int)s.out_w[i * rn::H + k]);
        if (sum * 65025 >= 1ll << 31) { fprintf(stderr, "output weights too large for 32-bit sums\n"); exit(1); }
        wide(&s.out_w[i * rn::H], &out_w[i * rn::H]);
    }
    for (int b = 0; b < rn::OUT; b++)
        for (int j = 0; j < rn::H; j++)
            for (int k = 0; k < rn::H1; k++) w1.push_back(s.w1[(size_t)(b * rn::H1 + k) * rn::H + j]);
    n.bias = (const int4*)up(bias.data(), bias.size() * 2);
    n.out_w = (const int4*)up(out_w.data(), out_w.size() * 2);
    n.w1 = (const int4*)up(w1.data(), w1.size() * 2);
    n.tail = (const float*)up(s.tail.data(), s.tail.size() * 4);
    n.side = (const u8*)up(s.lay.side, sizeof s.lay.side);
    n.count = (const u8*)up(s.lay.count, sizeof s.lay.count);
    n.block = (const u8*)up(s.lay.block, sizeof s.lay.block);
    return n;
}
#endif

// ---- card ----
#define NF_ALL 0xffffffffu
__device__ inline u32 add16(u32 a, u32 b) { return ((a & 0x7fff7fffu) + (b & 0x7fff7fffu)) ^ ((a ^ b) & 0x80008000u); }
__device__ inline u32 sub16(u32 a, u32 b) { return ((a | 0x80008000u) - (b & 0x7fff7fffu)) ^ ((a ^ ~b) & 0x80008000u); }
__device__ inline int clamp255(int v) { return min(max(v, 0), 255); }
__device__ inline u64 shfl64(u64 v, int from) {
    u32 lo = __shfl_sync(NF_ALL, (u32)v, from), hi = __shfl_sync(NF_ALL, (u32)(v >> 32), from);
    return (u64)hi << 32 | lo;
}
__device__ inline u32 context_of(const Net& net, const Planes& p, int persp) {
    u64 occ = p.q0 | p.q1 | p.q2, mine = persp ? p.blk : occ & ~p.blk, opp = occ & ~mine;
    u64 minor = p.q1 & ~p.q2, rook = p.q2 & ~(p.q0 | p.q1), queen = p.q0 & p.q2, king = p.q1 & p.q2;
    u32 faced = 3 * POPC(minor & opp) + 5 * POPC(rook & opp) + 9 * POPC(queen & opp);
#ifdef NF_GENERAL
    int s = CTZ(king & mine);
    if (persp) s ^= 56;
    const int sel = __ldg(net.side + ((queen & opp) ? 104 : 0) + (faced < 103 ? faced : 103)) + __ldg(net.count + POPC(occ));
    return __ldg(net.block + sel * 64 + s) | ((s & 7) >= 4 ? 256u : 0u);
#else
    return rn::context(persp, CTZ(king & mine), faced);
#endif
}
__device__ inline u64 changed(const Planes& a, const Planes& b) {
    return (a.q0 ^ b.q0) | (a.q1 ^ b.q1) | (a.q2 ^ b.q2) | (a.blk ^ b.blk);
}

// All 32 threads of a warp call this together. Returns the engine's static eval in thread 0.
// share: 768 words of shared memory for this warp.
#ifdef NF_TEST
template <bool COUNT = false>
#endif
__device__ inline int evaluate(const Net& net, const Planes& pos, int stm, int ply, int4* acc, Head* head,
                               u32* share, u32 lane) {
    const u64 occ = pos.q0 | pos.q1 | pos.q2;
    const int count = POPC(occ);
    int bucket = count < 2 ? 0 : (count - 2) * rn::OUT / 32;
    if (bucket > rn::OUT - 1) bucket = rn::OUT - 1;
    // The nearest accumulator of either side: threads 0-15 look at White's, 16-31 at Black's.
    u32 ctx[2] = {context_of(net, pos, 0), context_of(net, pos, 1)};
    u32 side = lane >> 4, s = lane & 15, best = 0xff00;
    Planes old = {0, 0, 0, 0};
    if (s < NF_SLOTS && head->ctx[side][s] == ctx[side]) {
        int4 a = *(const int4*)&head->at[side][s].q0, b = *(const int4*)&head->at[side][s].q2;
        old.q0 = (u64)(u32)a.y << 32 | (u32)a.x; old.q1 = (u64)(u32)a.w << 32 | (u32)a.z;
        old.q2 = (u64)(u32)b.y << 32 | (u32)b.x; old.blk = (u64)(u32)b.w << 32 | (u32)b.z;
        u64 d = changed(pos, old);
        u32 rows = POPC(d & occ) + POPC(d & (old.q0 | old.q1 | old.q2));
        if (rows < (u32)count) best = rows << 8 | s;
    }
    for (int off = 8; off; off >>= 1) best = min(best, __shfl_xor_sync(NF_ALL, best, off));

    int z[32];
    for (int k = 0; k < 32; k++) z[k] = 0;
    int lin = 0;
    for (int q = 0; q < 2; q++) {
        u32 pick = __shfl_sync(NF_ALL, best, q * 16);
        int slot = pick & 255, rows = pick >> 8;
        const int4* src = net.bias;
        Planes from = {0, 0, 0, 0};
        if (rows != 255) {
            src = acc + (slot * 2 + q) * NF_SIDE;
            int t = q * 16 + slot;
            from.q0 = shfl64(old.q0, t); from.q1 = shfl64(old.q1, t);
            from.q2 = shfl64(old.q2, t); from.blk = shfl64(old.blk, t);
        } else rows = count;
        u64 d = changed(pos, from), add = d & occ, sub = d & (from.q0 | from.q1 | from.q2);
        int offset = -((128 * POPC(add) + 127 * POPC(sub)) << net.shift);
#ifdef NF_GENERAL
        if (net.wide == 1) offset = 0;
        if (net.wide == 2) offset = -(512 * POPC(add) + 511 * POPC(sub));
#endif
        u32 v[3][8];
        for (int r = 0; r < 3; r++) for (int w = 0; w < 8; w++) v[r][w] = 0;
        const u32 base = (ctx[q] & 255) * 768, flip = (q ? 56 : 0) ^ (ctx[q] & 256 ? 7 : 0);
        while (add | sub) {
            const bool plus = add != 0;
            u64& b = plus ? add : sub;
            const Planes& p = plus ? pos : from;
            const u32 bias = plus ? 0x80808080u : 0x7f7f7f7fu;
            int sq = CTZ(b);
            b &= b - 1;
            u32 kind = ((u32)(p.q0 >> sq) & 1) + 2 * ((u32)(p.q1 >> sq) & 1) + 4 * ((u32)(p.q2 >> sq) & 1) - 1;
            u32 f = base + (((u32)(p.blk >> sq) & 1) == (u32)q ? 0 : 384) + kind * 64 + (sq ^ flip);
#ifdef NF_GENERAL
            if (net.wide == 2) {
                const int4* row = net.ft + f * 128 + lane;
                const u32 flip_all = plus ? 0u : ~0u;  // taking w away is adding 1023 - (w + 512)
                const int4 hi = __ldg(row + 96);
                const u32 high[3] = {(u32)hi.x ^ flip_all, (u32)hi.y ^ flip_all, (u32)hi.z ^ flip_all};
                for (int r = 0; r < 3; r++) {
                    const int4 x = __ldg(row + r * 32);
                    const u32 word[4] = {(u32)x.x ^ flip_all, (u32)x.y ^ flip_all, (u32)x.z ^ flip_all, (u32)x.w ^ flip_all};
                    for (int j = 0; j < 4; j++) {
                        const u32 two = (high[r] >> (2 * j)) & 0x03030303u;
                        v[r][2 * j] += (word[j] & 0x00ff00ffu) + ((two & 0x00ff00ffu) << 8);
                        v[r][2 * j + 1] += ((word[j] >> 8) & 0x00ff00ffu) + (two & 0xff00ff00u);
                    }
                }
                continue;
            }
            if (net.wide) {
                const int4* row = net.ft + f * 192 + lane;
                for (int r = 0; r < 3; r++)
                    for (int half = 0; half < 2; half++) {
                        const int4 x = __ldg(row + r * 64 + half * 32);
                        const u32 word[4] = {(u32)x.x, (u32)x.y, (u32)x.z, (u32)x.w};
                        for (int j = 0; j < 4; j++) v[r][4 * half + j] = plus ? add16(v[r][4 * half + j], word[j]) : sub16(v[r][4 * half + j], word[j]);
                    }
                continue;
            }
#endif
#ifdef NF_TEST
            f &= net.row_mask;
#endif
            const int4* row = net.ft + f * 96 + lane;
            for (int r = 0; r < 3; r++) {
                int4 x = __ldg(row + r * 32);
                const u32 word[4] = {(u32)x.x, (u32)x.y, (u32)x.z, (u32)x.w};
                for (int j = 0; j < 4; j++) {
                    v[r][2 * j] += (word[j] ^ bias) & 0x00ff00ffu;
                    v[r][2 * j + 1] += ((word[j] ^ bias) >> 8) & 0x00ff00ffu;
                }
            }
        }
        const int keep = rows >= NF_FAR && NF_EXTRA ? NF_MAIN + (head->next[q] + 1) % (NF_EXTRA ? NF_EXTRA : 1) : ply & (NF_MAIN - 1);
        int4* dst = acc + (keep * 2 + q) * NF_SIDE;
#ifdef NF_TEST
        dst += net.acc_out;
#endif
        const int p = q ^ stm;  // 0: the side to move
        const u32 off2 = (offset & 0xffff) * 0x10001u;
        u32 xs[6];
        u32 found = 0;
        for (int r = 0; r < 3; r++) {
            const int4 a0 = src[r * 64 + lane], a1 = src[r * 64 + 32 + lane];
            const int4* ow = net.out_w + ((bucket * 2 + p) * 3 + r) * 64 + lane;
            const int4 o0 = __ldg(ow), o1 = __ldg(ow + 32);
            u32 a[8] = {(u32)a0.x, (u32)a0.y, (u32)a0.z, (u32)a0.w, (u32)a1.x, (u32)a1.y, (u32)a1.z, (u32)a1.w};
            const int o[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
            for (int w = 0; w < 8; w++) a[w] = add16(add16(a[w], off2), v[r][w] << net.shift);
            dst[r * 64 + lane] = make_int4(a[0], a[1], a[2], a[3]);
            dst[r * 64 + 32 + lane] = make_int4(a[4], a[5], a[6], a[7]);
            xs[2 * r] = xs[2 * r + 1] = 0;
            for (int w = 0; w < 4; w++)
                for (int h = 0; h < 2; h++) {
                    int l = clamp255((short)(a[w] >> (16 * h))), m = clamp255((short)(a[w + 4] >> (16 * h)));
                    lin += l * (short)(o[w] >> (16 * h)) * l + m * (short)(o[w + 4] >> (16 * h)) * m;
                    u32 x = (u32)(l * m + 256) >> 9;
                    xs[2 * r + (w >> 1)] |= x << (8 * ((w & 1) * 2 + h));
                    found += x != 0;
                }
        }
#ifdef NF_TEST
        Head* const to = head + net.head_out;
#else
        Head* const to = head;
#endif
        __syncwarp();  // all have read head->next
        if (lane == 0) {
            to->at[q][keep] = pos;
            to->ctx[q][keep] = ctx[q];
            if (keep >= NF_MAIN) to->next[q] = keep - NF_MAIN;
        }
        // The non-zero pairs of the whole warp, in one list.
        u32 at = found;
        for (int off = 1; off < 32; off <<= 1) {
            u32 y = __shfl_up_sync(NF_ALL, at, off);
            if (lane >= (u32)off) at += y;
        }
        const u32 total = __shfl_sync(NF_ALL, at, 31);
        at -= found;
#ifdef NF_TEST
        if (COUNT && !lane) { atomicAdd(net.sums + (src == net.bias), (unsigned long long)rows); atomicAdd(net.sums + 2, (unsigned long long)total); }
#endif
        for (int r = 0; r < 3; r++)
            for (int t = 0; t < 8; t++) {
                u32 x = (xs[2 * r + (t >> 2)] >> (8 * (t & 3))) & 255;
                if (x) share[at++] = ((r * 32 + lane) * 8 + t) << 8 | x;
            }
        __syncwarp();
        const int4* w1 = net.w1 + (bucket * 2 + p) * 768 * 4;
        for (u32 i = lane; i < total; i += 32) {
            const u32 e = share[i];
            const int x = e & 255;
            const int4* w = w1 + (e >> 8) * 4;
            for (int g = 0; g < 4; g++) {
                const int4 y = __ldg(w + g);
                z[8 * g] += x * (short)y.x; z[8 * g + 1] += x * (short)(y.x >> 16);
                z[8 * g + 2] += x * (short)y.y; z[8 * g + 3] += x * (short)(y.y >> 16);
                z[8 * g + 4] += x * (short)y.z; z[8 * g + 5] += x * (short)(y.z >> 16);
                z[8 * g + 6] += x * (short)y.w; z[8 * g + 7] += x * (short)(y.w >> 16);
            }
        }
        __syncwarp();
    }
    // Sums over the warp by halving: thread k ends with output k. 31 exchanges instead of 160.
#define NF_HALVE(n)                                                                      \
    {                                                                                    \
        const bool up = lane & (n);                                                      \
        for (int k = 0; k < (n); k++) {                                                  \
            int give = up ? z[k] : z[k + (n)], hold = up ? z[k + (n)] : z[k];            \
            z[k] = hold + __shfl_xor_sync(NF_ALL, give, (n));                            \
        }                                                                                \
    }
    NF_HALVE(16) NF_HALVE(8) NF_HALVE(4) NF_HALVE(2) NF_HALVE(1)
#undef NF_HALVE
    int low = lin & 0xffff, high = lin >> 16;
    for (int off = 16; off; off >>= 1) {
        low += __shfl_xor_sync(NF_ALL, low, off);
        high += __shfl_xor_sync(NF_ALL, high, off);
    }
    // The float tail, a thread per unit, every sum in rn::finish's order.
    const float* t = net.tail + bucket * rn::TAIL;
    const float inv = 1.0f / (float)(65025.0f / 512.0f * 64.0f);
    float c = (float)z[0] * inv + __ldg(t + lane);
#ifdef NF_GENERAL
    const float straight = __shfl_sync(NF_ALL, c, net.skip & 31);
#endif
    c = c < 0.0f ? 0.0f : c > 1.0f ? 1.0f : c;
    const float u = c * c;
    const float *w2 = t + rn::H1, *b2 = w2 + rn::H1 * rn::H2, *w3 = b2 + rn::H2, *b3 = w3 + rn::H2;
    float z2 = __ldg(b2 + lane);
    for (int k = 0; k < rn::H1; k++) {
        const float uk = __shfl_sync(NF_ALL, u, k);
        if (uk != 0.0f) z2 += __ldg(w2 + k * rn::H2 + lane) * uk;  // the same branch in the whole warp
    }
    c = z2 < 0.0f ? 0.0f : z2 > 1.0f ? 1.0f : z2;
    float u3 = __ldg(w3 + lane) * (c * c);
    for (int off = 16; off; off >>= 1) u3 += __shfl_xor_sync(NF_ALL, u3, off);
    if (lane) return 0;
#ifdef NF_GENERAL
    float top = *b3 + u3;
    if (net.skip >= 0) top += straight;
#else
    const float top = *b3 + u3;
#endif
    const long long all = ((long long)high << 16) + low;
    const double l = ((double)(all / 255) * net.out_scale[bucket] + (double)net.out_b[bucket]) / (double)(255 * 64);
    const double y = (l + (double)top) * 400.0;
    double r = y < 0 ? -floor(-y + 0.5) : floor(y + 0.5);
    if (r > 20000) r = 20000;
    if (r < -20000) r = -20000;
    return (int)r / 2;
}
}  // namespace nf
#ifdef NF_CHEAP
#include "net_cheap.h"
#ifdef NF_WARPNET
#include "net_warp.h"
#endif
#endif
