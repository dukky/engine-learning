// The net kernel of net_fast.h for less memory traffic and arithmetic, with the same scores. Built with -DNF_GENERAL -DNF_CHEAP=BITS, for nets
// like the shipped one of 25 December (8-bit rows, a first small layer of 16 neurons, no linear output); others are refused.
//   1  only what that net has: no output weights fetched and multiplied, half of the first layer's weights and sums. Always on.
//   2  a node does not keep its accumulator. When a second child asks and its parent is not there, the parent's is made on the way and
//      kept: brothers start from it. Positions that needed many rows are kept by king block. (port/netcount.cpp counts what this saves)
//   4  accumulators as sums of rows without bias and shift, three a word: 11, 11 and 10 bits. Neurons are sorted so that the narrow
//      ones get 10; an accumulator that does not fit is not kept, which costs rows later and no exactness.
//   8  the list of non-zero inputs built from a mask
#pragma once
#include "../port/netorder.h"

namespace nf {
constexpr bool CH_PARENT = NF_CHEAP & 2, CH_PACK = NF_CHEAP & 4, CH_MASK = NF_CHEAP & 8;

static bool cheap_fits(const ng::HostNet& s) {
    if (s.wide || s.skip_from != 15) return false;
    for (size_t b = 0; b < rn::OUT; b++)
        for (size_t i = 16 * (size_t)rn::H; i < 32 * (size_t)rn::H; i++) if (s.w1[b * 32 * rn::H + i]) return false;
    for (int16_t w : s.out_w) if (w) return false;
    return true;
}
template <class UP>
static Net make_cheap(ng::HostNet& s, UP up) {
    if (!cheap_fits(s)) { fprintf(stderr, "this program is built for nets like the shipped one (NF_CHEAP)\n"); exit(1); }
    Net n;
    memset(&n, 0, sizeof n);
    n.shift = s.shift; n.skip = s.skip_from;
    for (int b = 0; b < rn::OUT; b++) { n.out_b[b] = s.out_b[b]; n.out_scale[b] = (double)s.out_b[b] / (double)(255 * 64); }  // the linear part, done
    const std::vector<int> order = CH_PACK ? pairs_by_size(s) : [] { std::vector<int> o; for (int j = 0; j < rn::HALF; j++) o.push_back(j); return o; }();
#if defined(NW_REL) && NW_REL == 256
    for (int t = 0; t < 32; t++) for (int k = 0; k < 8; k++) const_cast<std::vector<int>&>(order)[t * 8 + k] = k < 4 ? t * 4 + k : 128 + t * 4 + k - 4;  // every thread four of the relations' pairs
#endif
    auto from = [&](int r, int t, int w, int h) { return order[(r * 32 + t) * 8 + (w & 3) * 2 + h] + (w >= 4 ? rn::HALF : 0); };
    std::vector<int8_t> row(rn::H);
    for (size_t f = 0; f < (size_t)s.lay.blocks * 768; f++) {
        memcpy(row.data(), &s.rows8[f * rn::H], rn::H);
        for (int r = 0; r < 3; r++) for (int t = 0; t < 32; t++) for (int w = 0; w < 8; w++) for (int h = 0; h < 2; h++)
            s.rows8[f * rn::H + (r * 32 + t) * 16 + (w / 2) * 4 + (w & 1) + 2 * h] = row[from(r, t, w, h)];
    }
    std::vector<int16_t> bias, w1;
    for (int r = 0; r < 3; r++) for (int half = 0; half < 2; half++) for (int t = 0; t < 32; t++) for (int w = 0; w < 4; w++) for (int h = 0; h < 2; h++)
        bias.push_back(s.ft_b[from(r, t, w + 4 * half, h)]);
    for (int b = 0; b < rn::OUT; b++) for (int p = 0; p < 2; p++) for (int j = 0; j < rn::HALF; j++) for (int k = 0; k < 16; k++)
        w1.push_back(s.w1[(size_t)(b * rn::H1 + k) * rn::H + p * rn::HALF + order[j]]);
    n.ft = (const int4*)up(s.rows8.data(), s.rows8.size());
    n.bias = (const int4*)up(bias.data(), bias.size() * 2);
    n.w1 = (const int4*)up(w1.data(), w1.size() * 2);
    n.tail = (const float*)up(s.tail.data(), s.tail.size() * 4);
    n.side = (const u8*)up(s.lay.side, sizeof s.lay.side);
    n.count = (const u8*)up(s.lay.count, sizeof s.lay.count);
    n.block = (const u8*)up(s.lay.block, sizeof s.lay.block);
    return n;
}

__device__ inline int rows_between(const Planes& a, const Planes& b) {
    const u64 d = changed(a, b);
    return POPC(d & (a.q0 | a.q1 | a.q2)) + POPC(d & (b.q0 | b.q1 | b.q2));
}
// A thread's 48 values: a[round][word], neurons in words 0 to 3 and their partners in 4 to 7, two a word.
__device__ inline void acc_load(u32 (&a)[3][8], const int4* p) {
    if (!CH_PACK) {
        for (int r = 0; r < 3; r++) {
            const int4 x = p[r * 64], y = p[r * 64 + 32];
            a[r][0] = x.x; a[r][1] = x.y; a[r][2] = x.z; a[r][3] = x.w; a[r][4] = y.x; a[r][5] = y.y; a[r][6] = y.z; a[r][7] = y.w;
        }
        return;
    }
    const int4 x0 = p[0], x1 = p[32], x2 = p[64], x3 = p[96];
    const u32 lo[8] = {(u32)x0.x, (u32)x0.y, (u32)x0.z, (u32)x0.w, (u32)x1.x, (u32)x1.y, (u32)x1.z, (u32)x1.w};
    const u32 hi[8] = {(u32)x2.x, (u32)x2.y, (u32)x2.z, (u32)x2.w, (u32)x3.x, (u32)x3.y, (u32)x3.z, (u32)x3.w};
    for (int w = 0; w < 8; w++) {  // still with half its range added
        a[0][w] = (lo[w] & 0x7ffu) | (hi[w] & 0x7ffu) << 16;
        a[1][w] = (lo[w] >> 11 & 0x7ffu) | (hi[w] << 5 & 0x7ff0000u);
        a[2][w] = lo[w] >> 22 | (hi[w] >> 6 & 0x3ff0000u);
    }
}
// Packed values stay as loaded, with half their range added (raised), and rows are added as unsigned bytes: `off` is what must be taken off
// each value in the end. So nothing is negative on the way and nothing carries from one half of a word to the other.
__device__ inline u32 both(int v) { return (v & 0xffff) * 0x10001u; }
__device__ inline bool acc_save(const u32 (&a)[3][8], int off, bool raised, int4* p) {  // false: it does not fit, and is not kept
    if (!CH_PACK) {
        for (int r = 0; r < 3; r++) {
            p[r * 64] = make_int4(a[r][0], a[r][1], a[r][2], a[r][3]);
            p[r * 64 + 32] = make_int4(a[r][4], a[r][5], a[r][6], a[r][7]);
        }
        return true;
    }
    u32 lo[8], hi[8], over = 0;
    const u32 k0 = both((raised ? 0 : 1024) - off), k2 = both((raised ? 0 : 512) - off);
    for (int w = 0; w < 8; w++) {
        const u32 x = add16(a[0][w], k0), y = add16(a[1][w], k0), z = add16(a[2][w], k2);
        over |= ((x | y) & 0xf800f800u) | (z & 0xfc00fc00u);
        lo[w] = (x & 0xffffu) | (y & 0xffffu) << 11 | z << 22;
        hi[w] = x >> 16 | (y >> 16) << 11 | (z >> 16) << 22;
    }
    if (__ballot_sync(NF_ALL, over != 0)) return false;
    p[0] = make_int4(lo[0], lo[1], lo[2], lo[3]); p[32] = make_int4(lo[4], lo[5], lo[6], lo[7]);
    p[64] = make_int4(hi[0], hi[1], hi[2], hi[3]); p[96] = make_int4(hi[4], hi[5], hi[6], hi[7]);
    return true;
}
// Takes side q's accumulator from one position to another.
__device__ inline void acc_move(u32 (&a)[3][8], int& off, const Net& net, const Planes& from, const Planes& to, int q, u32 ctx, u32 lane) {
    const u64 d = changed(to, from);
    u64 add = d & (to.q0 | to.q1 | to.q2), sub = d & (from.q0 | from.q1 | from.q2);
    const int offset = 128 * POPC(add) + 127 * POPC(sub);
    u32 sum[3][8];
    u32 (&v)[3][8] = CH_PACK ? a : sum;
    if (!CH_PACK) for (int r = 0; r < 3; r++) for (int w = 0; w < 8; w++) v[r][w] = 0;
    const u32 base = (ctx & 255) * 768, flip = (q ? 56 : 0) ^ (ctx & 256 ? 7 : 0);
    while (add | sub) {
        const bool plus = add != 0;
        u64& b = plus ? add : sub;
        const Planes& p = plus ? to : from;
        const u32 bias = plus ? 0x80808080u : 0x7f7f7f7fu;
        const int sq = CTZ(b);
        b &= b - 1;
        const u32 kind = ((u32)(p.q0 >> sq) & 1) + 2 * ((u32)(p.q1 >> sq) & 1) + 4 * ((u32)(p.q2 >> sq) & 1) - 1;
        const int4* row = net.ft + (base + (((u32)(p.blk >> sq) & 1) == (u32)q ? 0 : 384) + kind * 64 + (sq ^ flip)) * 96 + lane;
        for (int r = 0; r < 3; r++) {
            const int4 x = __ldg(row + r * 32);
            const u32 word[4] = {(u32)x.x, (u32)x.y, (u32)x.z, (u32)x.w};
            for (int j = 0; j < 4; j++) {
                v[r][2 * j] += (word[j] ^ bias) & 0x00ff00ffu;
                v[r][2 * j + 1] += ((word[j] ^ bias) >> 8) & 0x00ff00ffu;
            }
        }
    }
    if (CH_PACK) { off += offset; return; }  // at most 2,047 + 64 rows of 255 a value: no carry
    const u32 off2 = both(-(offset << net.shift));
    for (int r = 0; r < 3; r++) for (int w = 0; w < 8; w++) a[r][w] = add16(add16(a[r][w], off2), v[r][w] << net.shift);
}

// All 32 threads of a warp call this together. Returns the engine's static eval in thread 0. share: 768 words of shared memory.
// parent: the position a ply before (any other if there is none at ply 0), parent_key: enough of its key to know it again.
__device__ inline int evaluate(const Net& net, const Planes& pos, int stm, int ply, const Planes& parent, u32 parent_key, int4* acc, Head* head,
                               u32* share, u32 lane) {
    const u64 occ = pos.q0 | pos.q1 | pos.q2;
    const int count = POPC(occ);
    int bucket = count < 2 ? 0 : (count - 2) * rn::OUT / 32;
    if (bucket > rn::OUT - 1) bucket = rn::OUT - 1;
    const u32 ctx[2] = {context_of(net, pos, 0), context_of(net, pos, 1)};
    u32 side = lane >> 4, s = lane & 15, best = 0xff00;
    Planes old = {0, 0, 0, 0};
    if (s < NF_SLOTS && head->ctx[side][s] == ctx[side]) {
        const int4 a = *(const int4*)&head->at[side][s].q0, b = *(const int4*)&head->at[side][s].q2;
        old.q0 = (u64)(u32)a.y << 32 | (u32)a.x; old.q1 = (u64)(u32)a.w << 32 | (u32)a.z;
        old.q2 = (u64)(u32)b.y << 32 | (u32)b.x; old.blk = (u64)(u32)b.w << 32 | (u32)b.z;
        const u32 rows = rows_between(pos, old);
        if (rows < (u32)count) best = rows << 8 | s;
    }
    for (int off = 8; off; off >>= 1) best = min(best, __shfl_xor_sync(NF_ALL, best, off));
    const bool child = CH_PARENT && ply > 0;
    const int step = child ? rows_between(parent, pos) : 0;
    const bool again = child && head->seen[(ply - 1) & 7] == parent_key;  // not the first child to ask

    int z[16];
    for (int k = 0; k < 16; k++) z[k] = 0;
    for (int q = 0; q < 2; q++) {
        const u32 pick = __shfl_sync(NF_ALL, best, q * 16);
        const int slot = pick & 255;
        int rows = pick >> 8;
        Planes from = {0, 0, 0, 0};
        u32 a[3][8];
        const bool raised = CH_PACK && rows != 255;
        int off = 0;
        if (rows != 255) {
            const int t = q * 16 + slot;
            from.q0 = shfl64(old.q0, t); from.q1 = shfl64(old.q1, t);
            from.q2 = shfl64(old.q2, t); from.blk = shfl64(old.blk, t);
            acc_load(a, acc + (slot * 2 + q) * NF_SIDE + lane);
        } else {
            rows = count;
            if (CH_PACK) { for (int r = 0; r < 3; r++) for (int w = 0; w < 8; w++) a[r][w] = 0; }
            else acc_load(a, net.bias + lane);
        }
        const int place = NF_MAIN + (NF_EXTRA ? (int)(((ctx[q] & 255) * 5 + (ctx[q] >> 8) * 3 + ((ctx[q] & 255) >> 4)) % (NF_EXTRA ? NF_EXTRA : 1)) : 0);
        bool via = false;
        int way = 0;
        if (again && rows > step && context_of(net, parent, q) == ctx[q]) { way = rows_between(from, parent); via = way + step <= rows + 2; }
        for (int leg = via ? 0 : 1; leg < 2; leg++) {  // to the parent, then on; or straight on
            const Planes& to = leg ? pos : parent;
            acc_move(a, off, net, from, to, q, ctx[q], lane);
            from = to;
            // what is kept: the parent on the way; else the position itself, by rule 2 only when it was far from everything
            int keep = -1;
            if (!CH_PARENT) keep = rows >= NF_FAR ? NF_MAIN + (int)((head->next[q] + 1) % (NF_EXTRA ? NF_EXTRA : 1)) : ply & (NF_MAIN - 1);
            else if (!leg) keep = way >= NF_FAR ? place : (ply - 1) & (NF_MAIN - 1);
            else if (!via && rows >= NF_FAR) keep = place;
            const bool kept = keep >= 0 && acc_save(a, off, raised, acc + (keep * 2 + q) * NF_SIDE + lane);
            __syncwarp();  // all have read head->next
            if (kept && lane == 0) {
                head->at[q][keep] = to;
                head->ctx[q][keep] = ctx[q];
                if (!CH_PARENT && keep >= NF_MAIN) head->next[q] = keep - NF_MAIN;
            }
        }
        const int p = q ^ stm;  // 0: the side to move
        u32 found = 0, mask = 0, xs[6];
        for (int r = 0; r < 3; r++) {
            if (CH_PACK) {
                const int4 b0 = __ldg(net.bias + r * 64 + lane), b1 = __ldg(net.bias + r * 64 + 32 + lane);
                const u32 b[8] = {(u32)b0.x, (u32)b0.y, (u32)b0.z, (u32)b0.w, (u32)b1.x, (u32)b1.y, (u32)b1.z, (u32)b1.w}, room = (0xffffu >> net.shift) * 0x10001u;
                const u32 less = both(-((off + (raised ? r < 2 ? 1024 : 512 : 0)) << net.shift));
                for (int w = 0; w < 8; w++) a[r][w] = add16(add16((a[r][w] & room) << net.shift, less), b[w]);
            }
            xs[2 * r] = xs[2 * r + 1] = 0;
            for (int w = 0; w < 4; w++)
                for (int h = 0; h < 2; h++) {
                    const int l = clamp255((short)(a[r][w] >> (16 * h))), m = clamp255((short)(a[r][w + 4] >> (16 * h)));
                    const u32 x = ((u32)(unsigned short)l * (unsigned short)m + 256) >> 9;  // up to 127; 16-bit factors are one instruction, 32-bit ones three
                    xs[2 * r + (w >> 1)] |= x << (8 * ((w & 1) * 2 + h));
                    if (!CH_MASK) found += x != 0;
                }
            if (CH_MASK)  // the top bit of each byte that is not zero, then the four side by side
                for (int k = 0; k < 2; k++) mask |= ((((xs[2 * r + k] + 0x7f7f7f7fu) & 0x80808080u) >> 7) * 0x01020408u >> 24 & 15) << (8 * r + 4 * k);
        }
        if (CH_MASK) found = __popc(mask);
        // The non-zero pairs of the whole warp, in one list.
        u32 at = found;
        for (int off = 1; off < 32; off <<= 1) {
            const u32 y = __shfl_up_sync(NF_ALL, at, off);
            if (lane >= (u32)off) at += y;
        }
        const u32 total = __shfl_sync(NF_ALL, at, 31);
        at -= found;
        if (CH_MASK)
            for (; mask; mask &= mask - 1) {
                const int t = __ffs((int)mask) - 1;
                share[at++] = (((t >> 3) * 32 + lane) * 8 + (t & 7)) << 8 | ((xs[t >> 2] >> (8 * (t & 3))) & 255);
            }
        else
            for (int r = 0; r < 3; r++)
                for (int t = 0; t < 8; t++) {
                    const u32 x = (xs[2 * r + (t >> 2)] >> (8 * (t & 3))) & 255;
                    if (x) share[at++] = ((r * 32 + lane) * 8 + t) << 8 | x;
                }
        __syncwarp();
        const int4* w1 = net.w1 + (bucket * 2 + p) * 768 * 2;
        for (u32 i = lane; i < total; i += 32) {
            const u32 e = share[i];
            const short x = e & 255;
            const int4* w = w1 + (e >> 8) * 2;
            for (int g = 0; g < 2; g++) {
                const int4 y = __ldg(w + g);
                z[8 * g] += x * (short)y.x; z[8 * g + 1] += x * (short)(y.x >> 16);
                z[8 * g + 2] += x * (short)y.y; z[8 * g + 3] += x * (short)(y.y >> 16);
                z[8 * g + 4] += x * (short)y.z; z[8 * g + 5] += x * (short)(y.z >> 16);
                z[8 * g + 6] += x * (short)y.w; z[8 * g + 7] += x * (short)(y.w >> 16);
            }
        }
        __syncwarp();
    }
    if (child && !again && lane == 0) head->seen[(ply - 1) & 7] = parent_key;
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
    // The float tail, a thread per unit, every sum in rn::finish's order.
    const float* t = net.tail + bucket * rn::TAIL;
    const float inv = 1.0f / (float)(65025.0f / 512.0f * 64.0f);
    float c = (float)z[0] * inv + __ldg(t + (lane & 15));
    const float straight = __shfl_sync(NF_ALL, c, 15);
    c = c < 0.0f ? 0.0f : c > 1.0f ? 1.0f : c;
    const float u = c * c;
    const float *w2 = t + rn::H1, *b2 = w2 + rn::H1 * rn::H2, *w3 = b2 + rn::H2, *b3 = w3 + rn::H2;
    float z2 = __ldg(b2 + lane);
    for (int k = 0; k < 15; k++) {  // the sixteenth goes straight to the result
        const float uk = __shfl_sync(NF_ALL, u, k);
        if (uk != 0.0f) z2 += __ldg(w2 + k * rn::H2 + lane) * uk;  // the same branch in the whole warp
    }
    c = z2 < 0.0f ? 0.0f : z2 > 1.0f ? 1.0f : z2;
    float u3 = __ldg(w3 + lane) * (c * c);
    for (int off = 16; off; off >>= 1) u3 += __shfl_xor_sync(NF_ALL, u3, off);
    if (lane) return 0;
    float top = *b3 + u3;
    top += straight;
    const double y = (net.out_scale[bucket] + (double)top) * 400.0;
    double r = y < 0 ? -floor(-y + 0.5) : floor(y + 0.5);
    if (r > 20000) r = 20000;
    if (r < -20000) r = -20000;
    return (int)r / 2;
}
}  // namespace nf
