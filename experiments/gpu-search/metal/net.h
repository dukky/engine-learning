// Rustduck's net for one position by one SIMD group of 32: cuda/net_fast.h for Apple's GPU, with the same result, bit for bit.
// The host sets NET_H1 (neurons of the first small layer: 16 or 32), NET_SKIP (the one added to the result as it is, -1 none),
// NET_SHIFT and NET_LINEAR (0: the net has no linear output) when it compiles this.
#pragma once
#define NT_FULL _Pragma("clang loop unroll(full)")
#ifndef NF_MAIN
#define NF_MAIN 4   // accumulators a side by ply (power of two)
#endif
#ifndef NF_EXTRA
#define NF_EXTRA 8  // and for positions that needed many rows, by king block
#endif
#define NF_SLOTS (NF_MAIN + NF_EXTRA)  // at most 16
#ifndef NF_FAR
#define NF_FAR 7
#endif
// rows from which a position goes to the extra slots
#define NF_SIDE 128 // 16-byte pieces in one side's accumulator
#define NF_STRIDE (NF_SLOTS * 2 * NF_SIDE)
struct Planes { ulong4 b; };  // q0, q1, q2, blk
struct Head { ulong4 at[2][NF_SLOTS]; uint ctx[2][NF_SLOTS]; uint next[2], pad[2], seen[8]; };  // all bytes 0xff at the start
struct NetInfo { int out_b[8]; int scale[8]; uchar side[2][104], count[40], block[8][64]; };

#if NET_W1_BITS == 8
typedef char4 W1;
#else
typedef short4 W1;
#endif
struct Net {
    device const uint4* ft;       // [rows][3][32]
    device const uint4* bias;     // [3][2][32]
    device const uint4* out_w;    // [8][2][3][2][32]
    device const W1* w1;          // [8][2][768 pairs][NET_H1 / 4]
    device const float* tail;     // a bucket: b1[H1], w2[H1][32], b2[32], w3[32], b3
    constant NetInfo& info;
};
INL uint net_context(constant NetInfo& n, ulong4 p, int persp) {
    const u64 occ = p.x | p.y | p.z, mine = persp ? p.w : occ & ~p.w, opp = occ & ~mine;
    const u64 minor = p.y & ~p.z, rook = p.z & ~(p.x | p.y), queen = p.x & p.z & opp, king = p.y & p.z;
    const int faced = 3 * POPC(minor & opp) + 5 * POPC(rook & opp) + 9 * POPC(queen);
    int s = CTZ(king & mine);
    if (persp) s ^= 56;
    const int sel = n.side[queen ? 1 : 0][min(faced, 103)] + n.count[POPC(occ)];
    return n.block[sel][s] | ((s & 7) >= 4 ? 256u : 0u);
}
// Timings of this kernel alone (rdsearch_metal --nettest): rows and accumulators folded onto few places, nothing kept.
#ifdef NET_TEST
#ifndef NT_ROWS
#define NT_ROWS 0xffffffffu
#endif
#ifndef NT_ACC
#define NT_ACC 0xffffffffu
#endif
#ifndef NT_WRITE
#define NT_WRITE 1
#endif
#else
#define NT_ROWS 0xffffffffu
#define NT_WRITE 1
#endif
#ifndef NT_UNROLL
#define NT_UNROLL 1
#endif
#ifndef NT_CUT
#define NT_CUT 0
#endif

// 48 values of an accumulator a thread: sums of rows, without the bias and the rows' common shift. l: neurons, m: their partners.
// Kept in memory as three values a word, of 11, 11 and 10 bits: a third less to fetch and to write than 16 bits each. The host has
// put the neurons with the smallest sums where 10 bits must do; an accumulator that does not fit is not kept, which costs rows only.
struct Acc { short4 l[6], m[6]; };
INL short4 acc_low(uint4 x) { return short4(as_type<int4>(x << 21) >> 21); }
INL short4 acc_mid(uint4 x) { return short4(as_type<int4>(x << 10) >> 21); }
INL short4 acc_high(uint4 x) { return short4(as_type<int4>(x) >> 22); }
INL void acc_load(thread Acc& a, device const uint4* p) {
    const uint4 x[4] = {p[0], p[32], p[64], p[96]};
    a.l[0] = acc_low(x[0]); a.l[1] = acc_low(x[1]); a.m[0] = acc_low(x[2]); a.m[1] = acc_low(x[3]);
    a.l[2] = acc_mid(x[0]); a.l[3] = acc_mid(x[1]); a.m[2] = acc_mid(x[2]); a.m[3] = acc_mid(x[3]);
    a.l[4] = acc_high(x[0]); a.l[5] = acc_high(x[1]); a.m[4] = acc_high(x[2]); a.m[5] = acc_high(x[3]);
}
INL bool acc_save(thread const Acc& a, device uint4* p) {
    short4 wide = 0, narrow = 0;
    NT_FULL
    for (int k = 0; k < 4; k++) wide = max(wide, max(abs(a.l[k]), abs(a.m[k])));
    NT_FULL
    for (int k = 4; k < 6; k++) narrow = max(narrow, max(abs(a.l[k]), abs(a.m[k])));
    if (simd_any(any(wide > 1023) || any(narrow > 511))) return false;
#define ACC_WORD(v, k) ((uint4(ushort4(v[k])) & 0x7ffu) | (uint4(ushort4(v[k + 2])) & 0x7ffu) << 11 | uint4(ushort4(v[k + 4])) << 22)
    p[0] = ACC_WORD(a.l, 0); p[32] = ACC_WORD(a.l, 1); p[64] = ACC_WORD(a.m, 0); p[96] = ACC_WORD(a.m, 1);
#undef ACC_WORD
    return true;
}
INL int net_rows(ulong4 a, ulong4 b) {  // from one position to the other
    const ulong4 x = a ^ b;
    const u64 d = x.x | x.y | x.z | x.w;
    return POPC(d & (a.x | a.y | a.z)) + POPC(d & (b.x | b.y | b.z));
}
// Takes side q's accumulator, whose king block is ctx, from one position to another.
INL void acc_move(thread Acc& a, device const uint4* ft, ulong4 from, ulong4 to, int q, uint ctx, uint lane) {
    const ulong4 x = to ^ from;
    const u64 d = x.x | x.y | x.z | x.w;
    u64 add = d & (to.x | to.y | to.z), sub = d & (from.x | from.y | from.z);
    const short offset = (short)(-(128 * POPC(add) + 127 * POPC(sub)));
    uint4 even[3] = {0, 0, 0}, odd[3] = {0, 0, 0};
    const uint base = (ctx & 255) * 768, flip = (q ? 56 : 0) ^ (ctx & 256 ? 7 : 0);
    if (NT_CUT & 2) add = sub = 0;
    while (add | sub) {  // several rows on their way at once: a group waits long for each load
        uint f[NT_UNROLL], bias[NT_UNROLL], on[NT_UNROLL];
        NT_FULL
        for (int u = 0; u < NT_UNROLL; u++) {
            const bool plus = add != 0;
            const u64 b = plus ? add : sub;
            on[u] = b ? 0x00ff00ffu : 0;
            if (u && !b) { f[u] = f[0]; bias[u] = 0; continue; }
            const ulong4 p = plus ? to : from;
            bias[u] = plus ? 0x80808080u : 0x7f7f7f7fu;
            const int sq = CTZ(b);
            if (plus) add &= add - 1; else sub &= sub - 1;
            const uint kind = ((uint)(p.x >> sq) & 1) + 2 * ((uint)(p.y >> sq) & 1) + 4 * ((uint)(p.z >> sq) & 1) - 1;
            f[u] = (base + (((uint)(p.w >> sq) & 1) == (uint)q ? 0 : 384) + kind * 64 + ((uint)sq ^ flip)) & NT_ROWS;
        }
        uint4 w[NT_UNROLL][3];
        NT_FULL
        for (int u = 0; u < NT_UNROLL; u++)
            NT_FULL
            for (int r = 0; r < 3; r++) w[u][r] = ft[f[u] * 96 + lane + r * 32];
        NT_FULL
        for (int u = 0; u < NT_UNROLL; u++)
            NT_FULL
            for (int r = 0; r < 3; r++) {
                const uint4 x = w[u][r] ^ bias[u];
                even[r] += x & on[u];
                odd[r] += (x >> 8) & on[u];
            }
    }
    NT_FULL
    for (int r = 0; r < 3; r++) {  // no carry between halves: at most 64 rows of 255 fit
        const uint4 e = even[r], o = odd[r];
        a.l[2 * r] += as_type<short4>(uint2(e.x, o.x)) + offset; a.l[2 * r + 1] += as_type<short4>(uint2(e.y, o.y)) + offset;
        a.m[2 * r] += as_type<short4>(uint2(e.z, o.z)) + offset; a.m[2 * r + 1] += as_type<short4>(uint2(e.w, o.w)) + offset;
    }
}
INL u64 net_changed(ulong4 a, ulong4 b) { const ulong4 d = a ^ b; return d.x | d.y | d.z | d.w; }

INL int net_evaluate(thread const Net& net, ulong4 pos, int stm, int ply, device const uint4* acc, device uint4* acc_out, ulong4 parent, uint parent_key, device Head* head, threadgroup ushort* share, threadgroup uint* pairs, uint lane) {
    const u64 occ = pos.x | pos.y | pos.z;
    const int count = POPC(occ), bucket = min(count < 2 ? 0 : (count - 2) / 4, 7);
    // The nearest accumulator of either side: threads 0-15 look at White's, 16-31 at Black's.
    const uint ctx[2] = {net_context(net.info, pos, 0), net_context(net.info, pos, 1)};
    const uint side = lane >> 4, s = lane & 15;
    uint best = 0xff00;
    ulong4 old = 0;
    if (s < NF_SLOTS && head->ctx[side][s] == ctx[side]) {
        old = head->at[side][s];
        const u64 d = net_changed(pos, old);
        const uint rows = (uint)(POPC(d & occ) + POPC(d & (old.x | old.y | old.z)));
        if (rows < (uint)count) best = rows << 8 | s;
    }
    if (NT_CUT & 4) best = s == 0 ? 2 << 8 : 0xff00;
    const uint bests[2] = {simd_min(side ? 0xff00u : best), simd_min(side ? best : 0xff00u)};
    const uint4 old_a = as_type<uint4>(old.xy), old_b = as_type<uint4>(old.zw);
    int4 z[NET_H1 / 4];
    NT_FULL
    for (int k = 0; k < NET_H1 / 4; k++) z[k] = 0;
    int lin = 0, rows_all = 0, vias = 0, each[2];
    const bool child = ply > 0;
    const uint before[2] = {child ? net_context(net.info, parent, 0) : ~0u, child ? net_context(net.info, parent, 1) : ~0u};
    const int step = child ? net_rows(parent, pos) : 0;
    const bool again = child && head->seen[(ply - 1) & 7] == parent_key;  // not the first child to ask
    NT_FULL
    for (int q = 0; q < 2; q++) {
        Acc held;
        const int slot = bests[q] & 255;
        int rows = bests[q] >> 8;
        ulong4 from = 0;
        if (rows != 255) {
            acc_load(held, acc + (slot * 2 + q) * NF_SIDE + lane);
            const ushort t = q * 16 + slot;
            from = ulong4(as_type<ulong2>(simd_shuffle(old_a, t)), as_type<ulong2>(simd_shuffle(old_b, t)));
        } else {
            NT_FULL
            for (int k = 0; k < 6; k++) held.l[k] = held.m[k] = 0;
            rows = count;
        }
        // Writing an accumulator costs more than reading one, and most nodes never have a child that asks. So a node does not keep
        // its own: when a second child asks and the parent is not there, the parent's is made and kept on the way.
        const int way = child && before[q] == ctx[q] ? net_rows(from, parent) : 255;
        const bool via = again && rows > step && way + step <= rows + 2;
        const int place = NF_MAIN + (int)(((ctx[q] & 255) * 5 + (ctx[q] >> 8) * 3 + ((ctx[q] & 255) >> 4)) % NF_EXTRA);  // by king block
        if (via) {
            acc_move(held, net.ft, from, parent, q, ctx[q], lane);
            from = parent;
            const int keep = way >= NF_FAR ? place : (ply - 1) & (NF_MAIN - 1);
            const bool kept = NT_WRITE && acc_save(held, acc_out + (keep * 2 + q) * NF_SIDE + lane);
#ifndef NET_TEST
            if (lane == 0 && kept) { head->at[q][keep] = parent; head->ctx[q][keep] = ctx[q]; }
#endif
            rows = way + step;
        }
        acc_move(held, net.ft, from, pos, q, ctx[q], lane);
        if (rows >= NF_FAR && !via) {
            const bool kept = NT_WRITE && acc_save(held, acc_out + (place * 2 + q) * NF_SIDE + lane);
#ifndef NET_TEST
            if (lane == 0 && kept) { head->at[q][place] = pos; head->ctx[q][place] = ctx[q]; }
#endif
        }
        rows_all += rows;
        vias += via; each[q] = rows;
        const int p = q ^ stm;  // 0: the side to move
        uint mask = 0;  // which of this thread's 24 pairs are not zero
        NT_FULL
        for (int r = 0; r < 3; r++) {
            const uint4 b0 = net.bias[r * 64 + lane], b1 = net.bias[r * 64 + 32 + lane];
            const short4 l0 = (held.l[2 * r] << NET_SHIFT) + as_type<short4>(b0.xy), l1 = (held.l[2 * r + 1] << NET_SHIFT) + as_type<short4>(b0.zw),
                         m0 = (held.m[2 * r] << NET_SHIFT) + as_type<short4>(b1.xy), m1 = (held.m[2 * r + 1] << NET_SHIFT) + as_type<short4>(b1.zw);
            const ushort4 cl0 = ushort4(clamp(l0, 0, 255)), cl1 = ushort4(clamp(l1, 0, 255)), cm0 = ushort4(clamp(m0, 0, 255)), cm1 = ushort4(clamp(m1, 0, 255));
#if NET_LINEAR
            device const uint4* ow = net.out_w + ((bucket * 2 + p) * 3 + r) * 64 + lane;
            const uint4 o0 = ow[0], o1 = ow[32];
            const int4 la = int4(cl0) * int4(as_type<short4>(o0.xy)) * int4(cl0) + int4(cl1) * int4(as_type<short4>(o0.zw)) * int4(cl1) +
                            int4(cm0) * int4(as_type<short4>(o1.xy)) * int4(cm0) + int4(cm1) * int4(as_type<short4>(o1.zw)) * int4(cm1);
            lin += la.x + la.y + la.z + la.w;
#endif
            const uint x0 = as_type<uint>(uchar4((cl0 * cm0 + ushort(256)) >> 9)), x1 = as_type<uint>(uchar4((cl1 * cm1 + ushort(256)) >> 9));  // up to 127
            pairs[lane * 6 + 2 * r] = x0; pairs[lane * 6 + 2 * r + 1] = x1;
            // the top bit of each byte that is not zero, then the four side by side
            mask |= ((((x0 + 0x7f7f7f7fu) & 0x80808080u) >> 7) * 0x01020408u >> 24 & 15) << (8 * r);
            mask |= ((((x1 + 0x7f7f7f7fu) & 0x80808080u) >> 7) * 0x01020408u >> 24 & 15) << (8 * r + 4);
        }
        // The non-zero pairs of the whole group, in one list.
        const uint found = popcount(mask), total = simd_sum(found);
        for (uint at = simd_prefix_exclusive_sum(found); mask; mask &= mask - 1) share[at++] = (ushort)(lane * 24 + ctz(mask));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device const W1* w1 = net.w1 + (bucket * 2 + p) * 768 * (NET_H1 / 4);
        for (uint i = lane; i < total && !(NT_CUT & 1); i += 32) {
            const uint e = share[i], who = e / 24, bit = e % 24;
            const short x = ((threadgroup const uchar*)pairs)[e];
            device const W1* w = w1 + (((bit >> 3) * 32 + who) * 8 + (bit & 7)) * (NET_H1 / 4);
            NT_FULL
            for (int g = 0; g < NET_H1 / 4; g++) z[g] += int4(x * short4(w[g]));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device const float* t = net.tail + bucket * (NET_H1 + NET_H1 * 32 + 65);
    const float inv = 1.0f / (float)(65025.0f / 512.0f * 64.0f);
    float z2 = t[NET_H1 + NET_H1 * 32 + lane], straight = 0;
    NT_FULL
    for (int g = 0; g < NET_H1 / 4; g++) {
        const float4 c = float4(NT_CUT & 8 ? z[g] : simd_sum(z[g])) * inv + float4(t[4 * g], t[4 * g + 1], t[4 * g + 2], t[4 * g + 3]);
        NT_FULL
        for (int k = 0; k < 4; k++) {
            if (4 * g + k == NET_SKIP) straight = c[k];
            const float x = c[k] < 0.0f ? 0.0f : c[k] > 1.0f ? 1.0f : c[k], u = x * x;
            if (u != 0.0f) z2 += t[NET_H1 + (4 * g + k) * 32 + lane] * u;  // the same branch in the whole group
        }
    }
    const float x = z2 < 0.0f ? 0.0f : z2 > 1.0f ? 1.0f : z2;
    float u3 = t[NET_H1 + NET_H1 * 32 + 32 + lane] * (x * x);
    for (ushort off = 16; off; off >>= 1) u3 += simd_shuffle_xor(u3, off);
    int share_low = 0, share_high = 0;
#if NET_LINEAR
    share_low = simd_sum(lin & 0xffff); share_high = simd_sum(lin >> 16);
#endif
    int value = 0;
    if (!lane) {
        float top = t[NET_H1 + NET_H1 * 32 + 64] + u3;
        if (NET_SKIP >= 0) top += straight;
        const long all = ((long)share_high << 16) + share_low;
        value = round_eval((int)(all / 255), net.info.scale[bucket], net.info.out_b[bucket], top, as_type<uint>(top));
    }
#ifndef NET_TEST
    if (child && !lane && !again) head->seen[(ply - 1) & 7] = parent_key;
#endif
#ifdef NT_COUNT  // instead of the value: how many sides took NT_COUNT rows, 100: rows in all, 200: through the parent, 300: from nothing
    return NT_COUNT == 100 ? rows_all : NT_COUNT == 200 ? vias : NT_COUNT == 300 ? (bests[0] >> 8 == 255) + (bests[1] >> 8 == 255) : (each[0] == NT_COUNT) + (each[1] == NT_COUNT);
#endif
    return value;
}
