// Rustduck's net for one position by one SIMD group of 32: cuda/net_fast.h for Apple's GPU, with the same result, bit for bit.
// The host sets NET_H1 (neurons of the first small layer: 16 or 32), NET_SKIP (the one added to the result as it is, -1 none),
// NET_SHIFT and NET_LINEAR (0: the net has no linear output) when it compiles this.
#pragma once
#ifndef NF_MAIN
#define NF_MAIN 4   // accumulators a side by ply (power of two)
#endif
#ifndef NF_EXTRA
#define NF_EXTRA 2  // and for positions that needed many rows, oldest replaced
#endif
#define NF_SLOTS (NF_MAIN + NF_EXTRA)
#ifndef NF_KEYED
#define NF_KEYED 1
#endif
#ifndef NF_STORE_FAR
#define NF_STORE_FAR 1
#endif
#ifndef NET_LEAF
#define NET_LEAF 1  // 0: keep every accumulator
#endif
#ifndef NF_FAR
#define NF_FAR 8
#endif
// rows from which a position goes to the extra slots
#define NF_SIDE 192 // 16-byte pieces in one side's accumulator
#define NF_STRIDE (NF_SLOTS * 2 * NF_SIDE)
struct Planes { ulong4 b; };  // q0, q1, q2, blk
struct Head { ulong4 at[2][NF_SLOTS]; uint ctx[2][NF_SLOTS]; uint next[2], pad[2]; };  // all bytes 0xff at the start
struct NetInfo { int out_b[8]; int scale[8]; uchar side[2][104], count[40], block[8][64]; };

struct Net {
    device const uint4* ft;       // [rows][3][32]
    device const uint4* bias;     // [3][2][32]
    device const uint4* out_w;    // [8][2][3][2][32]
    device const short4* w1;      // [8][2][768 pairs][NET_H1 / 4]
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
INL u64 net_changed(ulong4 a, ulong4 b) { const ulong4 d = a ^ b; return d.x | d.y | d.z | d.w; }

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

INL int net_evaluate(thread const Net& net, ulong4 pos, int stm, int ply, device const uint4* acc, device uint4* acc_out, int cut, int hm, device Head* head, threadgroup uint* share, uint lane) {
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
    const uint bests[2] = {simd_min(side ? 0xff00u : best), simd_min(side ? best : 0xff00u)};
    const uint4 old_a = as_type<uint4>(old.xy), old_b = as_type<uint4>(old.zw);
    int4 z[NET_H1 / 4];
    for (int k = 0; k < NET_H1 / 4; k++) z[k] = 0;
    int lin = 0, keeps[2], rows_all = 0;
    bool far_[2];
    uint4 held[2][6];  // both accumulators, until the value says whether they are worth keeping
    for (int q = 0; q < 2; q++) {
        const int slot = bests[q] & 255;
        int rows = bests[q] >> 8;
        device const uint4* src = net.bias;
        ulong4 from = 0;
        if (rows != 255) {
            src = acc + (slot * 2 + q) * NF_SIDE;
            const ushort t = q * 16 + slot;
            from = ulong4(as_type<ulong2>(simd_shuffle(old_a, t)), as_type<ulong2>(simd_shuffle(old_b, t)));
        } else rows = count;
        const u64 d = net_changed(pos, from);
        u64 add = d & occ, sub = d & (from.x | from.y | from.z);
        const short offset = (short)(-((128 * POPC(add) + 127 * POPC(sub)) << NET_SHIFT));
        uint4 even[3] = {0, 0, 0}, odd[3] = {0, 0, 0};
        const uint base = (ctx[q] & 255) * 768, flip = (q ? 56 : 0) ^ (ctx[q] & 256 ? 7 : 0);
        while (add | sub) {
            const bool plus = add != 0;
            const u64 b = plus ? add : sub;
            const ulong4 p = plus ? pos : from;
            const uint bias = plus ? 0x80808080u : 0x7f7f7f7fu;
            const int sq = CTZ(b);
            if (plus) add &= add - 1; else sub &= sub - 1;
            const uint kind = ((uint)(p.x >> sq) & 1) + 2 * ((uint)(p.y >> sq) & 1) + 4 * ((uint)(p.z >> sq) & 1) - 1;
            const uint f = base + (((uint)(p.w >> sq) & 1) == (uint)q ? 0 : 384) + kind * 64 + ((uint)sq ^ flip);
            device const uint4* row = net.ft + (f & NT_ROWS) * 96 + lane;
            for (int r = 0; r < 3; r++) {
                const uint4 x = row[r * 32] ^ bias;
                even[r] += x & 0x00ff00ffu;
                odd[r] += (x >> 8) & 0x00ff00ffu;
            }
        }
#if NF_KEYED  // a place by king block, so that a side that comes back to a block finds its last accumulator there
        const int keep = rows >= NF_FAR && NF_EXTRA ? NF_MAIN + (int)(((ctx[q] & 255) * 5 + (ctx[q] >> 8) * 3 + ((ctx[q] & 255) >> 4)) % NF_EXTRA) : ply & (NF_MAIN - 1);
#else
        const int keep = rows >= NF_FAR && NF_EXTRA ? NF_MAIN + (int)((head->next[q] + 1) % (NF_EXTRA ? NF_EXTRA : 1)) : ply & (NF_MAIN - 1);
#endif
        far_[q] = NF_STORE_FAR && rows >= NF_FAR;
        keeps[q] = keep;
        rows_all += rows;
        const int p = q ^ stm;  // 0: the side to move
        ushort4 xs[6];
        uint found = 0;
        for (int r = 0; r < 3; r++) {
            const uint4 a0 = src[r * 64 + lane], a1 = src[r * 64 + 32 + lane];
            const uint4 e = even[r] << NET_SHIFT, o = odd[r] << NET_SHIFT;  // no carry between halves: at most 33 rows of 255 fit
            const short4 l0 = as_type<short4>(a0.xy) + as_type<short4>(uint2(e.x, o.x)) + offset, l1 = as_type<short4>(a0.zw) + as_type<short4>(uint2(e.y, o.y)) + offset;
            const short4 m0 = as_type<short4>(a1.xy) + as_type<short4>(uint2(e.z, o.z)) + offset, m1 = as_type<short4>(a1.zw) + as_type<short4>(uint2(e.w, o.w)) + offset;
            held[q][2 * r] = uint4(as_type<uint2>(l0), as_type<uint2>(l1));
            held[q][2 * r + 1] = uint4(as_type<uint2>(m0), as_type<uint2>(m1));
            const ushort4 cl0 = ushort4(clamp(l0, 0, 255)), cl1 = ushort4(clamp(l1, 0, 255)), cm0 = ushort4(clamp(m0, 0, 255)), cm1 = ushort4(clamp(m1, 0, 255));
#if NET_LINEAR
            device const uint4* ow = net.out_w + ((bucket * 2 + p) * 3 + r) * 64 + lane;
            const uint4 o0 = ow[0], o1 = ow[32];
            const int4 la = int4(cl0) * int4(as_type<short4>(o0.xy)) * int4(cl0) + int4(cl1) * int4(as_type<short4>(o0.zw)) * int4(cl1) +
                            int4(cm0) * int4(as_type<short4>(o1.xy)) * int4(cm0) + int4(cm1) * int4(as_type<short4>(o1.zw)) * int4(cm1);
            lin += la.x + la.y + la.z + la.w;
#endif
            xs[2 * r] = (cl0 * cm0 + ushort(256)) >> 9;
            xs[2 * r + 1] = (cl1 * cm1 + ushort(256)) >> 9;
            for (int k = 0; k < 4; k++) found += (xs[2 * r][k] != 0) + (xs[2 * r + 1][k] != 0);
        }
        // The non-zero pairs of the whole group, in one list.
        uint at = simd_prefix_exclusive_sum(found);
        const uint total = simd_sum(found);
        for (int r = 0; r < 6; r++)
            for (int t = 0; t < 4; t++) {
                const uint x = xs[r][t];
                if (x) share[at++] = (((r >> 1) * 32 + lane) * 8 + (r & 1) * 4 + t) << 8 | x;
            }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device const short4* w1 = net.w1 + (bucket * 2 + p) * 768 * (NET_H1 / 4);
        for (uint i = lane; i < total; i += 32) {
            const uint e = share[i];
            const int x = e & 255;
            device const short4* w = w1 + (e >> 8) * (NET_H1 / 4);
            for (int g = 0; g < NET_H1 / 4; g++) z[g] += x * int4(w[g]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device const float* t = net.tail + bucket * (NET_H1 + NET_H1 * 32 + 65);
    const float inv = 1.0f / (float)(65025.0f / 512.0f * 64.0f);
    float z2 = t[NET_H1 + NET_H1 * 32 + lane], straight = 0;
    for (int g = 0; g < NET_H1 / 4; g++) {
        const float4 c = float4(simd_sum(z[g])) * inv + float4(t[4 * g], t[4 * g + 1], t[4 * g + 2], t[4 * g + 3]);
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
    // Writing the accumulators costs more memory traffic than reading them. A node whose value ends it has no children, and any other
    // position the lane still holds serves as well as the parent, for a few rows more.
    const bool leaf = NET_LEAF && simd_broadcast_first(rg::scale_eval(value, hm)) >= cut;
    if (NT_WRITE)
        for (int q = 0; q < 2; q++) {
            if (leaf && !far_[q]) continue;
            device uint4* dst = acc_out + (keeps[q] * 2 + q) * NF_SIDE + lane;
            for (int r = 0; r < 6; r++) dst[r * 32] = held[q][r];
#ifndef NET_TEST
            if (lane == 0) {
                head->at[q][keeps[q]] = pos;
                head->ctx[q][keeps[q]] = ctx[q];
                if (keeps[q] >= NF_MAIN) head->next[q] = keeps[q] - NF_MAIN;
            }
#endif
        }
#ifdef NT_COUNT  // instead of the value: 1 rows added, 2 sides built from nothing, 3 kept
    return NT_COUNT == 1 ? rows_all : NT_COUNT == 2 ? (bests[0] >> 8 == 255) + (bests[1] >> 8 == 255) : !leaf;
#endif
    return value;
}
