// A real-shaped NNUE-style net for cost measurement: 768 inputs -> NETW per perspective
// (incrementally updated int16 accumulators) -> clipped ReLU [0,255] -> 2*NETW dot product.
// Weights are pseudo-random (cost only). Same integer arithmetic on CPU (NEON) and GPU.
// Weight buffer layout (int16): W1[768][NETW], b1[NETW], W2[2][NETW].
// With REAL_NET the weights are a trained net as tools/nnue-trainer writes it for
// (768 -> NETW)x2 -> 8: squared clipped ReLU, 8 output buckets by piece count, then
// W2[8][2][NETW] and 8 output biases. The net is then the whole evaluation.
#ifndef NET_HDR
#define NET_HDR
#ifndef NETW
#define NETW 0
#endif
#if NETW > 0
#define NET_ACC_STRIDE ((S_MAXPLY + 2) * 2 * NETW)   // int16 per lane
#define NET_W1 0
#define NET_B1 (768 * NETW)
#define NET_W2 (768 * NETW + NETW)
#ifdef REAL_NET
#define NET_OB (NET_W2 + 16 * NETW)
#define NET_WSIZE (NET_OB + 8)
// the request's side-to-move field also carries the output bucket
#define NET_STM(p) ((p).stm | (((POPC((p).col[0] | (p).col[1]) - 2) * 8 / 32) << 1))
#define NET_OUT(stm) (NET_W2 + ((stm) >> 1) * 2 * NETW)
#define NET_ACT(c, w) ((c) * (w) * (c))
#else
#define NET_WSIZE (768 * NETW + 3 * NETW)
#define NET_STM(p) ((p).stm)
#define NET_OUT(stm) NET_W2
#define NET_ACT(c, w) ((c) * (w))
#endif

INL u32 feat_idx(int persp, int pt, int col, int sq) {
    return (u32)(((col == persp ? 0 : 6) + pt) * 64 + (persp == 0 ? sq : (sq ^ 56)));
}
// A move changes up to 4 features: entries sq | pt<<6 | col<<9 | add<<10, two per word.
INL u32 pack_e(int pt, int col, int sq, int add) { return (u32)(sq | (pt << 6) | (col << 9) | (add << 10)); }
INL void move_deltas(const TH Pos& p, u16 m, TH u32& lo, TH u32& hi, TH u32& n) {
    int us = p.stm, them = us ^ 1, from = MV_FROM(m), to = MV_TO(m), fl = MV_FL(m);
    int pt = piece_at(p, from);
    u32 e[4]; u32 k = 0;
    e[k++] = pack_e(pt, us, from, 0);
    if (fl == 5) e[k++] = pack_e(PAWN, them, us == 0 ? to - 8 : to + 8, 0);
    else if (fl == 4 || fl >= 12) e[k++] = pack_e(piece_at(p, to), them, to, 0);
    e[k++] = pack_e(fl >= 8 ? (fl & 3) + 1 : pt, us, to, 1);
    if (fl == 2) { e[k++] = pack_e(ROOK, us, to + 1, 0); e[k++] = pack_e(ROOK, us, to - 1, 1); }
    else if (fl == 3) { e[k++] = pack_e(ROOK, us, to - 2, 0); e[k++] = pack_e(ROOK, us, to + 1, 1); }
    for (u32 i = k; i < 4; i++) e[i] = 0;
    lo = e[0] | (e[1] << 16); hi = e[2] | (e[3] << 16); n = k;
}
// child = parent +- feature rows, for elements h0, h0+hstep, ... (both perspectives)
template <class AP, class WP>
INL void acc_apply_range(AP par, AP chi, WP W, u32 lo, u32 hi, u32 n, u32 h0, u32 hstep) {
    for (int p = 0; p < 2; p++) {
        u32 fi[4]; int sg[4];
        for (u32 i = 0; i < n; i++) {
            u32 e = i == 0 ? (lo & 0xFFFF) : i == 1 ? (lo >> 16) : i == 2 ? (hi & 0xFFFF) : (hi >> 16);
            fi[i] = feat_idx(p, (e >> 6) & 7, (e >> 9) & 1, e & 63); sg[i] = (e >> 10) & 1 ? 1 : -1;
        }
        for (u32 h = h0; h < NETW; h += hstep) {
            int v = par[p * NETW + h];
            for (u32 i = 0; i < n; i++) v += sg[i] * (int)W[NET_W1 + fi[i] * NETW + h];
            chi[p * NETW + h] = (short)v;
        }
    }
}
// Fused: child = parent +- rows and the net dot product of the child, in one pass over h.
template <class AP, class WP>
INL int acc_apply_dot_range(AP par, AP chi, WP W, u32 lo, u32 hi, u32 n, int stm, u32 h0, u32 hstep) {
    u32 fi[2][4]; int sg[4];
    for (int p = 0; p < 2; p++)
        for (u32 i = 0; i < n; i++) {
            u32 e = i == 0 ? (lo & 0xFFFF) : i == 1 ? (lo >> 16) : i == 2 ? (hi & 0xFFFF) : (hi >> 16);
            fi[p][i] = feat_idx(p, (e >> 6) & 7, (e >> 9) & 1, e & 63); sg[i] = (e >> 10) & 1 ? 1 : -1;
        }
    int s = 0;
    for (u32 h = h0; h < NETW; h += hstep)
        for (int p = 0; p < 2; p++) {
            int v = par[p * NETW + h];
            for (u32 i = 0; i < n; i++) v += sg[i] * (int)W[NET_W1 + fi[p][i] * NETW + h];
            chi[p * NETW + h] = (short)v;
            int c = v < 0 ? 0 : v > 255 ? 255 : v;
            s += NET_ACT(c, (int)W[NET_OUT(stm) + (p == (stm & 1) ? 0 : NETW) + h]);
        }
    return s;
}
template <class AP, class WP>
INL int net_dot_range(AP acc, int stm, WP W, u32 h0, u32 hstep) {
    int s = 0;
    for (u32 h = h0; h < NETW; h += hstep) {
        int a = acc[(stm & 1) * NETW + h], b = acc[((stm & 1) ^ 1) * NETW + h];
        a = a < 0 ? 0 : a > 255 ? 255 : a; b = b < 0 ? 0 : b > 255 ? 255 : b;
        s += NET_ACT(a, (int)W[NET_OUT(stm) + h]) + NET_ACT(b, (int)W[NET_OUT(stm) + NETW + h]);
    }
    return s;
}
template <class WP>
INL int net_term(int sum, int stm, WP W) {
#ifdef REAL_NET
    int v = (sum / 255 + (int)W[NET_OB + (stm >> 1)]) * 400 / (255 * 64);
    return v < -20000 ? -20000 : v > 20000 ? 20000 : v;
#else
    int v = sum >> 6; return v < -128 ? -128 : v > 128 ? 128 : v;
#endif
}
#ifdef __METAL_VERSION__
// Four int16 per load. One loop for all request types (no divergence between them): type 1
// updates, 2 evaluates the current ply, 3 does both. Elements h = h0, h0+hstep, ... in units of 4.
#ifndef NET_MODE
#define NET_MODE 1   // 0 cooperative scalar, 1 cooperative vector, 2 lane-local vector
#endif
INL int net_vec_range(device short* par, device short* chi, const device short* W, u32 type, u32 lo, u32 hi, u32 n, int stm, u32 h0, u32 hstep) {
    const device short4* row[2][4]; short sg[4] = {0, 0, 0, 0};
    for (u32 i = 0; i < 4; i++) {
        u32 e = i == 0 ? (lo & 0xFFFF) : i == 1 ? (lo >> 16) : i == 2 ? (hi & 0xFFFF) : (hi >> 16);
        if (type != 2 && i < n) sg[i] = (e >> 10) & 1 ? 1 : -1;
        for (int p = 0; p < 2; p++)
            row[p][i] = (const device short4*)(W + NET_W1 + (i < n ? feat_idx(p, (e >> 6) & 7, (e >> 9) & 1, e & 63) : 0u) * NETW);
    }
    u32 cnt = type == 2 ? 0u : n;
    bool write = type != 2;
    int4 s = int4(0);
    for (u32 h = h0; h < NETW / 4; h += hstep)
        for (int p = 0; p < 2; p++) {
            short4 v = ((const device short4*)(par + p * NETW))[h];
            v += row[p][0][h] * sg[0];
            v += row[p][1][h] * sg[1];
            if (cnt > 2) { v += row[p][2][h] * sg[2]; v += row[p][3][h] * sg[3]; }
            if (write) ((device short4*)(chi + p * NETW))[h] = v;
            short4 c = clamp(v, short4(0), short4(255));
            int4 x = int4(c);
            int4 w = x * int4(((const device short4*)(W + NET_OUT(stm) + (p == (stm & 1) ? 0 : NETW)))[h]);
#ifdef REAL_NET
            w *= x;
#endif
            s += w;
        }
    return s.x + s.y + s.z + s.w;
}
#endif
#ifdef GPU_CUDA
// Eight accumulator values (chunk c, both perspectives) with 16-byte loads and stores. A warp serves one
// request, thread j taking chunks j, j + 32, ...: its 32 loads of a row are then 512 contiguous bytes, where
// a thread per request with 16-bit loads touched 32 unrelated places (32 bytes moved for each 2 used).
INL void net_refresh8(short* acc, const short* W, const Pos& p, u32 c) {  // chunk c of the root accumulator
    u32 h = c * 8;
    for (int pr = 0; pr < 2; pr++) {
        int4 v = *(const int4*)(W + NET_B1 + h);
        int e[8] = {(short)v.x, v.x >> 16, (short)v.y, v.y >> 16, (short)v.z, v.z >> 16, (short)v.w, v.w >> 16};
        for (int col = 0; col < 2; col++)
            for (int pt = 0; pt < 6; pt++) {
                u64 b = p.bb[pt] & p.col[col];
                while (b) {
                    int sq = CTZ(b); b &= b - 1;
                    int4 r = *(const int4*)(W + NET_W1 + feat_idx(pr, pt, col, sq) * NETW + h);
                    e[0] += (short)r.x; e[1] += r.x >> 16; e[2] += (short)r.y; e[3] += r.y >> 16;
                    e[4] += (short)r.z; e[5] += r.z >> 16; e[6] += (short)r.w; e[7] += r.w >> 16;
                }
            }
        int4 out;
        out.x = (int)((e[0] & 0xFFFF) | ((u32)e[1] << 16)); out.y = (int)((e[2] & 0xFFFF) | ((u32)e[3] << 16));
        out.z = (int)((e[4] & 0xFFFF) | ((u32)e[5] << 16)); out.w = (int)((e[6] & 0xFFFF) | ((u32)e[7] << 16));
        *(int4*)(acc + pr * NETW + h) = out;
    }
}
INL int net_chunk8(short* par, short* chi, const short* W, u32 type, u32 lo, u32 hi, u32 n, int stm, u32 c) {
    u32 h = c * 8;
    int s = 0;
    for (int p = 0; p < 2; p++) {
        int4 v = *(const int4*)(par + p * NETW + h);
        int e[8] = {(short)v.x, v.x >> 16, (short)v.y, v.y >> 16, (short)v.z, v.z >> 16, (short)v.w, v.w >> 16};
        if (type != 2) {
            for (u32 i = 0; i < n; i++) {
                u32 d = i == 0 ? (lo & 0xFFFF) : i == 1 ? (lo >> 16) : i == 2 ? (hi & 0xFFFF) : (hi >> 16);
                int4 r = *(const int4*)(W + NET_W1 + feat_idx(p, (d >> 6) & 7, (d >> 9) & 1, d & 63) * NETW + h);
                int sg = (d >> 10) & 1 ? 1 : -1;
                e[0] += sg * (short)r.x; e[1] += sg * (r.x >> 16); e[2] += sg * (short)r.y; e[3] += sg * (r.y >> 16);
                e[4] += sg * (short)r.z; e[5] += sg * (r.z >> 16); e[6] += sg * (short)r.w; e[7] += sg * (r.w >> 16);
            }
            int4 out;
            out.x = (int)((e[0] & 0xFFFF) | ((u32)e[1] << 16)); out.y = (int)((e[2] & 0xFFFF) | ((u32)e[3] << 16));
            out.z = (int)((e[4] & 0xFFFF) | ((u32)e[5] << 16)); out.w = (int)((e[6] & 0xFFFF) | ((u32)e[7] << 16));
            *(int4*)(chi + p * NETW + h) = out;
        }
        if (type != 1) {
            int4 w = *(const int4*)(W + NET_OUT(stm) + (p == (stm & 1) ? 0 : NETW) + h);
            int k[8] = {(short)w.x, w.x >> 16, (short)w.y, w.y >> 16, (short)w.z, w.z >> 16, (short)w.w, w.w >> 16};
            for (int j = 0; j < 8; j++) {
                int a = e[j] < 0 ? 0 : e[j] > 255 ? 255 : e[j];
                s += NET_ACT(a, k[j]);
            }
        }
    }
    return s;
}
#endif
template <class AP, class WP>
INL void net_refresh(AP acc, WP W, const TH Pos& p) {  // full recompute (lane-serial)
    for (int pr = 0; pr < 2; pr++)
        for (u32 h = 0; h < NETW; h++) acc[pr * NETW + h] = W[NET_B1 + h];
    for (int c = 0; c < 2; c++) for (int pt = 0; pt < 6; pt++) {
        u64 b = p.bb[pt] & p.col[c];
        while (b) {
            int sq = CTZ(b); b &= b - 1;
            for (int pr = 0; pr < 2; pr++) {
                u32 f = feat_idx(pr, pt, c, sq);
                for (u32 h = 0; h < NETW; h++) acc[pr * NETW + h] += W[NET_W1 + f * NETW + h];
            }
        }
    }
}
#ifndef DEVICE_BUILD
#include <vector>
static inline std::vector<short> make_weights() {  // deterministic pseudo-random weights
    std::vector<short> w(NET_WSIZE);
    for (size_t i = 0; i < w.size(); i++) {
        u64 r = mix64((u64)i + 77);
        if (i < (size_t)NET_B1) w[i] = (short)((int)(r % 65) - 32);
        else if (i < (size_t)NET_W2) w[i] = (short)((int)(r % 129) - 64);
        else w[i] = (short)((int)(r % 33) - 16);
    }
    return w;
}
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
// CPU fast paths (NEON), bit-identical to the scalar range functions.
#if defined(__ARM_NEON) && !defined(NET_SCALAR)
static_assert(NETW % 32 == 0, "NEON paths work in blocks of 32");
// One perspective, 32 values (4 registers) per step; the add/sub counts are compile-time.
template <int NS, int NA>
static inline void acc_rows_neon(const short* par, short* chi, const short* const* sub, const short* const* add) {
    for (u32 h = 0; h < NETW; h += 32) {
        int16x8x4_t v = vld1q_s16_x4(par + h);
        for (int i = 0; i < NS; i++) { int16x8x4_t r = vld1q_s16_x4(sub[i] + h); for (int k = 0; k < 4; k++) v.val[k] = vsubq_s16(v.val[k], r.val[k]); }
        for (int i = 0; i < NA; i++) { int16x8x4_t r = vld1q_s16_x4(add[i] + h); for (int k = 0; k < 4; k++) v.val[k] = vaddq_s16(v.val[k], r.val[k]); }
        vst1q_s16_x4(chi + h, v);
    }
}
#endif
static inline void acc_apply_cpu(const short* par, short* chi, const short* W, u32 lo, u32 hi, u32 n) {
#if defined(__ARM_NEON) && !defined(NET_SCALAR)
    if (!n) { for (u32 h = 0; h < 2 * NETW; h++) chi[h] = par[h]; return; }  // null move
    for (int p = 0; p < 2; p++) {
        const short *sub[2], *add[2]; int ns = 0, na = 0;
        for (u32 i = 0; i < n; i++) {
            u32 e = i == 0 ? (lo & 0xFFFF) : i == 1 ? (lo >> 16) : i == 2 ? (hi & 0xFFFF) : (hi >> 16);
            const short* row = W + NET_W1 + feat_idx(p, (e >> 6) & 7, (e >> 9) & 1, e & 63) * NETW;
            if ((e >> 10) & 1) add[na++] = row; else sub[ns++] = row;
        }
        const short* a = par + p * NETW; short* c = chi + p * NETW;
        if (ns == 1) acc_rows_neon<1, 1>(a, c, sub, add);        // quiet move, promotion
        else if (na == 1) acc_rows_neon<2, 1>(a, c, sub, add);   // capture
        else acc_rows_neon<2, 2>(a, c, sub, add);                // castling
    }
#else
    acc_apply_range(par, chi, W, lo, hi, n, 0u, 1u);
#endif
}
static inline int net_dot_cpu(const short* acc, int stm, const short* W) {
#if defined(__ARM_NEON) && !defined(NET_SCALAR)
    const int16x8_t z = vdupq_n_s16(0), m = vdupq_n_s16(255);
    int32x4_t s[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};  // independent chains
    for (int side = 0; side < 2; side++) {
        const short* a = acc + ((stm & 1) ^ side) * NETW; const short* w = W + NET_OUT(stm) + side * NETW;
        for (u32 h = 0; h < NETW; h += 16) {
            int16x8_t x = vminq_s16(vmaxq_s16(vld1q_s16(a + h), z), m), y = vminq_s16(vmaxq_s16(vld1q_s16(a + h + 8), z), m);
            int16x8_t wx = vld1q_s16(w + h), wy = vld1q_s16(w + h + 8);
#ifdef REAL_NET
            wx = vmulq_s16(wx, x); wy = vmulq_s16(wy, y);  // fits int16: |w| <= 127 and x <= 255
#endif
            s[0] = vmlal_s16(s[0], vget_low_s16(x), vget_low_s16(wx)); s[1] = vmlal_high_s16(s[1], x, wx);
            s[2] = vmlal_s16(s[2], vget_low_s16(y), vget_low_s16(wy)); s[3] = vmlal_high_s16(s[3], y, wy);
        }
    }
    return vaddvq_s32(vaddq_s32(vaddq_s32(s[0], s[1]), vaddq_s32(s[2], s[3])));
#else
    return net_dot_range(acc, stm, W, 0u, 1u);
#endif
}
#endif
#else
#define NET_ACC_STRIDE 1
#endif  // NETW > 0
#endif
