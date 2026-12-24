// The shipped net on the CPU, fast enough to serve a simulated card: accumulators kept a lane and changed by the
// difference of two positions, and only the head weights of inputs that are not zero. Same values as rn::evaluate.
#pragma once
#include "../gpu-search/cuda/netgen.h"
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
struct Acc { u64 q0, q1, q2, blk; u32 ctx; bool ok; alignas(16) int16_t v[rn::H]; };
// Loads a net of any of our king layouts: "FILE" (the net of engine e9f66702, layout s4) or "FILE:LAYOUT", such as a+skip.
struct AnyNet {
    ng::HostNet h;
    rn::Net net;
    static std::string part(const std::string& s, bool layout) {
        const size_t c = s.rfind(':');
        return c == std::string::npos ? (layout ? "s4" : s) : layout ? s.substr(c + 1) : s.substr(0, c);
    }
    explicit AnyNet(const std::string& spec) : h(part(spec, false), part(spec, true)) {
        if (h.wide) { fprintf(stderr, "8-bit rows only\n"); exit(1); }
        net.ft = h.rows8.data(); net.ft_b = h.ft_b.data(); net.out_w = h.out_w.data(); net.w1 = h.w1.data(); net.tail = h.tail.data();
        net.shift = h.shift;
        for (int b = 0; b < rn::OUT; b++) { net.out_b[b] = h.out_b[b]; net.out_scale[b] = h.out_scale[b]; }
    }
};
struct FastNet {
    const rn::Net& net;
    const ng::Layout& lay;
    int skip;
    std::vector<int8_t> by_input;  // [bucket][input][neuron]
    float* feat = nullptr;  // when set: the 1,536 inputs of the head go here as well
    u64 rows = 0, evals = 0, rebuilt = 0;
    explicit FastNet(const AnyNet& a) : net(a.net), lay(a.h.lay), skip(a.h.skip_from), by_input((size_t)rn::OUT * rn::H * rn::H1) {
        for (int b = 0; b < rn::OUT; b++) for (int k = 0; k < rn::H1; k++) for (int i = 0; i < rn::H; i++)
            by_input[((size_t)b * rn::H + i) * rn::H1 + k] = net.w1[((size_t)b * rn::H1 + k) * rn::H + i];
    }
    static int distance(const Acc& a, const rg::BPos& p) {
        return POPC((a.q0 ^ p.q0) | (a.q1 ^ p.q1) | (a.q2 ^ p.q2) | (a.blk ^ p.blk));
    }
    void update(int16_t* dst, const int16_t* src, const u32* add, int na, const u32* sub, int ns) {
        const int8_t* r[72];
        for (int i = 0; i < na; i++) r[i] = net.ft + (size_t)add[i] * rn::H;
        for (int i = 0; i < ns; i++) r[na + i] = net.ft + (size_t)sub[i] * rn::H;
#ifdef __ARM_NEON
        const int16x8_t sh = vdupq_n_s16((int16_t)net.shift);
        for (int h = 0; h < rn::H; h += 32) {
            int16x8_t a = vdupq_n_s16(0), b = a, c = a, d = a;
            for (int i = 0; i < na; i++) {
                int8x16_t x = vld1q_s8(r[i] + h), y = vld1q_s8(r[i] + h + 16);
                a = vaddw_s8(a, vget_low_s8(x)); b = vaddw_high_s8(b, x); c = vaddw_s8(c, vget_low_s8(y)); d = vaddw_high_s8(d, y);
            }
            for (int i = na; i < na + ns; i++) {
                int8x16_t x = vld1q_s8(r[i] + h), y = vld1q_s8(r[i] + h + 16);
                a = vsubw_s8(a, vget_low_s8(x)); b = vsubw_high_s8(b, x); c = vsubw_s8(c, vget_low_s8(y)); d = vsubw_high_s8(d, y);
            }
            vst1q_s16(dst + h, vaddq_s16(vld1q_s16(src + h), vshlq_s16(a, sh)));
            vst1q_s16(dst + h + 8, vaddq_s16(vld1q_s16(src + h + 8), vshlq_s16(b, sh)));
            vst1q_s16(dst + h + 16, vaddq_s16(vld1q_s16(src + h + 16), vshlq_s16(c, sh)));
            vst1q_s16(dst + h + 24, vaddq_s16(vld1q_s16(src + h + 24), vshlq_s16(d, sh)));
        }
#else
        for (int h = 0; h < rn::H; h += 128) {  // plain loops: the compiler makes vectors of them
            int16_t v[128] = {0};
            for (int i = 0; i < na; i++) for (int j = 0; j < 128; j++) v[j] = (int16_t)(v[j] + r[i][h + j]);
            for (int i = na; i < na + ns; i++) for (int j = 0; j < 128; j++) v[j] = (int16_t)(v[j] - r[i][h + j]);
            for (int j = 0; j < 128; j++) dst[h + j] = (int16_t)(src[h + j] + (int16_t)(v[j] << net.shift));
        }
#endif
        rows += na + ns;
    }
    // own, other: accumulators of this lane and of its parent, `n` positions of two perspectives each
    int eval(Acc* own, const Acc* other, int n, int& turn, const rg::BPos& p) {
        evals++;
        u64 of[2][6];
        for (int c = 0; c < 2; c++) for (int k = 0; k < 6; k++) of[c][k] = rg::of_kind(p, k) & rg::side_of(p, c);
        Acc* got[2];
        const int put = turn++ % n;
        for (int persp = 0; persp < 2; persp++) {
            const u64* o = of[persp ^ 1];
            const u32 faced = 3 * POPC(o[1] | o[2]) + 5 * POPC(o[3]) + 9 * POPC(o[4]);
            const int king = persp ? CTZ(of[persp][5]) ^ 56 : CTZ(of[persp][5]);
            const u32 ctx = lay.block[lay.side[o[4] != 0][faced] + lay.count[POPC(rg::occ_of(p))]][king] | ((king & 7) >= 4 ? 256u : 0u);
            const Acc* best = nullptr;
            int d = POPC(rg::occ_of(p));
            for (int side = 0; side < 2; side++) {
                const Acc* set = side ? other : own;
                if (!set) continue;
                for (int i = 0; i < n; i++) {
                    const Acc& a = set[i * 2 + persp];
                    if (!a.ok || a.ctx != ctx) continue;
                    const int e = distance(a, p) * 3 / 2;
                    if (e < d) { d = e; best = &a; }
                }
            }
            u32 add[36], sub[36];
            int na = 0, ns = 0;
            for (int k = 0; k < 6; k++) for (int c = 0; c < 2; c++) {
                u64 now = of[c][k], was = 0;
                if (best) {
                    rg::BPos q = {};
                    q.q0 = best->q0; q.q1 = best->q1; q.q2 = best->q2; q.blk = best->blk;
                    was = rg::of_kind(q, k) & rg::side_of(q, c);
                }
                for (u64 x = now & ~was; x; x &= x - 1) add[na++] = rn::feature(ctx, persp, c, k, CTZ(x));
                for (u64 x = was & ~now; x; x &= x - 1) sub[ns++] = rn::feature(ctx, persp, c, k, CTZ(x));
            }
            if (!best) rebuilt++;
            Acc& to = own[put * 2 + persp];
            update(to.v, best ? best->v : net.ft_b, add, na, sub, ns);
            to.q0 = p.q0; to.q1 = p.q1; to.q2 = p.q2; to.blk = p.blk; to.ctx = ctx; to.ok = true;
            got[persp] = &to;
        }
        const int count = POPC(rg::occ_of(p));
        int bucket = count < 2 ? 0 : (count - 2) * rn::OUT / 32;
        if (bucket > rn::OUT - 1) bucket = rn::OUT - 1;
#ifdef __ARM_NEON
        int64x2_t lin = vdupq_n_s64(0);
        int32x4_t z[8];
        for (auto& x : z) x = vdupq_n_s32(0);
        const int16x8_t zero = vdupq_n_s16(0), top = vdupq_n_s16(255);
        for (int s = 0; s < 2; s++) {
            const int16_t* a = got[p.stm ^ s]->v;
            const int16_t* w = net.out_w + bucket * 2 * rn::H + s * rn::H;
            alignas(16) int16_t x[rn::HALF];
            for (int half = 0; half < 2; half++)
                for (int j = 0; j < rn::HALF; j += 8) {
                    const int h = half * rn::HALF + j;
                    int16x8_t v = vminq_s16(vmaxq_s16(vld1q_s16(a + h), zero), top), ww = vld1q_s16(w + h);
                    int32x4_t lo = vmull_s16(vget_low_s16(v), vget_low_s16(ww)), hi = vmull_high_s16(v, ww);
                    int32x4_t vl = vmovl_s16(vget_low_s16(v)), vh = vmovl_high_s16(v);
                    lin = vmlal_s32(lin, vget_low_s32(lo), vget_low_s32(vl)); lin = vmlal_high_s32(lin, lo, vl);
                    lin = vmlal_s32(lin, vget_low_s32(hi), vget_low_s32(vh)); lin = vmlal_high_s32(lin, hi, vh);
                    if (!half) vst1q_s16(x + j, v);
                    else {
                        int16x8_t f = vld1q_s16(x + j);
                        int32x4_t pl = vmull_s16(vget_low_s16(f), vget_low_s16(v)), ph = vmull_high_s16(f, v);
                        vst1q_s16(x + j, vcombine_s16(vrshrn_n_s32(pl, 9), vrshrn_n_s32(ph, 9)));
                    }
                }
            if (feat) for (int j = 0; j < rn::HALF; j++) feat[s * rn::HALF + j] = x[j] / 127.0f;
            const int8_t* wt = by_input.data() + ((size_t)bucket * rn::H + s * rn::HALF) * rn::H1;
            for (int j = 0; j < rn::HALF; j += 4) {
                if (!*(const u64*)(x + j)) continue;
                for (int t = j; t < j + 4; t++) {
                    if (!x[t]) continue;
                    const int8x8_t m = vdup_n_s8((int8_t)x[t]);
                    const int8_t* r = wt + (size_t)t * rn::H1;
                    for (int q = 0; q < 4; q++) {
                        const int16x8_t pr = vmull_s8(vld1_s8(r + 8 * q), m);
                        z[2 * q] = vaddw_s16(z[2 * q], vget_low_s16(pr));
                        z[2 * q + 1] = vaddw_high_s16(z[2 * q + 1], pr);
                    }
                }
            }
        }
        int32_t z1[rn::H1];
        for (int q = 0; q < 8; q++) vst1q_s32(z1 + 4 * q, z[q]);
        const int64_t linear = vaddvq_s64(lin);
#else
        int64_t linear = 0;
        int32_t z1[rn::H1] = {0};
        for (int s = 0; s < 2; s++) {
            const int16_t* a = got[p.stm ^ s]->v;
            const int16_t* w = net.out_w + bucket * 2 * rn::H + s * rn::H;
            int16_t c[rn::H], x[rn::HALF];
            for (int j = 0; j < rn::H; j++) c[j] = a[j] < 0 ? 0 : a[j] > 255 ? 255 : a[j];
            if (skip < 0) for (int j = 0; j < rn::H; j++) linear += (int64_t)((int32_t)c[j] * w[j]) * c[j];
            for (int j = 0; j < rn::HALF; j++) x[j] = (int16_t)((c[j] * c[j + rn::HALF] + 256) >> 9);
            if (feat) for (int j = 0; j < rn::HALF; j++) feat[s * rn::HALF + j] = x[j] / 127.0f;
            const int8_t* wt = by_input.data() + ((size_t)bucket * rn::H + s * rn::HALF) * rn::H1;
            for (int j = 0; j < rn::HALF; j++) {
                if (!x[j]) continue;
                const int8_t* r = wt + (size_t)j * rn::H1;
                for (int k = 0; k < rn::H1; k++) z1[k] += (int32_t)r[k] * x[j];
            }
        }
#endif
        if (skip < 0) return rn::finish(net, bucket, linear, z1);
        // without a linear output: one neuron of the first small layer is added to the result as it is
        const float* t = net.tail + bucket * rn::TAIL;
        const float *b1 = t, *w2 = t + rn::H1, *b2 = w2 + rn::H1 * rn::H2, *w3 = b2 + rn::H2, *b3 = w3 + rn::H2;
        float z2[rn::H2], u3[rn::H2];
        const float inv = 1.0f / (float)(65025.0f / 512.0f * 64.0f);
        for (int m = 0; m < rn::H2; m++) z2[m] = b2[m];
        for (int k = 0; k < skip; k++) {
            const float v = (float)z1[k] * inv + b1[k], c = v < 0 ? 0 : v > 1 ? 1 : v, u = c * c;
            if (u > 0) for (int m = 0; m < rn::H2; m++) z2[m] += w2[k * rn::H2 + m] * u;
        }
        for (int m = 0; m < rn::H2; m++) { const float c = z2[m] < 0 ? 0 : z2[m] > 1 ? 1 : z2[m]; u3[m] = w3[m] * (c * c); }
        for (int w = rn::H2 / 2; w > 0; w /= 2) for (int m = 0; m < w; m++) u3[m] += u3[m + w];
        const float head = *b3 + u3[0] + ((float)z1[skip] * inv + b1[skip]);
        const double y = ((double)net.out_b[bucket] / (255 * 64) + (double)head) * 400.0;
        double out = y < 0 ? -floor(-y + 0.5) : floor(y + 0.5);
        if (out > 20000) out = 20000;
        if (out < -20000) out = -20000;
        return (int)out / 2;
    }
};
