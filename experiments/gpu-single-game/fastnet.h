// The shipped net on the CPU, fast enough to serve a simulated card: accumulators kept a lane and changed by the
// difference of two positions, and only the head weights of inputs that are not zero. Same values as rn::evaluate.
#pragma once
#include <arm_neon.h>
struct Acc { u64 q0, q1, q2, blk; u32 ctx; bool ok; alignas(16) int16_t v[rn::H]; };
struct FastNet {
    const rn::Net& net;
    std::vector<int8_t> by_input;  // [bucket][input][neuron]
    float* feat = nullptr;  // when set: the 1,536 inputs of the head go here as well
    u64 rows = 0, evals = 0, rebuilt = 0;
    explicit FastNet(const rn::Net& n) : net(n), by_input((size_t)rn::OUT * rn::H * rn::H1) {
        for (int b = 0; b < rn::OUT; b++) for (int k = 0; k < rn::H1; k++) for (int i = 0; i < rn::H; i++)
            by_input[((size_t)b * rn::H + i) * rn::H1 + k] = n.w1[((size_t)b * rn::H1 + k) * rn::H + i];
    }
    static int distance(const Acc& a, const rg::BPos& p) {
        return POPC((a.q0 ^ p.q0) | (a.q1 ^ p.q1) | (a.q2 ^ p.q2) | (a.blk ^ p.blk));
    }
    void update(int16_t* dst, const int16_t* src, const u32* add, int na, const u32* sub, int ns) {
        const int8_t* r[72];
        for (int i = 0; i < na; i++) r[i] = net.ft + (size_t)add[i] * rn::H;
        for (int i = 0; i < ns; i++) r[na + i] = net.ft + (size_t)sub[i] * rn::H;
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
            const u32 ctx = rn::context(persp, CTZ(of[persp][5]), faced);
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
        return rn::finish(net, bucket, vaddvq_s64(lin), z1);
    }
};
