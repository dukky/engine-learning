// The last step of Rustduck's evaluation, which the engine does in double precision, in whole numbers, as Apple's GPU has no
// doubles: ((q / 2^k + b) / 16320 + top) * 400, rounded half away from zero, held to 20000, halved towards zero. Tested against
// doubles by metal/roundtest.cpp.
#pragma once
struct Soft { bool neg; int e; u64 m; };  // m * 2^e, m of 53 bits, or 0
INL int top_bit(u64 m) { return 63 - CLZ64(m); }
INL Soft soft_round(bool neg, int e, u64 m, bool more) {  // to 53 bits, ties to even; more: something below the last bit
    Soft r = {neg, e, m};
    if (!m) return r;
    const int s = top_bit(m) - 52;
    if (s <= 0) { r.m = m << -s; r.e = e + s; return r; }  // exact (callers with `more` give more than 54 bits)
    const u64 mid = (u64)1 << (s - 1), rest = m & ((mid << 1) - 1);
    r.m = m >> s; r.e = e + s;
    if (rest > mid || (rest == mid && (more || (r.m & 1)))) r.m++;
    if (r.m >> 53) { r.m >>= 1; r.e++; }
    return r;
}
INL Soft soft_int(int v) { return soft_round(v < 0, 0, (u64)(v < 0 ? -(long)v : (long)v), false); }
INL Soft soft_float(u32 bits) {
    const int e = (int)(bits >> 23 & 255);
    return soft_round(bits >> 31, (e ? e : 1) - 150, (bits & 0x7fffff) | (e ? 0x800000u : 0u), false);
}
INL Soft soft_div(Soft a, u32 by) {  // two steps of long division: 53 + 10 bits, then 40 more
    u64 m = a.m << 10, q = m / by, r = m % by;
    r <<= 40;
    // q * 2^40 + r / by would not fit; the quotient has at least 48 bits, so 14 more are plenty
    const u64 low = r / by, left = r % by;                 // 40 bits
    const u64 q2 = q << 12 | low >> 28;                    // q < 2^50 for by >= 2^14 / 2
    return soft_round(a.neg, a.e - 22, q2, left || (low & (((u64)1 << 28) - 1)));
}
INL Soft soft_add(Soft a, Soft b) {
    if (!a.m) return b;
    if (!b.m) return a;
    if (a.e < b.e || (a.e == b.e && a.m < b.m)) { Soft t = a; a = b; b = t; }  // |a| >= |b|, as both have 53 bits
    const int d = a.e - b.e;
    u64 x = a.m << 9, y = b.m << 9;
    bool more = false;
    if (d) {
        if (d > 62) { more = y != 0; y = 0; }
        else { more = (y & (((u64)1 << d) - 1)) != 0; y >>= d; }
    }
    // with a rest below the last bit, a difference is one less and still has a rest
    const u64 sum = a.neg == b.neg ? x + y : x - y - (more ? 1 : 0);
    if (!sum) { Soft z = {false, 0, 0}; return z; }
    return soft_round(a.neg, a.e - 9, sum, more);
}
INL Soft soft_times(Soft a, u32 by) { return soft_round(a.neg, a.e, a.m * by, false); }  // by < 2^11
INL int soft_result(Soft y) {  // floor(|y| + 0.5) and the rest
    const Soft middle = {false, -53, (u64)1 << 52};
    Soft a = y;
    a.neg = false;
    a = soft_add(a, middle);
    u64 r = !a.m || a.e <= -53 ? 0 : a.e >= 0 ? 20000 : a.m >> -a.e;
    const int v = r > 20000 ? 20000 : (int)r;
    return (y.neg ? -v : v) / 2;
}
INL int round_exact(int q, int k, int b, u32 top_bits) {
    Soft n = soft_int(q + b * (1 << k));  // q below 2^26, b of 16 bits: exact, as in doubles
    n.e -= k;
    return soft_result(soft_times(soft_add(soft_div(n, 16320), soft_float(top_bits)), 400));
}
// The same in single precision, unless the value is near a step or its parts are large and may cancel.
INL int round_eval(int q, int k, int b, float top, u32 top_bits) {
    const int n = q + b * (1 << k);
    const float approx = ((float)n / (float)(16320 << k) + top) * 400.0f;   // parts below 6,400: wrong by less than 0.002
    const float a = approx < 0 ? -approx : approx;
    if (a < 3000.0f && top < 8.0f && top > -8.0f) {
        const float h = (a + 0.5f) * 0.5f, f = floor(h);
        if (h - f > 0.002f && h - f < 0.998f) return approx < 0 ? -(int)f : (int)f;
    }
    return round_exact(q, k, b, top_bits);
}
