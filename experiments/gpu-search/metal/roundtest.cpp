// metal/round.h against the engine's doubles.
#include <cmath>
#include <cstdio>
#include "../chess.h"
#define CLZ64(x) __builtin_clzll(x)
#include "round.h"
static u64 s_ = 88172645463325252ul;
static u64 rnd() { s_ ^= s_ << 13; s_ ^= s_ >> 7; s_ ^= s_ << 17; return s_; }
static int want(int q, int k, int b, float top) {
    const double l = ((double)q * (1.0 / (1 << k)) + (double)b) / (double)(255 * 64);
    const double y = (l + (double)top) * 400.0;
    double r = y < 0 ? -std::floor(-y + 0.5) : std::floor(y + 0.5);
    if (r > 20000) r = 20000;
    if (r < -20000) r = -20000;
    return (int)r / 2;
}
int main() {
    long bad = 0, slow = 0, n = 0;
    for (long i = 0; i < 60000000; i++) {
        const int k = rnd() & 3, b = (short)rnd() >> (rnd() % 12), q = (rnd() & 1) ? 0 : ((int)(rnd() % (1u << 26)) - (1 << 25)) >> (rnd() % 20);
        float top;
        if (i % 3 == 0) {  // next to a step
            const double y = 2.0 * (int)(rnd() % 4000) - 4000 + ((rnd() & 1) ? 0.5 : -0.5);
            top = (float)(y / 400 - ((double)q / (1 << k) + b) / 16320);
            for (int j = rnd() % 5; j--;) top = nextafterf(top, (rnd() & 1) ? 1e9f : -1e9f);
        } else if (i % 3 == 1) top = ldexpf((float)(int)(rnd() % (1 << 24)) - (1 << 23), -(int)(rnd() % 45));
        else top = (float)((double)(rnd() % 2000001) / 1e6 - 1) * 3;
        u32 bits;
        memcpy(&bits, &top, 4);
        const int w = want(q, k, b, top), e = round_exact(q, k, b, bits), f = round_eval(q, k, b, top, bits);
        n++;
        if (w != e || w != f) if (bad++ < 5) printf("q %d k %d b %d top %.9g: %d, exact %d, fast %d\n", q, k, b, top, w, e, f);
    }
    printf("%ld of %ld differ\n", bad, n);
    return bad != 0;
}
