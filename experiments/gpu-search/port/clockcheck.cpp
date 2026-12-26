// The node clock's limits (nodeclock.h) against the engine's own function. RD_BRIDGE=library of gamemem/; clockcheck [N]
#include "../chess.h"
#include "../rustduck_cpu.h"
#include "nodeclock.h"
#include <random>
int main(int argc, char** argv) {
    RustduckApi api(getenv("RD_BRIDGE"));
    if (!api.clock_limits) { fprintf(stderr, "the library has no node clock\n"); return 2; }
    const long n = argc > 1 ? atol(argv[1]) : 1000000;
    std::mt19937_64 r(5);
    long same = 0;
    for (long i = 0; i < n; i++) {
        NodeClock c;
        c.inc = (long long)(r() % 30000); c.base_pct = 50 + (int)(r() % 151); c.opponent_pct = (int)(r() % 101) - 50;
        const long long top = 1ll << (r() % 24), own = 1 + (long long)(r() % top), other = 1 + (long long)(r() % top), other_inc = i % 3 ? c.inc : (long long)(r() % 30000);
        unsigned long long want[2];
        api.clock_limits(own, c.inc, other, other_inc, c.base_pct, c.opponent_pct, want);
        const NodeClock::Limits l = c.limits(own, other, other_inc);
        if ((unsigned long long)l.soft == want[0] && (unsigned long long)l.hard == want[1]) same++;
        else if (i - same < 5) printf("own %lld other %lld inc %lld: %lld %lld, engine %llu %llu\n", own, other, c.inc, l.soft, l.hard, want[0], want[1]);
    }
    printf("%ld of %ld equal\n", same, n);
    return same != n;
}
