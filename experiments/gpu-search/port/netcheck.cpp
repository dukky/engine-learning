// rd_net.h against Rustduck's own evaluation on random positions. usage: netcheck_rd net [positions]
#include <cstdio>
#include <string>
#include "rd_net.h"
#include "rd_search.h"
int main(int argc, char** argv) {
    rn::HostNet host(argv[1]);
    std::string bridge = std::string(__FILE__).substr(0, std::string(__FILE__).rfind('/')) + "/../bin/librustduck_bridge.dylib";
    rd::Prim prim(bridge.c_str());
    int n = argc > 2 ? atoi(argv[2]) : 20000, bad = 0, done = 0;
    uint64_t r = 12345;
    auto rnd = [&] { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r; };
    while (done < n) {
        rd::State st;
        uint64_t key = prim.p_set(prim.ctx, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        int plies = 2 + rnd() % 200;
        for (int i = 0; i < plies && done < n; ++i) {
            rd::Move mv[256];
            int m = prim.p_gen(prim.ctx, 0, 0, mv);
            if (!m) break;
            key = prim.p_make(prim.ctx, mv[rnd() % m], key);
            if (rnd() % 8) continue;
            prim.p_state(prim.ctx, &st);
            int want = prim.p_eval(prim.ctx), got = rn::evaluate(host.net, st.pieces, st.stm);
            if (want != got && bad++ < 5) printf("DIFF rustduck %d mine %d (stm %u)\n", want, got, st.stm);
            done++;
        }
    }
    printf("%d of %d evaluations equal\n", done - bad, done);
    return bad != 0;
}
