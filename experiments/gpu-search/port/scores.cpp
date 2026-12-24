// Random positions with the engine's own score of each, for the card to repeat (rdsearch --scores).
//   scores OUT.bin COUNT SEED     with RD_BRIDGE set to the library of the net's own commit
#include <cstdio>
#include <string>
#include "../chess.h"
#include "rd_board.h"
#include "rd_search.h"
struct ScoreRef { u64 q0, q1, q2, blk; int stm, want, pad[2]; };
int main(int argc, char** argv) {
    if (argc < 4 || !getenv("RD_BRIDGE")) return 2;
    rd::Prim prim(getenv("RD_BRIDGE"));
    FILE* f = fopen(argv[1], "wb");
    const int n = atoi(argv[2]);
    u64 r = 88172645463325252ull ^ strtoull(argv[3], nullptr, 10) * 0x9E3779B97F4A7C15ull;
    auto rnd = [&] { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r; };
    for (int done = 0; done < n;) {
        rd::State st;
        u64 key = prim.p_set(prim.ctx, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        const int plies = 2 + (int)(rnd() % 240);
        for (int i = 0; i < plies && done < n; i++) {
            rd::Move mv[256];
            const int m = prim.p_gen(prim.ctx, 0, 0, mv);
            if (!m) break;
            key = prim.p_make(prim.ctx, mv[rnd() % (u64)m], key);
            if (rnd() % 16) continue;
            prim.p_state(prim.ctx, &st);
            ScoreRef o = {};
            for (int c = 0; c < 2; c++) for (int k = 0; k < 6; k++) {
                const u64 b = st.pieces[c][k];
                if ((k + 1) & 1) o.q0 |= b;
                if ((k + 1) & 2) o.q1 |= b;
                if ((k + 1) & 4) o.q2 |= b;
                if (c) o.blk |= b;
            }
            o.stm = (int)st.stm; o.want = prim.p_eval(prim.ctx);
            fwrite(&o, sizeof o, 1, f);
            done++;
        }
    }
    fclose(f);
    printf("%d positions\n", n);
}
