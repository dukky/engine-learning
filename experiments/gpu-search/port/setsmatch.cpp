// A match between two sets of constants on the CPU, by the engine itself, under the rules of cuda/rdtune.h: does a set lose what
// the card says it loses?   RD_BRIDGE=library with the `tune` feature
//   setsmatch STARTS.bin SKIP PAIRS NODES SETS      SETS: two lines of TUNED numbers, A's and B's
#include <fstream>
#include <memory>
#include <string>
#include "../chess.h"
#include "rd_board.h"
#include "rd_lane.h"
#include "tune_sets.h"
#include "../positions.h"
#include "../rustduck_cpu.h"
#include "../search.h"
#include "../selfplay.h"
int main(int argc, char** argv) {
    if (argc < 6 || !getenv("RD_BRIDGE")) return 2;
    auto starts = read_starts(argv[1]);
    const int skip = atoi(argv[2]), pairs = atoi(argv[3]), nodes = atoi(argv[4]);
    int sets[2][TUNED];
    std::ifstream in(argv[5]);
    for (auto& s : sets) for (int& x : s) if (!(in >> x)) return 2;
    RustduckApi api(getenv("RD_BRIDGE"));
    FullRustduck a(api, 1), b(api, 1);
    FullRustduck* side[2] = {&a, &b};
    double sum = 0, squares = 0;
    int five[5] = {0, 0, 0, 0, 0};
    double depth[2] = {0, 0}, count[2] = {0, 0};
    for (int p = 0; p < pairs; p++) {
        double pair = 0;
        for (int g = 0; g < 2; g++) {  // g 0: A is White
            Game game(starts[skip + p]);
            game.adjudicate = true;
            for (auto* e : side) e->reset(starts[skip + p]);
            for (;;) {
                game.prepare(300);
                const auto& t = game.trace;
                if (game.outcome == Playing && t.size() >= 80) {
                    bool quiet = true;
                    for (size_t j = 1; j <= 16; j++) quiet &= std::abs(t[t.size() - j].score) <= 20;
                    if (quiet) game.outcome = DeadMaterial;
                }
                if (game.outcome != Playing) break;
                const int player = game.pos.stm ^ g;
                for (int k = 0; k < TUNED; k++) if (sets[0][k] != sets[1][k]) side[player]->option(TUNE[k].name, sets[player][k]);
                const SearchResult r = side[player]->go(nodes, 40);
                depth[player] += r.depth; count[player]++;
                game.play(r);
                for (auto* e : side) e->play((u16)r.move);
            }
            pair += game.outcome == WhiteWin ? !g : game.outcome == BlackWin ? g : 0.5;
        }
        five[(int)(2 * pair)]++;
        sum += pair / 2; squares += pair * pair / 4;
        if ((p + 1) % 100 == 0 || p + 1 == pairs) {
            const double n = p + 1, m = sum / n, e = 1.96 * std::sqrt(std::max(squares / n - m * m, 0.0) / n);
            auto elo = [](double s) { return -400 * std::log10(1 / s - 1); };
            printf("%d pairs: A %+.1f Elo (95%% %+.1f to %+.1f), pairs %d %d %d %d %d, depth %.2f v %.2f\n", p + 1, elo(m), elo(m - e), elo(m + e), five[0], five[1], five[2], five[3], five[4], depth[0] / count[0], depth[1] / count[1]);
            fflush(stdout);
        }
    }
}
