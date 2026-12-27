// Training games played again by the engine itself: the opening's lot and probes, every move, score, result and end must be the file's.
//   RD_BRIDGE=bin/liblab.so (gamemem/build_lab.sh)  dgreplay GAMES.rdg [N] [EVERY] [PROCESSES]      N games, each EVERY-th from the first
// The table sizes come from the file's head (RD_MEM); so do the nodes a move. Not for files with the node rules (head: soft).
#include <memory>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include "../chess.h"
#include "rd_board.h"
#include "rd_lane.h"
#include "../rustduck_cpu.h"
#include "datagen.h"
int main(int argc, char** argv) {
    if (argc < 2 || !getenv("RD_BRIDGE")) return 2;
    const int limit = argc > 2 ? atoi(argv[2]) : 1 << 30, every = argc > 3 ? atoi(argv[3]) : 1, procs = argc > 4 ? atoi(argv[4]) : 1;
    std::vector<dg::Stored> games;
    dg::FileHead h;
    long good = 0;
    int met = 0;
    if (!dg::read_games(argv[1], h, good, [&](const dg::Stored& s) { if (met++ % every == 0 && (int)games.size() < limit) games.push_back(s); })) { fprintf(stderr, "no such file of games\n"); return 1; }
    if (h.soft) { fprintf(stderr, "a file with the node rules\n"); return 2; }
    const std::string mem = (h.tt8 ? "tt8=" + std::to_string(h.tt8 * 8) + ",ways=8" : "tt=" + std::to_string(h.tt_bits)) + ",cont=" + std::to_string((int)h.cont_bits <= 0 ? (int)h.cont_bits : 1 << h.cont_bits) + ",corr=" + std::to_string(h.corr_bits);
    setenv("RD_MEM", mem.c_str(), 1);
    int pipes[2];
    if (pipe(pipes)) return 1;
    for (int k = 0; k < procs; k++) if (!fork()) {
        RustduckApi api(getenv("RD_BRIDGE"));
        FullRustduck engine(api, 1);
        long long out[3] = {0, 0, 0};  // games, bad, searches
        auto coded = [](u32 m) { const u32 kind = m >> 12 & 7; return (u16)((m & 0xfff) | (kind >= 1 && kind <= 4 ? 8 + kind - 1 : kind == 5 ? 5 : kind == 6 ? 2 : 0) << 12); };
        for (size_t i = k; i < games.size(); i += procs) {
            const dg::Stored& there = games[i];
            dg::DataGame g(h.seed, there.index, (int)h.rand_plies);
            size_t fed = 0;
            u32 want;
            while (g.wants(h.nodes, want)) {
                if (g.count == 1) { engine.reset(std::string("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")); fed = 0; }  // tables empty: a probe, or the first search of the game
                for (; fed < g.moves.size(); fed++) engine.play(coded(g.moves[fed]));
                const SearchResult r = engine.go(want, 64);
                out[2]++;
                const u32 fl = r.move >> 12, kind = fl >= 8 ? (fl & 3) + 1 : fl == 5 ? 5 : fl == 2 || fl == 3 ? 6 : 0;
                g.answer(r.move ? 0x8000u | (r.move & 0xfff) | kind << 12 : 0u, r.score);
            }
            out[0]++;
            if (g.moves != there.moves || g.scores != there.scores || g.result != there.result || g.end != there.end || g.opening != there.opening) {
                size_t j = 0;
                while (j < g.moves.size() && j < there.moves.size() && g.moves[j] == there.moves[j]) j++;
                if (out[1]++ < 3) fprintf(stderr, "DIFF game %u: %zu plies by the engine, %zu in the file, the same moves up to ply %zu, ends %d and %d\n", there.index, g.moves.size(), there.moves.size(), j, (int)g.end, (int)there.end);
            }
        }
        if (write(pipes[1], out, sizeof out) < 0) return 1;
        _exit(0);
    }
    long long all[3] = {0, 0, 0}, one[3];
    close(pipes[1]);
    while (read(pipes[0], one, sizeof one) == sizeof one) for (int j = 0; j < 3; j++) all[j] += one[j];
    while (wait(nullptr) > 0) {}
    printf("%lld of %lld games identical, %lld searches (%d games in the file, tables %s, %u nodes)\n", all[0] - all[1], all[0], all[2], met, mem.c_str(), h.nodes);
    return all[1] || all[0] != (long long)games.size() || !all[0];
}
