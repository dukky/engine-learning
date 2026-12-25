// Replays a file of whole games (rdsearch --dump) with the engine itself, its state kept from move to move as it does: every
// search must give the recorded move, score, nodes and depth.
//   RD_BRIDGE=library gamecheck GAMES STARTS NODES     games played with tt=14 cont=-1 corr=14 keep=7, the engine at Hash=1
#include <string>
#include "../chess.h"
#include "../rustduck_cpu.h"
#include "../search.h"
#include "../selfplay.h"
int main(int argc, char** argv) {
    if (argc < 4 || !getenv("RD_BRIDGE")) return 2;
    RustduckApi api(getenv("RD_BRIDGE"));
    FullRustduck engine(api, 1);
    const auto starts = read_starts(argv[2]);
    FILE* f = fopen(argv[1], "rb");
    u32 head[2];
    int game = 0, searches = 0, bad = 0;
    for (; f && fread(head, sizeof head, 1, f) == 1; game++) {
        engine.reset(starts[game % starts.size()]);
        for (u32 ply = 0; ply < head[1]; ply++, searches++) {
            SearchResult r;
            if (fread(&r, sizeof r, 1, f) != 1) return 1;
            const SearchResult w = engine.go((u32)std::stoul(argv[3]), 40);
            if (!same_search(w, r) && bad++ < 5)
                printf("DIFF game %d ply %u: engine %04x %d %u %d, there %04x %d %u %d\n", game, ply, w.move, w.score, w.nodes, w.depth, r.move, r.score, r.nodes, r.depth);
            engine.play((u16)r.move);
        }
    }
    printf("%d games: %d of %d searches equal\n", game, searches - bad, searches);
    return bad || !searches;
}
