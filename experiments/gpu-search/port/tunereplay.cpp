// Games of a tune or a match between two sets of constants (rdsearch --tune ...dump=FILE), searched again by the engine itself:
// two engines a game, each with its own table, histories and constants, kept from move to move.
//   RD_BRIDGE=library with the engine's `tune` feature; tunereplay FILE [GAMES [MEM_A LIMIT_A MEM_B LIMIT_B]]
// The two may differ in kind; then the player without a clock counts as having the other's (as in rdtune.h).
// A LIMIT written BANK:INC[:BASEPCT] is a node clock (nodeclock.h); the engine then manages it by itself.
// MEM and LIMIT, with the library of gamemem/: each player's table sizes and node rules as RD_MEM, and its hard node limit.
#include <memory>
#include <string>
#include "../chess.h"
#include "rd_board.h"
#include "rd_lane.h"
#include "tune_sets.h"
#include "nodeclock.h"
#include "../rustduck_cpu.h"
#include "../search.h"
int main(int argc, char** argv) {
    if (argc < 2 || !getenv("RD_BRIDGE")) return 2;
    // two nets: RD_NETFILE and RD_NETFILE_B, with RD_BRIDGE_B a copy of the library under another name (a library keeps one net)
    RustduckApi api(getenv("RD_BRIDGE")), api_b(getenv("RD_BRIDGE_B") ? getenv("RD_BRIDGE_B") : getenv("RD_BRIDGE"));
    const std::string net_a = getenv("RD_NETFILE") ? getenv("RD_NETFILE") : "", net_b = getenv("RD_NETFILE_B") ? getenv("RD_NETFILE_B") : net_a;
    FILE* f = fopen(argv[1], "rb");
    const int limit = argc > 2 ? atoi(argv[2]) : 1 << 30;
    Pos start;
    int games = 0, bad = 0, same_games = 0;
    unsigned long long searches = 0;
    NodeClock clocks[2];
    const bool own[2] = {argc > 6 && strchr(argv[4], ':'), argc > 6 && strchr(argv[6], ':')}, on_clock = own[0] || own[1];
    for (int p = 0; p < 2; p++) if (own[p]) sscanf(argv[p ? 6 : 4], "%lld:%lld:%d", &clocks[p].bank, &clocks[p].inc, &clocks[p].base_pct);
    for (int p = 0; p < 2; p++) if (!own[p] && own[p ^ 1]) clocks[p] = clocks[p ^ 1];
    if (on_clock && !api.full_clock) { fprintf(stderr, "the library has no node clock\n"); return 2; }
    while (f && games < limit && fread(&start, sizeof start, 1, f) == 1) {
        u32 head[4];
        int values[2][TUNED];
        if (fread(head, sizeof head, 1, f) != 1 || fread(values, sizeof values, 1, f) != 1) break;
        std::vector<SearchResult> trace(head[2]);
        if (fread(trace.data(), sizeof(SearchResult), trace.size(), f) != trace.size()) break;
        if (argc > 6) setenv("RD_MEM", argv[3], 1);
        if (!net_a.empty()) setenv("RD_NETFILE", net_a.c_str(), 1);
        FullRustduck a(api, 1);
        if (argc > 6) setenv("RD_MEM", argv[5], 1);
        if (!net_b.empty()) setenv("RD_NETFILE", net_b.c_str(), 1);
        FullRustduck b(api_b, 1);
        FullRustduck* side[2] = {&a, &b};
        for (auto* e : side) e->reset(start);
        int stm = start.stm, wrong = 0;
        long long bank[2] = {clocks[0].bank, clocks[1].bank};
        for (int p = 0; p < 2; p++) if (own[p]) side[p]->option("TmBasePct", clocks[p].base_pct);
        for (size_t i = 0; i < trace.size(); i++, stm ^= 1) {
            const int player = stm ^ (int)head[1];
            for (int k = 0; k < TUNED; k++) side[player]->option(TUNE[k].name, values[player][k]);
            const SearchResult w = own[player] ? side[player]->clock(bank[player], clocks[player].inc, bank[player ^ 1], clocks[player ^ 1].inc, 40)
                                            : side[player]->go(argc > 6 ? (u32)atoi(argv[player ? 6 : 4]) : head[3], 40), &r = trace[i];
            bank[player] += clocks[player].inc - (long long)w.nodes;
            searches++;
            if (w.move != r.move || w.score != r.score || w.nodes != r.nodes || w.depth != r.depth) {
                if (!wrong++ && bad < 5) printf("DIFF game %d ply %zu: engine %04x %d %u %d, card %04x %d %u %d\n", games, i, w.move, w.score, w.nodes, w.depth, r.move, r.score, r.nodes, r.depth);
                bad++;
                break;  // from here on their tables differ
            }
            for (auto* e : side) e->play((u16)r.move);
        }
        same_games += !wrong;
        games++;
    }
    printf("%d of %d games identical, %llu searches\n", same_games, games, searches);
    return same_games != games || !games;
}
