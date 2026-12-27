// Searches by the engine itself, each with one of several sets of constants, for the card to repeat (rdsearch --ref).
//   RD_BRIDGE=library built with the engine's `tune` feature
//   enginerefs OUT.ref --n 500 --nodes 5000 --sets 8 --seed 1 [--plies 160] [--lone 1]     set 0: the defaults (not with --lone); others random in range
//     --small 1: with the tables of the small player (needs an engine of rustduck branch small-tables-v11)
//   enginerefs --uci: does the engine list every constant with the start value used here? (reads `uci` from stdin)
#include <memory>
#include <string>
#include "../chess.h"
#include "rd_board.h"
#include "rd_lane.h"
#include "packed.h"
#include "tune_sets.h"
#include "nodeclock.h"
#include "../positions.h"
#include "../rustduck_cpu.h"
#include "../search.h"
#include "../selfplay.h"
static_assert(TUNED == rg::TP_COUNT, "one entry a constant");
int main(int argc, char** argv) {
    int n = 200, sets = 1, plies = 0, lone = 0, on_clock = 0, only = -1, full = 1, twice = -1, small = 0;
    u32 nodes = 1000;
    u64 seed = 1;
    if (argc < 2 || !getenv("RD_BRIDGE")) return 2;
    for (int k = 0; k < TUNED; k++) if (TUNE[k].start != rg::TP_DEFAULT[k]) { fprintf(stderr, "%s: start and default differ\n", TUNE[k].name); return 1; }
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const u64 v = std::stoull(argv[i + 1]);
        if (a == "--n") n = (int)v; else if (a == "--nodes") nodes = (u32)v; else if (a == "--sets") sets = (int)v; else if (a == "--seed") seed = v; else if (a == "--plies") plies = (int)v; else if (a == "--lone") lone = (int)v; else if (a == "--clock") on_clock = (int)v; else if (a == "--only") only = (int)v; else if (a == "--full") full = (int)v; else if (a == "--double") twice = (int)v; else if (a == "--small") small = (int)v; else return 2;
    }
    rng_s ^= seed * 0x9E3779B97F4A7C15ull;
    RustduckApi api(getenv("RD_BRIDGE"));
    if (!api.full_option) { fprintf(stderr, "the library cannot set options\n"); return 1; }
    std::vector<int> values;
    u64 r = seed * 0xD1342543DE82EF95ull + 1;
    auto rnd = [&] { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r >> 11; };
    for (int s = 0; s < sets; s++)
        for (const TuneParam& t : TUNE) values.push_back(s || lone ? t.low + (int)(rnd() % (u64)(t.high - t.low + 1)) : t.start);
    for (size_t i = 0; i < values.size(); i++) {
        const int k = (int)(i % TUNED);
        if (only >= 0 && k != only) values[i] = TUNE[k].start;  // --only K: to find the constant that differs
        if (!full && (k == rg::TP_FULL || k == rg::TP_FULLPCT)) values[i] = 0;  // --full 0: an engine without the full-board terms
        if (twice >= 0 && k == rg::TP_SEDBL) values[i] = twice;                 // --double 100000: no double extension
    }
    FILE* f = fopen(argv[1], "wb");
    if (!f) return 1;
    rg::TuneRefHead h = {{'R', 'D', 'R', 'E', 'F', 'S', '2', 0}, nodes, 40, sets, n};
    fwrite(&h, sizeof h, 1, f);
    fwrite(values.data(), sizeof(int), values.size(), f);
    FullRustduck engine(api, 1);
    if (small) { engine.option("SmallHashKB", 32); engine.option("NoContHist", 1); engine.option("CorrBits", 10); }  // rustduck branch small-tables-v11: the player tt=9 cont=0 corr=10
    auto positions = make_positions(n, plies);
    std::vector<rg::Ref> refs(n);
    unsigned long long total = 0;
    int deepest = 0;
    for (int s = 0; s < sets; s++) {
        for (int k = 0; k < TUNED; k++) engine.option(TUNE[k].name, values[(size_t)s * TUNED + k]);
        for (int i = s; i < n; i += sets) {
            engine.reset(positions[i]);
            rg::Ref& o = refs[i];
            o = {};
            SearchResult w;
            if (on_clock) {
                const NodeClock c = {1000000, 10000};
                const long long own = 5000 + (long long)(rnd() % 1000000), other = 5000 + (long long)(rnd() % 1000000);
                const NodeClock::Limits l = c.limits(own, other, c.inc);
                o.soft = (int)l.soft; o.hard = (int)l.hard;
                if (l.hard >= nodes) { fprintf(stderr, "--nodes must be above %lld\n", l.hard); return 1; }
                w = engine.clock(own, c.inc, other, c.inc, 40);
            } else w = engine.go(nodes, 40);
            o.root = packed(positions[i]);
            // the card names a move by its squares and the piece promoted to
            const u32 fl = w.move >> 12;
            const u32 kind = fl >= 8 ? (fl & 3) + 1 : fl == 5 ? 5 : fl == 2 || fl == 3 ? 6 : 0;
            o.want = {w.move ? 0x8000u | (w.move & 0xfff) | kind << 12 : 0u, w.score, w.nodes, w.depth};
            o.set = s;
            total += w.nodes; deepest = std::max(deepest, w.depth);
        }
    }
    fwrite(refs.data(), sizeof(rg::Ref), n, f);
    fclose(f);
    printf("%d searches with %d sets of constants, %llu nodes, deepest %d\n", n, sets, total, deepest);
}
