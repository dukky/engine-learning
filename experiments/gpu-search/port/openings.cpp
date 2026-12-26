// New balanced openings for matches: 8 random plies, kept if Rustduck's net calls them near level (at most 80, a pawn is
// about 200), as search_main.mm's --open-plies does; none twice and none that the files named after OUT already hold.
// --search NODES LOW HIGH: each is also searched, and kept only if the size of the score is from LOW to HIGH. Without it 7.7% are beyond 170, and
// of the pairs of games from those beyond 350 (6.8%) 99% end level whatever is tested (10,860 pairs at 50,000 nodes, README "Openings").
// --filter FILE: the openings of FILE, in their order, in place of new ones; COUNT 0 takes all of them.
//   c++ -std=c++17 -O3 port/openings.cpp -o bin/openings; openings OUT.bin COUNT SEED [--search 20000 0 170] [--filter FILE] [USED.bin...]
#include <set>
#include "../chess.h"
#include "../positions.h"
#include "../rustduck_cpu.h"
#include "../search.h"
#include "../selfplay.h"
int main(int argc, char** argv) {
    if (argc < 4) return 2;
    rng_s ^= std::stoull(argv[3]) * 0x9E3779B97F4A7C15ull;
    std::string here = __FILE__;
    RustduckApi api(getenv("RD_BRIDGE") ? getenv("RD_BRIDGE") : (here.substr(0, here.rfind('/')) + "/../bin/librustduck_bridge.dylib").c_str());
    CpuEval judge(api);
    std::set<std::string> used;
    std::vector<Pos> given;
    int nodes = 0, low = 0, high = 1 << 30;
    bool filter = false;
    for (int i = 4; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--search" && i + 3 < argc) { nodes = std::stoi(argv[i + 1]); low = std::stoi(argv[i + 2]); high = std::stoi(argv[i + 3]); i += 3; }
        else if (a == "--filter" && i + 1 < argc) { given = read_starts(argv[++i]); filter = true; if (given.empty()) { fprintf(stderr, "cannot read %s\n", argv[i]); return 1; } }
        else for (const Pos& p : read_starts(argv[i])) used.insert(fen_of(p));
    }
    FullRustduck engine(api, 16);
    const size_t before = used.size(), count = std::stoul(argv[2]) ? std::stoul(argv[2]) : filter ? ~0ull : 0;
    std::vector<Pos> out;
    size_t tried = 0, seen = 0, small = 0, large = 0;
    while (out.size() < count && (!filter || tried < given.size())) {
        Pos p = filter ? given[tried] : make_positions(1, 8)[0];
        tried++;
        if (!filter) { judge.reset(p); if (std::abs(judge.score()) > 80) continue; }
        if (!used.insert(fen_of(p)).second) { seen++; continue; }
        if (nodes) {
            engine.reset(p);
            const int s = std::abs(engine.go(nodes, 40).score);
            if (s < low) { small++; continue; }
            if (s > high) { large++; continue; }
        }
        out.push_back(p);
        if (nodes && out.size() % 5000 == 0) { write_starts(argv[1], out); fprintf(stderr, "%zu\n", out.size()); }
    }
    write_starts(argv[1], out);
    printf("%zu openings of %zu tried; %zu left out as already used or drawn twice (%zu in the files given), %zu below %d and %zu above %d by a search of %d nodes\n", out.size(), tried, seen, before, small, low, large, high, nodes);
}
