// New balanced openings for matches: 8 random plies, kept if Rustduck's net calls them near level (at most 80, a pawn is
// about 200), as search_main.mm's --open-plies does; none twice and none that the files named after OUT already hold.
//   c++ -std=c++17 -O3 port/openings.cpp -o bin/openings; openings OUT.bin COUNT SEED [USED.bin...]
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
    RustduckApi api((here.substr(0, here.rfind('/')) + "/../bin/librustduck_bridge.dylib").c_str());
    CpuEval judge(api);
    std::set<std::string> used;
    for (int i = 4; i < argc; i++) for (const Pos& p : read_starts(argv[i])) used.insert(fen_of(p));
    const size_t before = used.size(), count = std::stoul(argv[2]);
    std::vector<Pos> out;
    size_t tried = 0, seen = 0;
    while (out.size() < count) {
        Pos p = make_positions(1, 8)[0];
        tried++;
        judge.reset(p);
        if (std::abs(judge.score()) > 80) continue;
        if (!used.insert(fen_of(p)).second) { seen++; continue; }
        out.push_back(p);
    }
    write_starts(argv[1], out);
    printf("%zu openings of %zu tried; %zu left out as already used or drawn twice (%zu in the files given)\n", out.size(), tried, seen, before);
}
