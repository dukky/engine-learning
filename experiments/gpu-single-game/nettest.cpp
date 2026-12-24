// The fast net against the engine's own evaluations: nettest NET[:LAYOUT] < "fen | value" lines
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include "../gpu-search/chess.h"
#include "../gpu-search/port/rd_board.h"
#include "../gpu-search/port/rd_net.h"
#include "fastnet.h"
using namespace rg;
#include "common_sim.h"
int main(int argc, char** argv) {
    AnyNet host(argv[1]);
    FastNet net(host);
    static Acc acc[8];
    int turn = 0, n = 0, same = 0; double off = 0;
    for (std::string l; std::getline(std::cin, l);) {
        const size_t c = l.rfind('|');
        if (c == std::string::npos) continue;
        const int v = net.eval(acc, nullptr, 4, turn, parse_fen(l.substr(0, c))), want = (int)(atof(l.c_str() + c + 1) / 2); off += std::abs(v - atof(l.c_str() + c + 1) / 2);
        n++; same += v == want;

    }
    printf("%d of %d equal, mean difference %.2f\n", same, n, off / n);
}
