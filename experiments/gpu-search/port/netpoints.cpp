// The card's net kernels run on a CPU (32 coroutines a warp, the program of cuda/net_warp.h) on positions the net's description has evaluated
// (engine: scripts/netref.py points). Neither side has seen the other's code for the numbers. The king map comes from the description too:
//   netref.py cardmap DESC > map; netref.py points DESC NET FENS > points
//   g++ -std=c++17 -O2 -w -ffp-contract=off -DNW_ANY=1 port/netpoints.cpp -o bin/netpoints;  bin/netpoints NET @map[+skip] points [any]
//   the net with relations: -DNW_REL=1 -DRN_H=1024 instead of -DNW_ANY=1, and PIECES,ROWS as NET
// "any": the kernel for nets of other shapes. Three passes over the positions, as three games in turn, so that accumulators are also updated.
#define GPU_CUDA 1
#define GPU_EMU 1
#define GPU_WARP 1
#include "../cuda/shim.h"
#include <cmath>
#include <fstream>
#define __noinline__ noinline
#include "../chess.h"
#define NF_GENERAL 1
#define NF_CHEAP 1
#define W_SUB(x)
#define W_SUB_PARAM
#include "../cuda/net_fast.h"
#include "../cuda/net_cheap.h"
#include "../cuda/net_warp.h"
int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const bool any = argc > 4;
    ng::HostNet host(argv[1], argv[2]);
    auto up = [&](const void* d, size_t n) { void* p = aligned_alloc(16, (n + 15) & ~15ul); memcpy(p, d, n); return p; };
    nf::Net net;
#if NW_ANY
    if (any) { nf::make_warp(host, up); ng::HostNet again(argv[1], argv[2]); net = nf::make_any(again, up); net.table = 0; net.any = 1; }  // the first only for the king map
    else
#endif
    net = nf::make_warp(host, up);
    struct Point { nf::Planes p; int stm, want; std::string fen; };
    std::vector<Point> points;
    std::ifstream f(argv[3]);
    for (std::string s; std::getline(f, s);) {
        Point x{};
        int r = 7, c = 0, at = 0;
        for (; s[at] != ' '; at++) {
            const char ch = s[at];
            if (ch == '/') { r--; c = 0; } else if (ch < '9') c += ch - '0';
            else {
                const u64 bit = 1ull << (8 * r + c++);
                const int kind = (int)(std::string("pnbrqk").find((char)tolower(ch))) + 1;
                if (kind & 1) x.p.q0 |= bit;
                if (kind & 2) x.p.q1 |= bit;
                if (kind & 4) x.p.q2 |= bit;
                if (ch > 'Z') x.p.blk |= bit;
            }
        }
        x.stm = s[at + 1] == 'b';
        x.want = atoi(s.c_str() + s.rfind('|') + 1);
        x.fen = s.substr(0, s.find('|'));
        points.push_back(x);
    }
    static u32 list[NW_LIST];
    std::vector<int4> acc((size_t)NW_STRIDE * 3 + 1);
    int4* const a = (int4*)(((size_t)acc.data() + 15) & ~(size_t)15);
    static nf::Kept kept[3];
    memset(kept, 0xff, sizeof kept);
    long bad = 0, n = 0;
    for (int pass = 0; pass < 3; pass++)
        for (size_t i = 0; i < points.size(); i++) {
            const Point& x = points[i];
            const int game = (int)(i / 50 + pass) % 3;
            int got = 0;
            auto body = [&] {
                const u32 lane = Block::get().now;
                const int v =
#if NW_ANY
                    any ? nf::evaluate_any(net, x.p, x.stm, (int)i, a + (size_t)game * NW_STRIDE, &kept[game], list, lane) :
#endif
                    nf::evaluate_warp(net, x.p, x.stm, (int)i, a + (size_t)game * NW_STRIDE, &kept[game], list, lane);
                if (!lane) got = v;
            };
            Block::get().run(32, [](void* b) { (*(decltype(body)*)b)(); }, &body);
            n++;
            if (got != x.want && bad++ < 3) printf("DIFFERENT: described %d, kernel %d: %s\n", x.want, got, x.fen.c_str());
        }
    printf("%s: %ld of %ld equal, %zu positions\n", any ? "evaluate_any" : "evaluate_warp", n - bad, n, points.size());
    return bad != 0 || !n;
}
