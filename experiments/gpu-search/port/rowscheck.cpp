// The card's net kernel (cuda/net_fast.h) on the CPU, 32 coroutines a warp: a net with 16-bit rows gives the same scores with its rows packed in ten bits.
// Positions of random games, walked forwards and back as a search does, so that both many and few pieces change at a time.
//   c++ -std=c++17 -O2 -DNF_GENERAL port/rowscheck.cpp -o bin/rowscheck;  rowscheck NET LAYOUT COUNT
#define GPU_CUDA 1
#define GPU_EMU 1
#define GPU_WARP 1
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE
#include "../cuda/shim.h"
#include <algorithm>
#include <cmath>
using std::max; using std::min;
template <class T> static T swap_(T v, int from) { unsigned u; memcpy(&u, &v, 4); u = Warp::get().meet(u)[from]; memcpy(&v, &u, 4); return v; }
template <class T> static T __shfl_xor_sync(unsigned, T v, int off) { return swap_(v, (int)Warp::get().lane ^ off); }
static float __shfl_sync(unsigned, float v, int from) { return swap_(v, from); }
template <class T> static T __ldg(const T* p) { return *p; }
#define __ffs(x) __builtin_ffs(x)
#include "../chess.h"
#include "../cuda/net_fast.h"
#include "../positions.h"
struct Side { nf::Net net; std::vector<int4> acc; nf::Head head; Side() : acc(NF_STRIDE) { memset(&head, 0xff, sizeof head); } };
static nf::Planes packed(const Pos& p) {
    nf::Planes b = {0, 0, 0, p.col[1]};
    for (int k = 0; k < 6; k++) { if (k + 1 & 1) b.q0 |= p.bb[k]; if (k + 1 & 2) b.q1 |= p.bb[k]; if (k + 1 & 4) b.q2 |= p.bb[k]; }
    return b;
}
static int score(Side& s, const nf::Planes& p, int stm, int ply) {
    static u32 share[768];
    int got = 0;
    auto body = [&] { const u32 lane = Warp::get().lane; const int v = nf::evaluate(s.net, p, stm, ply, s.acc.data(), &s.head, share, lane); if (!lane) got = v; };
    Warp::get().run(0, [](void* x) { (*(decltype(body)*)x)(); }, &body);
    return got;
}
int main(int argc, char** argv) {
    if (argc < 4) return 2;
    auto up = [](const void* d, size_t n) { void* p = aligned_alloc(16, (n + 15) & ~15ul); memcpy(p, d, n); return p; };
    Side ten, sixteen;
    { ng::HostNet h(argv[1], argv[2]); ten.net = nf::make_net(h, up); }
    setenv("RG_ROWS16", "1", 1);
    { ng::HostNet h(argv[1], argv[2]); sixteen.net = nf::make_net(h, up); }
    const int want = atoi(argv[3]);
    int n = 0, good = 0;
    long sum = 0;
    while (n < want) {
        auto line = make_positions(1, 1 + (int)(rnd() % 150));  // a far jump: many rows
        Pos p = line[0];
        for (int ply = 0; ply < 12 && n < want; ply++) {
            const nf::Planes b = packed(p);
            const int a = score(ten, b, p.stm, ply), c = score(sixteen, b, p.stm, ply);
            n++; good += a == c; sum += std::abs(c);
            if (a != c && n - good < 5) printf("DIFF at %d: ten bits %d, sixteen %d\n", n, a, c);
            u16 mv[256];
            const int m = gen_moves(p, mv, false);
            Pos q = p;
            bool moved = false;
            for (int t = 0; t < 20 && m && !moved; t++) { make_move(p, mv[rnd() % m], q); moved = legal_after(q, p.stm); }
            if (!moved) break;
            p = q;
        }
    }
    printf("rows: %d and %d; %d of %d scores equal, mean size %.0f\n", ten.net.wide, sixteen.net.wide, good, n, (double)sum / n);
    return good != n;
}
