// The card's net kernel (cuda/net_fast.h, cuda/net_cheap.h) run on the CPU, 32 coroutines a warp, on the evaluations a real run asked for
// (rdsearch_metal --trace), each game with its accumulators as on the card; every score against a plain sum from nothing.
//   c++ -std=c++17 -O2 -DNF_GENERAL [-DNF_CHEAP=7] port/netwarp.cpp -o bin/netwarp;  netwarp NET LAYOUT TRACE COUNT
#define GPU_CUDA 1
#define GPU_EMU 1
#define GPU_WARP 1
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE
#include "../cuda/shim.h"
#include <algorithm>
#include <cmath>
#include <map>
using std::max; using std::min;
template <class T> static T swap_(T v, int from) { unsigned u; memcpy(&u, &v, 4); u = Warp::get().meet(u)[from]; memcpy(&v, &u, 4); return v; }
template <class T> static T __shfl_xor_sync(unsigned, T v, int off) { return swap_(v, (int)Warp::get().lane ^ off); }
static float __shfl_sync(unsigned, float v, int from) { return swap_(v, from); }
template <class T> static T __ldg(const T* p) { return *p; }
#define __ffs(x) __builtin_ffs(x)
#include "../chess.h"
#include "../cuda/net_fast.h"
#include "../positions.h"
struct Req { u32 launch, id; nf::Planes p; u64 key; nf::Planes before; u64 before_key, depth; };
static int plain(const ng::HostNet& n, const nf::Planes& p, int stm) {
    const u64 occ = p.q0 | p.q1 | p.q2;
    const int bucket = std::max(0, std::min(rn::OUT - 1, (POPC(occ) - 2) * rn::OUT / 32));
    static int acc[2][rn::H];
    for (int q = 0; q < 2; q++) {
        const u64 mine = q ? p.blk : occ & ~p.blk, opp = occ & ~mine;
        const int faced = 3 * POPC(p.q1 & ~p.q2 & opp) + 5 * POPC(p.q2 & ~(p.q0 | p.q1) & opp) + 9 * POPC(p.q0 & p.q2 & opp), k = CTZ(p.q1 & p.q2 & mine) ^ (q ? 56 : 0);
        const int block = n.lay.block[n.lay.side[(p.q0 & p.q2 & opp) ? 1 : 0][std::min(faced, 103)] + n.lay.count[POPC(occ)]][k];
        for (int j = 0; j < rn::H; j++) acc[q][j] = n.ft_b[j];
        for (u64 b = occ; b; b &= b - 1) {
            const int s = CTZ(b), kind = (int)(p.q0 >> s & 1) + 2 * (int)(p.q1 >> s & 1) + 4 * (int)(p.q2 >> s & 1) - 1;
            const int8_t* row = &n.rows8[((size_t)block * 768 + ((int)(p.blk >> s & 1) == q ? 0 : 384) + kind * 64 + (s ^ (q ? 56 : 0) ^ ((k & 7) >= 4 ? 7 : 0))) * rn::H];
            for (int j = 0; j < rn::H; j++) acc[q][j] += row[j] * (1 << n.shift);
        }
    }
    int z1[rn::H1] = {0};
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < rn::HALF; j++) {
            const int* a = acc[stm ^ i];
            const int x = (std::max(0, std::min(255, a[j])) * std::max(0, std::min(255, a[j + rn::HALF])) + 256) >> 9;
            if (x) for (int k = 0; k < rn::H1; k++) z1[k] += x * n.w1[(size_t)(bucket * rn::H1 + k) * rn::H + i * rn::HALF + j];
        }
    const float *t = &n.tail[(size_t)bucket * rn::TAIL], *w2 = t + rn::H1, *b2 = w2 + rn::H1 * rn::H2, *w3 = b2 + rn::H2, inv = 1.0f / (float)(65025.0f / 512.0f * 64.0f);
    float z2[rn::H2], u3[rn::H2], straight = 0;
    for (int m = 0; m < rn::H2; m++) z2[m] = b2[m];
    for (int k = 0; k < rn::H1; k++) {
        const float v = (float)z1[k] * inv + t[k], c = v < 0 ? 0 : v > 1 ? 1 : v, u = c * c;
        if (k == n.skip_from) straight = v;
        for (int m = 0; m < rn::H2; m++) z2[m] += w2[k * rn::H2 + m] * u;
    }
    for (int m = 0; m < rn::H2; m++) { const float c = z2[m] < 0 ? 0 : z2[m] > 1 ? 1 : z2[m]; u3[m] = w3[m] * (c * c); }
    for (int w = rn::H2 / 2; w; w /= 2) for (int m = 0; m < w; m++) u3[m] += u3[m + w];
    const float top = w3[rn::H2] + u3[0] + straight;
    const double y = (((double)n.out_b[bucket]) / (double)(255 * 64) + (double)top) * 400.0;
    double r = y < 0 ? -std::floor(-y + 0.5) : std::floor(y + 0.5);
    return (int)std::max(-20000.0, std::min(20000.0, r)) / 2;
}
int main(int argc, char** argv) {
    if (argc < 5) return 2;
    ng::HostNet host(argv[1], argv[2]), same(argv[1], argv[2]);  // the kernel's gets reordered in place
    std::vector<void*> memory;
    const nf::Net net = nf::make_net(host, [&](const void* d, size_t n) { void* p = aligned_alloc(16, (n + 15) & ~15ul); memcpy(p, d, n); return p; });
    struct Game { std::vector<int4> acc; nf::Head head; Game() : acc(NF_STRIDE) { memset(&head, 0xff, sizeof head); } };
    std::map<u32, Game> games;
    FILE* f = fopen(argv[3], "rb");
    Req r;
    u64 raw[12];
    long n = 0, good = 0;
    const long want = atol(argv[4]);
    static u32 share[768];
    while (n < want && f && fread(raw, sizeof raw, 1, f) == 1) {
        r.launch = (u32)raw[0]; r.id = (u32)(raw[0] >> 32); r.p = {raw[1], raw[2], raw[3], raw[4]}; r.key = raw[5]; r.before = {raw[6], raw[7], raw[8], raw[9]}; r.before_key = raw[10];
        Game& g = games[r.id & 0xffffff];
        const int stm = (int)(rnd() & 1), ply = r.id >> 24;  // either side to move is a fair question
        int got = 0;
        auto body = [&] {
            const u32 lane = Warp::get().lane;
            const int v = nf::evaluate(net, r.p, stm, ply,
#ifdef NF_CHEAP
                                       r.before, (u32)r.before_key,
#endif
                                       g.acc.data(), &g.head, share, lane);
            if (!lane) got = v;
        };
        Warp::get().run(0, [](void* b) { (*(decltype(body)*)b)(); }, &body);
        const int v = plain(same, r.p, stm);
        n++;
        if (v == got) good++;
        else if (n - good < 5) printf("DIFF at %ld: plain %d, kernel %d (game %u ply %d)\n", n, v, got, r.id & 0xffffff, ply);
    }
    printf("NF_CHEAP %d: %ld of %ld scores equal, %zu games\n",
#ifdef NF_CHEAP
           NF_CHEAP,
#else
           0,
#endif
           good, n, games.size());
    return good != n;
}
