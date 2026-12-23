// Steps 2-3: CPU vs GPU search on random positions: parity and nodes/s.
// usage: search [--n N] [--nodes L] [--cpu T]... [--gpu] [--chunk N] [--tg N] [--seed S] [--show]
#include "common.h"
#include "search.h"

struct StepParams { uint32_t lanes, slice, total, node_limit, max_depth; };
static u64 rng_s = 88172645463325252ull;
static u64 rnd() { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17; return rng_s; }

static std::vector<Pos> make_positions(int count) {
    std::vector<Pos> v;
    while ((int)v.size() < count) {
        Pos p; pos_from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", p);
        int plies = 6 + rnd() % 70; bool ok = true;
        for (int i = 0; i < plies && ok; i++) {
            u16 mv[256]; int n = gen_moves(p, mv, false); u16 lg[256]; int k = 0; Pos d;
            for (int j = 0; j < n; j++) { make_move(p, mv[j], d); if (legal_after(d, p.stm)) lg[k++] = mv[j]; }
            if (!k) ok = false; else { make_move(p, lg[rnd() % k], d); p = d; }
        }
        if (!ok || p.hm >= 90) continue;
        u16 mv[256]; int n = gen_moves(p, mv, false), k = 0; Pos d;
        for (int j = 0; j < n; j++) { make_move(p, mv[j], d); if (legal_after(d, p.stm)) k++; }
        if (k) v.push_back(p);
    }
    return v;
}
static std::string mvstr(u32 m) {
    char b[8] = {(char)('a' + (m & 7)), (char)('1' + ((m & 63) >> 3)), (char)('a' + ((m >> 6) & 7)), (char)('1' + (((m >> 6) & 63) >> 3)), 0, 0};
    int fl = m >> 12; if (fl >= 8) b[4] = "nbrq"[fl & 3]; return b;
}
int main(int argc, char** argv) {
    int n = 512, tg = 32, lanes = 8192, maxd = 40; uint32_t slice0 = 8; double target_ms = 18; bool adapt = true; uint32_t nodes = 1000; std::vector<int> cpus; bool gpu = false, show = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--n") n = atoi(argv[++i]); else if (a == "--nodes") nodes = atoi(argv[++i]);
        else if (a == "--cpu") cpus.push_back(atoi(argv[++i])); else if (a == "--gpu") gpu = true;
        else if (a == "--lanes") lanes = atoi(argv[++i]); else if (a == "--slice") { slice0 = atoi(argv[++i]); adapt = false; } else if (a == "--target") target_ms = atof(argv[++i]); else if (a == "--tg") tg = atoi(argv[++i]);
        else if (a == "--seed") rng_s ^= (u64)atoll(argv[++i]) * 0x9E3779B97F4A7C15ull; else if (a == "--show") show = true;
        else if (a == "--maxd") maxd = atoi(argv[++i]);
    }
#if NETW > 0
    std::vector<short> wts = make_weights();
#else
    std::vector<short> wts(8, 0);
#endif
    std::vector<Pos> pos = make_positions(n); if (getenv("SAME")) for (auto& x : pos) x = pos[0];
    std::vector<SearchResult> ref;
    printf("%d positions, %u nodes each\n", n, nodes);
    for (int t : cpus) {
        std::vector<SearchResult> r(n); std::atomic<int> next{0}; std::vector<std::thread> th; double t0 = now_s();
        for (int k = 0; k < t; k++) th.emplace_back([&] { for (;;) { int i = next.fetch_add(1); if (i >= n) break; r[i] = search_run(pos[i], nodes, maxd, wts.data()); } });
        for (auto& x : th) x.join();
        double dt = now_s() - t0; u64 tot = 0; for (auto& x : r) tot += x.nodes;
        printf("cpu x%d: %llu nodes %.3fs %.3f Mnodes/s\n", t, (unsigned long long)tot, dt, tot / dt / 1e6);
        if (ref.empty()) ref = r;
    }
    if (gpu) {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLLibrary> lib = build_library(dev, {"chess.h", "search.h", "kernels.metal"}, (std::string("#define NETW ") + std::to_string(NETW) + "\n" + (getenv("MSLDEF") ? getenv("MSLDEF") : "")));
        id<MTLComputePipelineState> ps = make_pipe(dev, lib, "step_k");
        int nl = (std::min(lanes, n) + 31) / 32 * 32;
        id<MTLBuffer> bl = [dev newBufferWithLength:(size_t)nl * sizeof(LaneMem) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bi = [dev newBufferWithBytes:pos.data() length:n * sizeof(Pos) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [dev newBufferWithLength:n * sizeof(SearchResult) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [dev newBufferWithBytes:wts.data() length:wts.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bacc = [dev newBufferWithLength:(size_t)nl * NET_ACC_STRIDE * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        printf("net width %d; lane state %zu bytes + %zu accumulator bytes, %d lanes = %.0f MB\n", NETW, sizeof(LaneMem), (size_t)NET_ACC_STRIDE * 2, nl, (double)nl * (sizeof(LaneMem) + NET_ACC_STRIDE * 2) / 1e6);
        uint32_t slice = slice0; double worst = 0, sum_cb = 0; int ncb = 0, over = 0;
        for (int rep = 0; rep < 2; rep++) {  // rep 0 = warm-up on a few lanes (first dispatch pays a JIT cost)
            memset(bl.contents, 0, (size_t)nl * sizeof(LaneMem)); memset(bc.contents, 0, 16);
            slice = slice0; int total = rep == 0 ? std::min(n, 64) : n; double t0 = now_s(); worst = 0; ncb = 0; sum_cb = 0; over = 0;
            for (;;) {
                StepParams pr = {(uint32_t)nl, slice, (uint32_t)total, nodes, (uint32_t)maxd};
                id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:ps]; [e setBuffer:bl offset:0 atIndex:0]; [e setBuffer:bi offset:0 atIndex:1];
                [e setBuffer:bo offset:0 atIndex:2]; [e setBuffer:bc offset:0 atIndex:3]; [e setBytes:&pr length:sizeof pr atIndex:4]; [e setBuffer:bw offset:0 atIndex:5]; [e setBuffer:bacc offset:0 atIndex:6];
                [e dispatchThreads:MTLSizeMake(nl, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                [e endEncoding]; double c0 = now_s(); [cb commit]; [cb waitUntilCompleted];
                double el = now_s() - c0; worst = std::max(worst, el); over += el > 0.030; sum_cb += el; ncb++;
                if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); return 1; }
                if (((uint32_t*)bc.contents)[1] >= (uint32_t)total) break;
                if (adapt) { double f = (target_ms / 1e3) / std::max(el, 1e-4); f = std::min(std::max(f, 0.5), 1.3);
                    slice = std::max(1u, std::min(4096u, (uint32_t)(slice * f))); }
            }
            if (rep == 1) {
                double dt = now_s() - t0; SearchResult* o = (SearchResult*)bo.contents; u64 tot = 0; for (int i = 0; i < n; i++) tot += o[i].nodes;
                printf("gpu: %llu nodes %.3fs %.3f Mnodes/s (%d command buffers, longest %.0f ms, %d over 30 ms, mean %.1f ms, final slice %u)\n",
                       (unsigned long long)tot, dt, tot / dt / 1e6, ncb, worst * 1e3, over, sum_cb / ncb * 1e3, slice);
                if (!ref.empty()) {
                    int bad = 0;
                    for (int i = 0; i < n; i++) {
                        bool same = o[i].move == ref[i].move && o[i].score == ref[i].score && o[i].nodes == ref[i].nodes && o[i].depth == ref[i].depth;
                        if (!same && bad++ < 5) printf("MISMATCH %d: cpu %s %d n%u d%d  gpu %s %d n%u d%d\n", i, mvstr(ref[i].move).c_str(), ref[i].score, ref[i].nodes, ref[i].depth, mvstr(o[i].move).c_str(), o[i].score, o[i].nodes, o[i].depth);
                    }
                    printf("parity: %d of %d identical (move, score, nodes, depth)\n", n - bad, n);
                    double ad = 0; for (auto& x : ref) ad += x.depth; printf("mean depth reached %.2f\n", ad / n);
                }
            }
        }
    }
}
