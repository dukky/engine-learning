// Step 1: exact perft on CPU (1..N threads) and GPU, using the same chess.h.
// usage: perft [--fen F] [--depth D] [--split S] [--cpu T]... [--gpu] [--chunk N]
#include "common.h"

static void enumerate(const Pos& p, int depth, std::vector<Pos>& out) {
    if (depth == 0) { out.push_back(p); return; }
    u16 mv[256]; int n = gen_moves(p, mv, false);
    for (int i = 0; i < n; i++) {
        Pos d; make_move(p, mv[i], d);
        if (legal_after(d, p.stm)) enumerate(d, depth - 1, out);
    }
}
struct PerftParams { uint32_t n, base, depth, pad; };

int main(int argc, char** argv) {
    std::string fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    int depth = 5, split = -1, chunk = 2048, tg = 64; std::vector<int> cpus; bool gpu = false, adaptive = true;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--fen") fen = argv[++i]; else if (a == "--depth") depth = atoi(argv[++i]);
        else if (a == "--split") split = atoi(argv[++i]); else if (a == "--cpu") cpus.push_back(atoi(argv[++i]));
        else if (a == "--gpu") gpu = true; else if (a == "--chunk") { chunk = atoi(argv[++i]); adaptive = false; }
        else if (a == "--tg") tg = atoi(argv[++i]);
    }
    Pos root; if (!pos_from_fen(fen.c_str(), root)) { fprintf(stderr, "bad fen\n"); return 1; }
    if (split < 0) split = depth > 3 ? depth - 2 : 1;
    if (split > depth) split = depth;
    std::vector<Pos> items; enumerate(root, split, items);
    int rem = depth - split;
    printf("fen %s depth %d split %d items %zu\n", fen.c_str(), depth, split, items.size());
    for (int t : cpus) {
        double t0 = now_s(); std::atomic<size_t> next{0}; std::vector<u64> part(t, 0); std::vector<std::thread> th;
        for (int k = 0; k < t; k++) th.emplace_back([&, k] {
            for (;;) { size_t i = next.fetch_add(16); if (i >= items.size()) break;
                for (size_t j = i; j < std::min(items.size(), i + 16); j++) part[k] += perft_run(items[j], rem); }
        });
        for (auto& x : th) x.join();
        u64 tot = 0; for (u64 v : part) tot += v; double dt = now_s() - t0;
        printf("cpu x%d: %llu nodes %.3fs %.2f Mnodes/s\n", t, (unsigned long long)tot, dt, tot / dt / 1e6);
    }
    if (gpu) {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLLibrary> lib = build_library(dev, {"chess.h", "kernels.metal"});
        id<MTLComputePipelineState> ps = make_pipe(dev, lib, "perft_k");
        id<MTLBuffer> bi = [dev newBufferWithBytes:items.data() length:items.size() * sizeof(Pos) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [dev newBufferWithLength:items.size() * 8 options:MTLResourceStorageModeShared];
        double t0 = now_s(); double worst = 0;
        size_t ck = chunk, used = 0; int ncb = 0;
        for (size_t base = 0; base < items.size(); base += used, ncb++) {
            PerftParams pr = {(uint32_t)std::min(ck, items.size() - base), (uint32_t)base, (uint32_t)rem, 0}; used = pr.n;
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ps]; [e setBuffer:bi offset:0 atIndex:0]; [e setBuffer:bo offset:0 atIndex:1];
            [e setBytes:&pr length:sizeof pr atIndex:2];
            [e dispatchThreads:MTLSizeMake(pr.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [e endEncoding]; double c0 = now_s(); [cb commit]; [cb waitUntilCompleted];
            double el = now_s() - c0; worst = std::max(worst, el);
            if (adaptive && ncb > 0) { if (el < 0.015 && ck < (1u << 20)) ck *= 2; else if (el > 0.030 && ck > 256) ck /= 2; }
        }
        double dt = now_s() - t0; u64 tot = 0; u64* o = (u64*)bo.contents; for (size_t i = 0; i < items.size(); i++) tot += o[i];
        printf("gpu: %llu nodes %.3fs %.2f Mnodes/s (longest command buffer %.0f ms, %d buffers)\n", (unsigned long long)tot, dt, tot / dt / 1e6, worst * 1e3, ncb);
    }
}
