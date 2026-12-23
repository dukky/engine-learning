// The search of ../search.h on an NVIDIA card: search lanes stop at each net request (batched mode) and a
// second kernel serves the requests, a thread each. No SIMD-group operations are needed.
//   nvcc:  cuda/build.sh cuda W        CPU check without a card:  cuda/build.sh emu W
//   usage: search [--n N] [--nodes L] [--lanes K] [--seed S] [--features BITS] [--net FILE] [--rounds R] [--show]
#define GPU_CUDA 1
#define SPLIT_NET 1
#ifdef GPU_EMU
#include "shim.h"
#else
#include <cuda_runtime.h>
#define LAUNCH(kernel, threads, ...) kernel<<<((threads) + 255) / 256, 256>>>(__VA_ARGS__)
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
#include "../chess.h"
#include "../search.h"
#include "../positions.h"

struct StepParams { u32 lanes, slice, total, node_limit, max_depth, reset, feat; };

__global__ void step_k(LaneMem* all, const Pos* items, const GameKeys* games, SearchResult* out, u32* ctr,
                       StepParams prm, const short* W, short* acc, u32* list,
                       TTEntry* games_tt, KeepState* keep) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= prm.lanes) return;
    LaneMem* L = all + gid;
    if (prm.reset) { L->state = 0; L->rq.type = 0; }
    if (L->state == 2) return;
    if (L->state == 0) {
        u32 i = atomicAdd(&ctr[0], 1u);
        if (i >= prm.total) { L->state = 2; return; }
        Pos root = items[i];
        u32 feat = prm.feat;
        L->ttslot = games[i].slot & ~SLOT_FRESH;
        if (prm.feat & F_KEEP) feat = keep_load(L, keep + L->ttslot, games[i].slot, feat);
        search_init(L, root, prm.node_limit, (int)prm.max_depth, feat, W, acc + (size_t)gid * NET_ACC_STRIDE,
                    games + i);
        L->item = (int)i;
        L->state = 1;
    }
    if (search_step(L, prm.slice, W, acc, gid, 0u, true, (prm.feat & F_KEEP) ? games_tt : nullptr)) {
        out[L->item] = L->res;
        if (prm.feat & F_KEEP) keep_store(L, keep + L->ttslot, prm.feat);
        atomicAdd(&ctr[1], 1u);
        L->state = 0;
    }
    if (L->rq.type != 0) list[atomicAdd(&ctr[2], 1u)] = gid;
}

__global__ void prepare_k(u32* ctr) { ctr[3] = ctr[2]; ctr[2] = 0; }

#if NETW > 0
__global__ void eval_k(LaneMem* all, const u32* ctr, const short* W, short* acc, const u32* list) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ctr[3]) return;
    LaneMem* L = all + list[i];
    NetReq rq = L->rq;
    short* par = acc + (size_t)list[i] * NET_ACC_STRIDE + rq.ply * 2 * NETW;
    int s = 0;
    if (rq.type == 1) acc_apply_range(par, par + 2 * NETW, W, rq.lo, rq.hi, rq.n, 0u, 1u);
    else if (rq.type == 3) s = acc_apply_dot_range(par, par + 2 * NETW, W, rq.lo, rq.hi, rq.n, (int)rq.stm, 0u, 1u);
    else s = net_dot_range(par, (int)rq.stm, W, 0u, 1u);
    if (rq.type != 1) L->evalres = net_term(s, (int)rq.stm, W);
    L->rq.type = 0;
}
#endif

#ifndef GPU_EMU
static void* gpu_alloc(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) { fprintf(stderr, "out of GPU memory (%zu bytes)\n", n); exit(1); }
    cudaMemset(p, 0, n);
    return p;
}
static void gpu_up(void* d, const void* s, size_t n) { cudaMemcpy(d, s, n, cudaMemcpyHostToDevice); }
static void gpu_down(void* d, const void* s, size_t n) { cudaMemcpy(d, s, n, cudaMemcpyDeviceToHost); }
static void gpu_sync() {
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); exit(1); }
}
#endif

int main(int argc, char** argv) {
    int n = 512, nodes = 1000, lanes = 4096, rounds = 8;
    u32 features = 0;
    bool show = false;
    std::string net;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--show") show = true;
        else if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); return 2; }
        else if (a == "--net") net = argv[++i];
        else {
            unsigned long long v = std::stoull(argv[++i]);
            if (a == "--n") n = (int)v;
            else if (a == "--nodes") nodes = (int)v;
            else if (a == "--lanes") lanes = (int)v;
            else if (a == "--rounds") rounds = (int)v;
            else if (a == "--features") features = (u32)v;
            else if (a == "--seed") rng_s ^= (u64)v * 0x9E3779B97F4A7C15ull;
            else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        }
    }
    lanes = std::min(lanes, n);
    std::vector<short> weights(8, 0);
#if NETW > 0
    weights.assign(NET_WSIZE, 0);
    FILE* f = fopen(net.c_str(), "rb");
    if (!f || fread(weights.data(), 2, weights.size(), f) != weights.size()) {
        fprintf(stderr, "--net FILE with %zu weights is needed\n", weights.size());
        return 1;
    }
    fclose(f);
#endif
    auto pos = make_positions(n);
    std::vector<GameKeys> history(n, GameKeys{});
    auto* d_lanes = (LaneMem*)gpu_alloc((size_t)lanes * sizeof(LaneMem));
    auto* d_items = (Pos*)gpu_alloc(n * sizeof(Pos));
    auto* d_games = (GameKeys*)gpu_alloc(n * sizeof(GameKeys));
    auto* d_out = (SearchResult*)gpu_alloc(n * sizeof(SearchResult));
    auto* d_ctr = (u32*)gpu_alloc(4 * sizeof(u32));
    auto* d_w = (short*)gpu_alloc(weights.size() * 2);
    auto* d_acc = (short*)gpu_alloc((size_t)lanes * NET_ACC_STRIDE * 2);
    auto* d_list = (u32*)gpu_alloc((size_t)lanes * 4);
    // one kept table per position; these are unrelated positions, so each search starts fresh
    auto* d_tt = (TTEntry*)gpu_alloc((features & F_KEEP) ? (size_t)n * TT_SIZE * sizeof(TTEntry) : 16);
    auto* d_keep = (KeepState*)gpu_alloc((features & F_KEEP) ? (size_t)n * sizeof(KeepState) : 16);
    for (int i = 0; i < n; ++i) history[i].slot = (u32)i | SLOT_FRESH;
    gpu_up(d_items, pos.data(), n * sizeof(Pos));
    gpu_up(d_games, history.data(), n * sizeof(GameKeys));
    gpu_up(d_w, weights.data(), weights.size() * 2);
    StepParams prm = {(u32)lanes, 8, (u32)n, (u32)nodes, 40, 1, features};
    auto start = std::chrono::steady_clock::now();
    u32 done = 0;
    while (done < (u32)n) {
        for (int r = 0; r < rounds; ++r, prm.reset = 0) {
            LAUNCH(step_k, lanes, d_lanes, d_items, d_games, d_out, d_ctr, prm, d_w, d_acc, d_list, d_tt, d_keep);
            LAUNCH(prepare_k, 1, d_ctr);
#if NETW > 0
            LAUNCH(eval_k, lanes, d_lanes, d_ctr, d_w, d_acc, d_list);
#endif
        }
        gpu_sync();
        gpu_down(&done, d_ctr + 1, 4);
    }
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::vector<SearchResult> results(n);
    gpu_down(results.data(), d_out, n * sizeof(SearchResult));
    unsigned long long total = 0;
    for (const auto& r : results) total += r.nodes;
    printf("cuda%s w=%d lanes=%d: %llu nodes %.3fs %.3f Mnodes/s (lane %zu bytes)\n",
#ifdef GPU_EMU
           " (CPU emulation)",
#else
           "",
#endif
           NETW, lanes, total, seconds, total / seconds / 1e6, sizeof(LaneMem));
    if (show)
        for (int i = 0; i < n; ++i) {
            const auto& r = results[i];
            u32 m = r.move;
            char s[6] = {(char)('a' + (m & 7)), (char)('1' + ((m & 63) >> 3)), (char)('a' + ((m >> 6) & 7)),
                         (char)('1' + (((m >> 6) & 63) >> 3)), 0, 0};
            if ((m >> 12) >= 8) s[4] = "nbrq"[(m >> 12) & 3];
            printf("  %d %s score %d nodes %u depth %d\n", i, m ? s : "0000", r.score, r.nodes, r.depth);
        }
    return 0;
}
