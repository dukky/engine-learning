// Is the net kernel limited by how it reads memory? The same update-plus-output requests three ways:
//   thread: a thread per request, 16-bit loads (the old kernel)
//   warp16: a warp per request, still 16-bit loads
//   warp128: a warp per request, 16-byte loads (the new kernel)
// Prints requests per second for each. usage: memtest [requests] [seconds per mode]
#define GPU_CUDA 1
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../chess.h"
#include "../search.h"

struct Req { u32 lo, hi, n, stm; };

__global__ void thread_k(const Req* reqs, u32 count, const short* W, short* acc, int* out) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Req r = reqs[i];
    short* par = acc + (size_t)i * NET_ACC_STRIDE;
    out[i] = acc_apply_dot_range(par, par + 2 * NETW, W, r.lo, r.hi, r.n, (int)r.stm, 0u, 1u);
}
__global__ void warp16_k(const Req* reqs, u32 count, const short* W, short* acc, int* out) {
    u32 g = blockIdx.x * blockDim.x + threadIdx.x, i = g / 32, lane = g % 32;
    if (i >= count) return;
    Req r = reqs[i];
    short* par = acc + (size_t)i * NET_ACC_STRIDE;
    int s = acc_apply_dot_range(par, par + 2 * NETW, W, r.lo, r.hi, r.n, (int)r.stm, lane, 32u);
    for (int off = 16; off; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (!lane) out[i] = s;
}
__global__ void warp128_k(const Req* reqs, u32 count, const short* W, short* acc, int* out) {
    u32 g = blockIdx.x * blockDim.x + threadIdx.x, i = g / 32, lane = g % 32;
    if (i >= count) return;
    Req r = reqs[i];
    short* par = acc + (size_t)i * NET_ACC_STRIDE;
    int s = 0;
    for (u32 c = lane; c < NETW / 8; c += 32) s += net_chunk8(par, par + 2 * NETW, W, 3u, r.lo, r.hi, r.n, (int)r.stm, c);
    for (int off = 16; off; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (!lane) out[i] = s;
}

static void ok(cudaError_t e) {
    if (e != cudaSuccess) { fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); exit(1); }
}

int main(int argc, char** argv) {
    u32 count = argc > 1 ? atoi(argv[1]) : 4096;
    double seconds = argc > 2 ? atof(argv[2]) : 3;
    std::vector<short> weights(NET_WSIZE);
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = (short)((int)(mix64(i + 7) % 129) - 64);
    std::vector<Req> reqs(count);
    for (u32 i = 0; i < count; ++i) {
        u64 r = mix64(i + 1000);
        int us = r & 1, pt = (r >> 1) % 6, from = (r >> 8) & 63, to = (r >> 16) & 63;
        reqs[i] = {pack_e(pt, us, from, 0) | (pack_e(pt, us, to, 1) << 16), pack_e(1, us ^ 1, to, 0),
                   (u32)((r >> 24) % 3 ? 2 : 3), (u32)us};
    }
    short *dW, *dAcc;
    Req* dReq;
    int* dOut;
    ok(cudaMalloc(&dW, weights.size() * 2));
    ok(cudaMalloc(&dAcc, (size_t)count * NET_ACC_STRIDE * 2));
    ok(cudaMalloc(&dReq, count * sizeof(Req)));
    ok(cudaMalloc(&dOut, count * 4));
    ok(cudaMemset(dAcc, 0, (size_t)count * NET_ACC_STRIDE * 2));
    ok(cudaMemcpy(dW, weights.data(), weights.size() * 2, cudaMemcpyHostToDevice));
    ok(cudaMemcpy(dReq, reqs.data(), count * sizeof(Req), cudaMemcpyHostToDevice));
    std::vector<int> first(count), got(count);
    const char* names[3] = {"thread ", "warp16 ", "warp128"};
    for (int mode = 0; mode < 3; ++mode) {
        u64 done = 0;
        auto start = std::chrono::steady_clock::now();
        double took = 0;
        do {
            for (int k = 0; k < 8; ++k, done += count) {
                if (mode == 0) thread_k<<<(count + 255) / 256, 256>>>(dReq, count, dW, dAcc, dOut);
                else if (mode == 1) warp16_k<<<(count * 32 + 255) / 256, 256>>>(dReq, count, dW, dAcc, dOut);
                else warp128_k<<<(count * 32 + 255) / 256, 256>>>(dReq, count, dW, dAcc, dOut);
            }
            ok(cudaDeviceSynchronize());
            took = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        } while (took < seconds);
        ok(cudaMemcpy(got.data(), dOut, count * 4, cudaMemcpyDeviceToHost));
        if (!mode) first = got;
        printf("w=%d %s: %.2f M requests/s, outputs %s\n", NETW, names[mode], done / took / 1e6,
               got == first ? "equal" : "DIFFER");
    }
    return 0;
}
