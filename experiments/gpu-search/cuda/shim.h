// Stands in for the CUDA toolkit so that search.cu can be built and run on a CPU (-DGPU_EMU): a "kernel"
// is run once per thread index, one after another. It checks the shared source under the CUDA branches;
// it says nothing about nvcc or about speed.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define __host__
#define __device__
#define __global__
struct int4 { int x, y, z, w; };
struct Dim3 { unsigned x = 0, y = 0, z = 0; };
static Dim3 blockIdx, threadIdx, blockDim;
static inline unsigned atomicAdd(unsigned* p, unsigned v) { unsigned old = *p; *p += v; return old; }
static inline unsigned atomicCAS(unsigned* p, unsigned was, unsigned v) { unsigned old = *p; if (old == was) *p = v; return old; }
static inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { unsigned long long old = *p; *p += v; return old; }
// As on the card, the thread count is rounded up to whole blocks of 256, so a kernel must bound itself.
#define LAUNCH(kernel, threads, ...)                                                  \
    for (unsigned t_ = 0; t_ < ((unsigned)(threads) + 255) / 256 * 256; ++t_) {       \
        blockDim.x = 256; blockIdx.x = t_ / 256; threadIdx.x = t_ % 256;              \
        kernel(__VA_ARGS__);                                                          \
    }
#ifdef GPU_WARP
// Real warps for the step kernel: 32 coroutines that meet at every exchange between threads (cuda/build.sh warp rds).
#include <ucontext.h>
#define __shared__ static
struct Warp {
    ucontext_t home, at[32];
    char* stack = (char*)malloc(32 * 262144);
    bool over[32];
    unsigned slot[2][32], met[32], lane;
    void (*body)(void*);
    void* arg;
    static Warp& get() { static Warp w; return w; }
    static void entry() { Warp& w = get(); w.body(w.arg); w.over[w.lane] = true; swapcontext(&w.at[w.lane], &w.home); }
    void run(unsigned first, void (*b)(void*), void* a) {
        body = b; arg = a;
        for (lane = 0; lane < 32; lane++) {
            getcontext(&at[lane]);
            at[lane].uc_stack.ss_sp = stack + lane * 262144; at[lane].uc_stack.ss_size = 262144; at[lane].uc_link = &home;
            over[lane] = false; met[lane] = 0;
            makecontext(&at[lane], entry, 0);
        }
        for (unsigned left = 32; left;) {
            unsigned ended = 0;
            for (lane = 0; lane < 32; lane++) {
                if (over[lane]) continue;
                threadIdx.x = first + lane;
                swapcontext(&home, &at[lane]);
                ended += over[lane];
            }
            if (ended && ended != left) { fprintf(stderr, "a warp's threads did not meet\n"); abort(); }
            left -= ended;
        }
    }
    const unsigned* meet(unsigned v) {
        const unsigned me = lane, k = met[me]++ & 1;
        slot[k][me] = v;
        swapcontext(&at[me], &home);
        return slot[k];
    }
};
static inline unsigned __ballot_sync(unsigned, bool v) { const unsigned* s = Warp::get().meet(v); unsigned r = 0; for (int i = 0; i < 32; i++) r |= (unsigned)(s[i] != 0) << i; return r; }
static inline unsigned __shfl_sync(unsigned, unsigned v, int from) { return Warp::get().meet(v)[from]; }
static inline unsigned __shfl_up_sync(unsigned, unsigned v, int off) { const int me = Warp::get().lane; const unsigned* s = Warp::get().meet(v); return me >= off ? s[me - off] : v; }
static inline void __syncwarp() { Warp::get().meet(0); }
static inline int __popc(unsigned v) { return __builtin_popcount(v); }
static inline int4 make_int4(int x, int y, int z, int w) { return int4{x, y, z, w}; }
#define LAUNCH_WARPS(block, kernel, threads, ...)                                                        \
    for (unsigned t_ = 0; t_ < ((unsigned)(threads) + (block) - 1) / (block) * (block); t_ += 32) {       \
        blockDim.x = (block); blockIdx.x = t_ / (block);                                                 \
        auto body_ = [&] { kernel(__VA_ARGS__); };                                                       \
        Warp::get().run(t_ % (block), [](void* b) { (*(decltype(body_)*)b)(); }, &body_);                 \
    }
#endif
static inline void* gpu_alloc(size_t n) { return calloc(n, 1); }
static inline void gpu_up(void* d, const void* s, size_t n) { memcpy(d, s, n); }
static inline void gpu_down(void* d, const void* s, size_t n) { memcpy(d, s, n); }
static inline void gpu_sync() {}
// What the host's side of a tune calls by its CUDA name; here everything happens at once.
enum { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
static inline int cudaMemcpyAsync(void* d, const void* s, size_t n, int) { memcpy(d, s, n); return 0; }
