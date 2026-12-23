// Stands in for the CUDA toolkit so that search.cu can be built and run on a CPU (-DGPU_EMU): a "kernel"
// is run once per thread index, one after another. It checks the shared source under the CUDA branches;
// it says nothing about nvcc or about speed.
#pragma once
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
static inline void* gpu_alloc(size_t n) { return calloc(n, 1); }
static inline void gpu_up(void* d, const void* s, size_t n) { memcpy(d, s, n); }
static inline void gpu_down(void* d, const void* s, size_t n) { memcpy(d, s, n); }
static inline void gpu_sync() {}
