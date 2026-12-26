// Small blocks of code (about 16 instructions) visited in random order: cycles a visit by the number of blocks and warps.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#define C1(n) case n: a = (a ^ (b + n)) + d; b = (b ^ a) + (n * 77 + 1); d = (d ^ b) + a; a = (a ^ d) + b; b = (b ^ (a + n)) + d; d = (d ^ a) + b; break;
#define C8(n) C1(n) C1(n + 1) C1(n + 2) C1(n + 3) C1(n + 4) C1(n + 5) C1(n + 6) C1(n + 7)
#define C64(n) C8(n) C8(n + 8) C8(n + 16) C8(n + 24) C8(n + 32) C8(n + 40) C8(n + 48) C8(n + 56)
#define C512(n) C64(n) C64(n + 64) C64(n + 128) C64(n + 192) C64(n + 256) C64(n + 320) C64(n + 384) C64(n + 448)
__global__ void k(int rounds, unsigned mask, unsigned* out) {
    unsigned a = 1, b = 2, d = 3, x = blockIdx.x * 7919u + 1;
    unsigned start = clock();
    for (int i = 0; i < 300 + rounds; i++) {
        if (i == 300) start = clock();
        x = x * 1664525u + 1013904223u;
        switch (x >> 8 & mask) { C512(0) C512(512) C512(1024) C512(1536) }
    }
    const unsigned e = clock() - start;
    if (a + b + d == 123456789) out[1] = 1;
    if (!threadIdx.x) atomicAdd(out, e >> 6);
}
int main() {
    unsigned* d; cudaMalloc(&d, 8);
    for (int warps : {1, 2, 4, 8, 16}) for (unsigned n : {1u, 16u, 64u, 128u, 256u, 512u, 1024u, 2048u}) {
        unsigned r; cudaMemset(d, 0, 8);
        k<<<28 * warps, 32>>>(4000, n - 1, d);
        cudaError_t c = cudaMemcpy(&r, d, 4, cudaMemcpyDeviceToHost); if (c) { puts(cudaGetErrorString(c)); return 1; }
        const double cyc = r * 64.0 / (28 * warps) / 4000;
        printf("%2d warps, %4u blocks: %7.1f cycles a visit, %.3f visits a cycle and processor\n", warps, n, cyc, warps / cyc);
    }
}
