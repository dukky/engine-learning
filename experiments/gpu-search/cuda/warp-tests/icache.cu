// Cycles an instruction of straight-line code by the length of the code (once round a loop) and the number of warps a processor.
#include <cuda_runtime.h>
#include <cstdio>
#define A1(k) asm volatile("add.s32 %0, %0, %1;" : "+r"(r##k) : "r"(s));
#define A8 A1(0) A1(1) A1(2) A1(3) A1(4) A1(5) A1(6) A1(7)
#define A64 A8 A8 A8 A8 A8 A8 A8 A8
#define A512 A64 A64 A64 A64 A64 A64 A64 A64
template <int N> __device__ __forceinline__ void body(int& r0, int& r1, int& r2, int& r3, int& r4, int& r5, int& r6, int& r7, int s) {
    if constexpr (N > 1) { body<N / 2>(r0, r1, r2, r3, r4, r5, r6, r7, s); body<N - N / 2>(r0, r1, r2, r3, r4, r5, r6, r7, s); }
    else { A512 }
}
template <int N> __global__ void k(int rounds, int skew, unsigned* out) {
    int r0 = threadIdx.x, r1 = 1, r2 = 2, r3 = 3, r4 = 4, r5 = 5, r6 = 6, r7 = 7;
    const unsigned start = clock();
    while ((unsigned)clock() - start < 100000u + blockIdx.x / 28 * skew) {}
    const unsigned t = clock();
    for (int i = 0; i < rounds; i++) body<N>(r0, r1, r2, r3, r4, r5, r6, r7, rounds);
    const unsigned e = clock() - t;
    if (r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7 == 123456789) out[1] = 1;
    if (!threadIdx.x) atomicAdd(out, e >> 8);
}
template <int N> void go() {
    unsigned* d; cudaMalloc(&d, 8);
    for (int warps : {1, 4, 8, 16}) for (int skew : {0, 1}) {
        const int rounds = 40 * 64 / N + 4; unsigned r;
        cudaMemset(d, 0, 8);
        k<N><<<28 * warps, 32>>>(rounds, skew ? 512 * N / 2 * (warps > 1) / (warps > 1 ? warps : 1) * 3 : 0, d);
        cudaMemcpy(&r, d, 4, cudaMemcpyDeviceToHost);
        printf("%6d instructions, %2d warps %s: %.2f cycles an instruction and warp, %.2f instructions a cycle and processor\n", N * 512, warps, skew ? "apart   " : "together", r * 256.0 / (28 * warps) / rounds / (N * 512.0), warps / (r * 256.0 / (28 * warps) / rounds / (N * 512.0)));
        if (warps == 1) break;
    }
}
int main() { go<1>(); go<2>(); go<4>(); go<6>(); go<8>(); go<12>(); go<16>(); go<24>(); go<32>(); go<48>(); }
