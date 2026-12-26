// Cost of single operations: chained (latency) with 1 warp a processor, and side by side (rate) with 16.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
typedef unsigned u32; typedef unsigned long long u64;
#define R4(x) x x x x
#define R16(x) R4(x) R4(x) R4(x) R4(x)
#define R64(x) R16(x) R16(x) R16(x) R16(x)
__device__ __forceinline__ u32 now(u32 dep) { u32 t; asm volatile("{ .reg .u32 x; and.b32 x, %1, 0; mov.u32 %0, %%clock; add.u32 %0, %0, x; }" : "=r"(t) : "r"(dep) : "memory"); return t; }
struct S { u32 w[256]; };
__constant__ u32 table[256] = {1, 2, 3};
template <int OP> __global__ void k(int rounds, u32* out, const u32* mem, u32 mask) {
    __shared__ S s;
    const u32 lane = threadIdx.x;
    volatile u32* v = s.w; volatile unsigned char* y = (volatile unsigned char*)s.w;
    u32 a = 0, b = lane, c = blockIdx.x * 7919u, d = rounds >> 4;
    for (int i = lane; i < 256; i += 32) s.w[i] = 0;
    __syncthreads();
    const u32 start = clock();
    while ((u32)clock() - start < 20000) {}
    const u32 t = now(a + b + c);
    for (int i = 0; i < rounds; i++) {
        if (OP == 0) { R64(a = v[a];) }
        if (OP == 1) { R64(a = v[a + lane];) }
        if (OP == 2) { R64(v[0] = b;) }
        if (OP == 3) { R64(v[lane] = b;) }
        if (OP == 4) { R64(a = y[a];) }
        if (OP == 5) { R64(a = __shfl_xor_sync(~0u, a, 1) + 1;) }
        if (OP == 6) { R64(a = __shfl_sync(~0u, a, 3) + 1;) }
        if (OP == 7) { R64(a = __popc(a) + b;) }
        if (OP == 8) { u64 z = a + mask; R64(z = (z << (d & 63)) ^ b;) a = (u32)(z >> 7); }
        if (OP == 9) { R64(a = a * b + d;) }
        if (OP == 10) { R64(a = __brev(a) + b;) }
        if (OP == 11) { R64(a = table[(a + lane * 0) & 255];) }
        if (OP == 12) { R16(c = mem[(c * 1664525u + 1013904223u) >> 4 & mask] + c;) }                            // chained loads from far memory, one address a warp
        if (OP == 13) { R16(c = mem[(c * 1664525u + lane * 2654435761u) >> 4 & mask] + c;) }                      // 32 addresses
        if (OP == 14) { R64(a = __ballot_sync(~0u, a > b) + 1;) }
        if (OP == 15) { R64(a = __clz(a) ^ b;) }
        if (OP == 16) { R64(a = (a ^ b) + d;) }
        if (OP == 17) { R16(if (__shfl_sync(~0u, a, 0) != 77u) { a = (a ^ b) + d; v[3] = a; }) }
        if (OP == 18) { R64(c = mem[c & 1023];) }  // near memory (level 2)
        if (OP == 19) { R64(c = __ldg(mem + (c & 1023));) }  // near memory (level 1)
    }
    const u32 e = now(a + b + c + d) - t;
    if (a + b + c + d == 123456789) out[1] = 1;
    if (!lane) atomicAdd(out, e >> 6);
}
template <int OP> void go(const char* name, const u32* mem, u32 mask, int each = 64) {
    u32* d; cudaMalloc(&d, 8);
    double r[3]; int j = 0;
    for (int warps : {1, 8, 16}) {
        u32 v; cudaMemset(d, 0, 8);
        const int rounds = 64;
        k<OP><<<28 * warps, 32>>>(rounds, d, mem, mask); { cudaError_t x = cudaMemcpy(&v, d, 4, cudaMemcpyDeviceToHost); if (x) { printf("%s: %s\n", name, cudaGetErrorString(x)); exit(1); } }
        r[j++] = v * 64.0 / (28 * warps) / rounds / each;
    }
    printf("%-44s one after another: %7.1f cycles; 8 warps %7.1f, 16 warps %7.1f = %.2f a cycle and processor\n", name, r[0], r[1], r[2], 16 / r[2]);
}
int main() {
    const u32 n = 1u << 29;  // 2 GB
    u32* m; cudaMalloc(&m, (size_t)n * 4); cudaMemset(m, 0, (size_t)n * 4);
    go<16>("xor and add (1 or 2 instructions)", m, 0); go<0>("load shared, one address", m, 0); go<1>("load shared, 32 addresses", m, 0); go<4>("load shared byte", m, 0);
    go<2>("store shared, one address", m, 0); go<3>("store shared, 32 addresses", m, 0); go<5>("shfl_xor + add", m, 0); go<6>("shfl + add", m, 0); go<14>("ballot + add", m, 0);
    go<7>("popc + add", m, 0); go<8>("64-bit shift + xor", m, 0); go<9>("multiply-add 32", m, 0); go<10>("brev", m, 0); go<15>("find", m, 0); go<11>("load constant table", m, 0);
    go<17>("branch (3 instructions)", m, 0, 16);
    go<18>("global load, near", m, 0); go<19>("ldg, near", m, 0);
    go<12>("global load, far, one address (+4 instr)", m, n - 1, 16); go<13>("global load, far, 32 addresses", m, n - 1, 16);
    go<12>("global load within 256 MB, one address", m, (1u << 26) - 1, 16); go<12>("global load within 32 MB, one address", m, (1u << 23) - 1, 16);
}
