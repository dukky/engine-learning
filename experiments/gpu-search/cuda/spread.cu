// Random reads and writes over a growing part of the card's memory: does speed fall with the memory in use, and how?
//   nvcc -O3 cuda/spread.cu -o bin/spread; bin/spread [GB...]     two rounds, M accesses/s of 64 bytes by a warp's threads
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
__global__ void touch_k(int4* m, unsigned long long lines, int rounds, unsigned seed, int write, int* out) {
    unsigned long long x = (blockIdx.x * blockDim.x + threadIdx.x + 1ull) * 0x9E3779B97F4A7C15ull ^ seed * 0xD1342543DE82EF95ull;
    int sum = 0;
    for (int i = 0; i < rounds; i++) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        int4* at = m + (x >> 8) % lines * 4;
        const int4 a = at[0], b = at[1], c = at[2], d = at[3];
        sum += a.x + b.y + c.z + d.w;
        if (write) at[i & 3] = a;
    }
    if (sum == 123456789) *out = sum;
}
int main(int argc, char** argv) {
    size_t open = 0, all = 0;
    cudaMemGetInfo(&open, &all);
    double most = 0;
    for (int i = 1; i < argc; i++) most = atof(argv[i]) > most ? atof(argv[i]) : most;
    int4* m = nullptr;
    int* out = nullptr;
    if (cudaMalloc((void**)&m, (size_t)(most * (1 << 30))) != cudaSuccess || cudaMalloc((void**)&out, 64) != cudaSuccess) { printf("no %.1f GB (%zu MB free)\n", most, open >> 20); return 1; }
    cudaMemset(m, 0, (size_t)(most * (1 << 30)));
    for (int round = 0; round < 2; round++)
        for (int i = 1; i < argc; i++)
            for (int write = 0; write < 2; write++) {
                const unsigned long long lines = (unsigned long long)(atof(argv[i]) * (1 << 30)) / 64;
                const int threads = 256 * 256, rounds = 200;
                cudaDeviceSynchronize();
                const auto t = std::chrono::steady_clock::now();
                int launches = 0;
                double s = 0;
                while (s < 1) {
                    for (int k = 0; k < 4; k++, launches++) touch_k<<<threads / 256, 256>>>(m, lines, rounds, (unsigned)(launches + round * 1000003 + 1), write, out);
                    if (cudaDeviceSynchronize() != cudaSuccess) { printf("failed\n"); return 1; }
                    s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
                }
                printf("spread over %.1f GB of %.1f, %s: %.0f M a second\n", atof(argv[i]), most, write ? "read and write" : "read", (double)launches * threads * rounds / s / 1e6);
                fflush(stdout);
            }
}
