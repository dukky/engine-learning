// Allocation and copies on the card (the CPU stand-in has its own in shim.h).
#pragma once
#ifndef GPU_EMU
static void* gpu_alloc(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) { fprintf(stderr, "out of GPU memory (%zu bytes)\n", n); exit(1); }
    cudaMemset(p, 0, n);
    return p;
}
static void gpu_fill(void* d, int v, size_t n) { cudaMemset(d, v, n); }
static void gpu_up(void* d, const void* s, size_t n) { cudaMemcpy(d, s, n, cudaMemcpyHostToDevice); }
static void gpu_down(void* d, const void* s, size_t n) { cudaMemcpy(d, s, n, cudaMemcpyDeviceToHost); }
static void gpu_sync() {
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); exit(1); }
}
#endif
