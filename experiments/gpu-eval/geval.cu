// geval.swift for an NVIDIA GPU: same C interface and results, single precision, CUDA 12.x + cuBLAS.
// Without a value net (d[3] = 0) only the policy is computed. GEVAL_EXTRA=H1xH2: another net of that shape, random weights, is
// evaluated with every batch and thrown away: the time of a larger net in the same search tree.
//   nvcc -O3 -arch=sm_61 -shared -Xcompiler -fPIC geval.cu -lcublas -o libgeval.so
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do { auto e_ = (x); if ((int)e_) { fprintf(stderr, "%s:%d error %d\n", __FILE__, __LINE__, (int)e_); exit(1); } } while (0)
static const int MOVES = 64, NPOL = 4162;

__global__ void sparse(const uint16_t *idx, const float *w, const float *b, float *out, int h1, int B) { // one block per position
    int p = blockIdx.x; if (p >= B) return;
    for (int j = threadIdx.x; j < h1; j += blockDim.x) {
        float s = b[j];
        for (int k = 0; k < 36; k++) { int i = idx[p * 36 + k]; if (i == 0xffff) break; s += w[(size_t)i * h1 + j]; }
        out[(size_t)p * h1 + j] = fmaxf(s, 0);
    }
}
__global__ void policy(const uint16_t *mv, const uint16_t *pos, const float *w, const float *b2, const float *bp, const float *h, float *out, int h2, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return;
    const float *a = w + (size_t)mv[t] * h2, *x = h + (size_t)pos[t] * h2; float s = bp[mv[t]];
    for (int i = 0; i < h2; i++) s += a[i] * fmaxf(x[i] + b2[i], 0);
    out[t] = s;
}
__global__ void value(const float *h, const float *b2, const float *w1, const float *b1, const float *w3, const float *b3, float *out, int h2, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x; if (p >= n) return;
    float o[3] = {b3[0], b3[1], b3[2]};
    for (int j = 0; j < 32; j++) {
        float v = b1[j];
        for (int i = 0; i < h2; i++) v += fmaxf(h[p * h2 + i] + b2[i], 0) * w1[i * 32 + j];
        v = fmaxf(v, 0); for (int k = 0; k < 3; k++) o[k] += v * w3[j * 3 + k];
    }
    float m = fmaxf(o[0], fmaxf(o[1], o[2])), s = 0;
    for (int k = 0; k < 3; k++) { o[k] = expf(o[k] - m); s += o[k]; }
    for (int k = 0; k < 3; k++) out[p * 3 + k] = o[k] / s;
}

struct Slot { uint8_t *hin, *din; float *hout, *dout; cudaEvent_t done; };
struct Geval { // h1, h2 of the policy trunk, then of the value trunk
    int h1[2], h2[2], maxB, nets; const float *w[14]; float *x[2], *y[2]; int e1, e2; const float *ew[3], *ew3; float *ex, *ey, *el; cudaStream_t s; cublasHandle_t blas; std::vector<Slot> slots;
};
static const float *up(const float *p, size_t n) { float *d; CK(cudaMalloc(&d, n * 4)); CK(cudaMemcpy(d, p, n * 4, cudaMemcpyHostToDevice)); return d; }

extern "C" void *geval_open(const uint32_t *d, const float *const *p) {
    int n = 0; if (cudaGetDeviceCount(&n) || !n) return nullptr;
    CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
    Geval *g = new Geval; int in = d[0], a = d[1], b = d[2], c = d[3], e = d[4]; g->maxB = d[5];
    g->h1[0] = a; g->h2[0] = b; g->h1[1] = c; g->h2[1] = e;
    size_t size[14] = {(size_t)in * a, (size_t)a, (size_t)a * b, (size_t)b, (size_t)NPOL * b, NPOL, (size_t)in * c, (size_t)c, (size_t)c * e, (size_t)e, (size_t)e * 32, 32, 96, 3};
    g->nets = c ? 2 : 1;
    for (int i = 0; i < (c ? 14 : 6); i++) g->w[i] = up(p[i], size[i]);
    g->e1 = g->e2 = 0; if (const char *x = getenv("GEVAL_EXTRA")) if (sscanf(x, "%dx%d", &g->e1, &g->e2) != 2) return nullptr;
    if (g->e1) {
        auto rnd = [](size_t n, float s) { std::vector<float> v(n); for (auto &x : v) x = s * (2.f * rand() / RAND_MAX - 1.f); return v; };
        g->ew[0] = up(rnd((size_t)in * g->e1, 0.1f).data(), (size_t)in * g->e1); g->ew[1] = up(rnd((size_t)g->e1 * g->e2, 0.01f).data(), (size_t)g->e1 * g->e2);
        g->ew[2] = up(rnd((size_t)NPOL * g->e2, 0.1f).data(), (size_t)NPOL * g->e2); std::vector<float> z(g->e1 > NPOL ? g->e1 : NPOL, 0.f); g->ew3 = up(z.data(), z.size());
        CK(cudaMalloc(&g->ex, (size_t)g->maxB * g->e1 * 4)); CK(cudaMalloc(&g->ey, (size_t)g->maxB * g->e2 * 4)); CK(cudaMalloc(&g->el, (size_t)g->maxB * MOVES * 4));
    }
    for (int k = 0; k < g->nets; k++) { CK(cudaMalloc(&g->x[k], (size_t)g->maxB * g->h1[k] * 4)); CK(cudaMalloc(&g->y[k], (size_t)g->maxB * g->h2[k] * 4)); }
    CK(cudaStreamCreate(&g->s)); CK(cublasCreate(&g->blas)); CK(cublasSetStream(g->blas, g->s));
    for (uint32_t i = 0; i < d[6]; i++) {
        Slot s; size_t ni = (size_t)g->maxB * (72 + MOVES * 4), no = (size_t)g->maxB * (MOVES + 3) * 4;
        CK(cudaHostAlloc(&s.hin, ni, 0)); CK(cudaMalloc(&s.din, ni)); CK(cudaHostAlloc(&s.hout, no, 0)); CK(cudaMalloc(&s.dout, no)); CK(cudaEventCreate(&s.done));
        g->slots.push_back(s);
    }
    return g;
}
// 0 inputs u16 [n][36], 1 move rows u16, 2 position of each move u16, 3 logits f32, 4 win/draw/loss f32 [n][3]
extern "C" void *geval_buffer(void *h, uint32_t slot, uint32_t which) {
    Geval *g = (Geval *)h; Slot &s = g->slots[slot]; size_t B = g->maxB;
    switch (which) { case 0: return s.hin; case 1: return s.hin + B * 72; case 2: return s.hin + B * (72 + MOVES * 2); case 3: return s.hout + B * 3; default: return s.hout; }
}
extern "C" void geval_submit(void *h, uint32_t slot, uint32_t n, uint32_t moves) {
    Geval *g = (Geval *)h; Slot &s = g->slots[slot]; size_t B = g->maxB; cudaStream_t q = g->s; const float one = 1, zero = 0;
    size_t m1 = B * 72, m2 = B * (72 + MOVES * 2);
    CK(cudaMemcpyAsync(s.din, s.hin, n * 72, cudaMemcpyHostToDevice, q));
    if (moves) { CK(cudaMemcpyAsync(s.din + m1, s.hin + m1, moves * 2, cudaMemcpyHostToDevice, q)); CK(cudaMemcpyAsync(s.din + m2, s.hin + m2, moves * 2, cudaMemcpyHostToDevice, q)); }
    for (int k = 0; k < g->nets; k++) {
        const float *const *w = g->w + 6 * k; int a = g->h1[k], b = g->h2[k];
        sparse<<<n, 256, 0, q>>>((const uint16_t *)s.din, w[0], w[1], g->x[k], a, n);
        CK(cublasSgemm(g->blas, CUBLAS_OP_N, CUBLAS_OP_N, b, n, a, &one, w[2], b, g->x[k], a, &zero, g->y[k], b));
    }
    if (moves) policy<<<(moves + 127) / 128, 128, 0, q>>>((const uint16_t *)(s.din + m1), (const uint16_t *)(s.din + m2), g->w[4], g->w[3], g->w[5], g->y[0], s.dout + B * 3, g->h2[0], moves);
    if (g->e1) {
        sparse<<<n, 256, 0, q>>>((const uint16_t *)s.din, g->ew[0], g->ew3, g->ex, g->e1, n);
        CK(cublasSgemm(g->blas, CUBLAS_OP_N, CUBLAS_OP_N, g->e2, n, g->e1, &one, g->ew[1], g->e2, g->ex, g->e1, &zero, g->ey, g->e2));
        if (moves) policy<<<(moves + 127) / 128, 128, 0, q>>>((const uint16_t *)(s.din + m1), (const uint16_t *)(s.din + m2), g->ew[2], g->ew3, g->ew3, g->ey, g->el, g->e2, moves);
    }
    if (g->nets == 2) value<<<(n + 31) / 32, 32, 0, q>>>(g->y[1], g->w[9], g->w[10], g->w[11], g->w[12], g->w[13], s.dout, g->h2[1], n);
    if (g->nets == 2) CK(cudaMemcpyAsync(s.hout, s.dout, n * 12, cudaMemcpyDeviceToHost, q));
    if (moves) CK(cudaMemcpyAsync(s.hout + B * 3, s.dout + B * 3, moves * 4, cudaMemcpyDeviceToHost, q));
    CK(cudaEventRecord(s.done, q));
}
// Waits for the slot's batch. (No GPU time here: 0.)
extern "C" int64_t geval_wait(void *h, uint32_t slot) {
    Geval *g = (Geval *)h; return cudaEventSynchronize(g->slots[slot].done) ? -2 : 0;
}
