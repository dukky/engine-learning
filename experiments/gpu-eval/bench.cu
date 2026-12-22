// The measurement of bench.swift on an NVIDIA GPU (CUDA 12.x + cuBLAS, single precision:
// Pascal has no faster half precision). Same nets, arguments and table; transfers go
// through pinned memory and are part of every figure. Convolutions are done as im2col + GEMM.
//   nvcc -O3 -arch=sm_61 bench.cu -lcublas -o gpu-bench
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#define CK(x) do { auto e_ = (x); if ((int)e_) { fprintf(stderr, "%s:%d error %d\n", __FILE__, __LINE__, (int)e_); exit(1); } } while (0)

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static cublasHandle_t H; static cudaStream_t S;
static std::vector<void *> dev_, host_;
static float *dalloc(size_t n) { float *p; CK(cudaMalloc(&p, n * 4)); dev_.push_back(p); return p; }
template <class T> static T *halloc(size_t n) { T *p; CK(cudaHostAlloc(&p, n * sizeof(T), 0)); host_.push_back(p); return p; }
static float *weight(size_t n, float s) {
    std::vector<float> v(n); for (auto &x : v) x = s * (2.f * rand() / RAND_MAX - 1.f);
    float *d = dalloc(n); CK(cudaMemcpy(d, v.data(), n * 4, cudaMemcpyHostToDevice)); return d;
}
static double macs;
/// y[N][b] = x[N][a] W[a][b]
static void gemm(const float *x, const float *w, float *y, int N, int a, int b) {
    const float one = 1, zero = 0;
    CK(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_N, b, N, a, &one, w, b, x, a, &zero, y, b));
}
template <class... K, class... A> static void run(void (*k)(K...), int threads, A... a) { k<<<(threads + 255) / 256, 256, 0, S>>>(a...); }

__global__ void sparse(const unsigned short *idx, const float *w, float *out, int h1, int B) { // one block per position
    int p = blockIdx.x; if (p >= B) return;
    for (int j = threadIdx.x; j < h1; j += blockDim.x) {
        float s = 0;
        for (int k = 0; k < 36; k++) { int i = idx[p * 36 + k]; if (i == 0xffff) break; s += w[(size_t)i * h1 + j]; }
        out[(size_t)p * h1 + j] = s > 0 ? s : 0;
    }
}
__global__ void head(const unsigned short *mv, const float *w, const float *h, float *out, int h2, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return;
    const float *a = w + (size_t)mv[t] * h2, *b = h + (size_t)(t / 40) * h2; float s = 0;
    for (int i = 0; i < h2; i++) s += a[i] * fmaxf(b[i], 0);
    out[t] = s;
}
__global__ void embed(const unsigned char *code, const float *w, const float *pos, float *x, int C, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return;
    int s = t / C, c = t % C; x[t] = w[code[s] * C + c] + pos[(s % 64) * C + c];
}
__global__ void im2col(const float *x, float *o, int C, int n) { // [B][64][C] -> [B*64][9][C]
    int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return;
    int c = t % C, s = (t / C) % 64, p = t / C / 64, r = s / 8, f = s % 8;
    for (int k = 0; k < 9; k++) {
        int rr = r + k / 3 - 1, ff = f + k % 3 - 1; bool in = rr >= 0 && rr < 8 && ff >= 0 && ff < 8;
        o[((size_t)(p * 64 + s) * 9 + k) * C + c] = in ? x[((size_t)p * 64 + rr * 8 + ff) * C + c] : 0;
    }
}
__global__ void relu_add(float *y, const float *skip, const float *bias, int C, int n, int relu) {
    int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return;
    float v = y[t] + bias[t % C] + (skip ? skip[t] : 0); y[t] = relu && v < 0 ? 0 : v;
}
__global__ void rms(const float *x, float *y, const float *g, int C, int rows) { // one block per token
    int r = blockIdx.x; if (r >= rows) return;
    __shared__ float part[32]; int w = threadIdx.x; float s = 0;
    for (int c = w; c < C; c += 32) s += x[(size_t)r * C + c] * x[(size_t)r * C + c];
    part[w] = s; __syncthreads(); s = 0;
    for (int i = 0; i < 32; i++) s += part[i];
    s = rsqrtf(s / C + 1e-3f);
    for (int c = w; c < C; c += 32) y[(size_t)r * C + c] = x[(size_t)r * C + c] * s * g[c];
}
__global__ void attend(const float *qkv, const float *bias, float *o, int C, int blocks) { // one block per (position, head), 64 threads = query squares
    int b = blockIdx.x; if (b >= blocks) return;
    int p = b / 8, h = b % 8, hd = C / 8, t = threadIdx.x;
    __shared__ float K[64 * 48], V[64 * 48];
    const float *in = qkv + ((size_t)p * 64 + t) * 3 * C; float q[48], a[64];
    for (int i = 0; i < hd; i++) { q[i] = in[h * hd + i]; K[t * hd + i] = in[C + h * hd + i]; V[t * hd + i] = in[2 * C + h * hd + i]; }
    __syncthreads();
    float m = -1e30f, sc = rsqrtf((float)hd), sum = 0;
    for (int j = 0; j < 64; j++) { float s = 0; for (int i = 0; i < hd; i++) s += q[i] * K[j * hd + i]; a[j] = s * sc + bias[(h * 64 + t) * 64 + j]; m = fmaxf(m, a[j]); }
    for (int j = 0; j < 64; j++) { a[j] = expf(a[j] - m); sum += a[j]; }
    sum = 1 / sum;
    for (int i = 0; i < hd; i++) { float s = 0; for (int j = 0; j < 64; j++) s += a[j] * V[j * hd + i]; o[((size_t)p * 64 + t) * C + h * hd + i] = s * sum; }
}
__global__ void fromto(const float *f, const float *g, const unsigned short *mv, float *out, int D, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return;
    int p = t / 40, m = mv[t] & 4095; const float *a = f + ((size_t)p * 64 + m / 64) * D, *b = g + ((size_t)p * 64 + m % 64) * D; float s = 0;
    for (int i = 0; i < D; i++) s += a[i] * b[i];
    out[t] = s;
}

struct Net { std::function<void()> submit; double macs; };

static Net mlp(int h1, int h2, int B) {
    float *w1 = weight((size_t)4612 * h1, .1f), *w2 = weight((size_t)h1 * h2, .05f), *wp = weight((size_t)4162 * h2, .1f);
    float *x = dalloc((size_t)B * h1), *y = dalloc((size_t)B * h2), *o = dalloc(B * 40);
    auto *hi = halloc<unsigned short>(B * 76); float *ho = halloc<float>(B * 40); auto *di = (unsigned short *)dalloc(B * 38);
    for (int i = 0; i < B * 36; i++) hi[i] = i % 36 < 28 ? rand() % 4612 : 0xffff;
    for (int i = 0; i < B * 40; i++) hi[B * 36 + i] = rand() % 4162;
    return {[=] {
        CK(cudaMemcpyAsync(di, hi, B * 152, cudaMemcpyHostToDevice, S));
        sparse<<<B, 256, 0, S>>>(di, w1, x, h1, B);
        gemm(x, w2, y, B, h1, h2);
        run(head, B * 40, (const unsigned short *)di + B * 36, (const float *)wp, (const float *)y, o, h2, B * 40);
        CK(cudaMemcpyAsync(ho, o, B * 160, cudaMemcpyDeviceToHost, S));
    }, 28. * h1 + (double)h1 * h2 + 40. * h2};
}

static Net deep(bool conv, int C, int L, int B) {
    int T = B * 64; macs = 0; float sc = 1 / sqrtf((float)C);
    float *emb = weight(256 * C, sc), *pos = weight(64 * C, sc), *bias = weight(4 * C + 64, .01f), *one = weight(C, 1);
    size_t N = (size_t)T * C;
    float *x = dalloc(N), *y = dalloc(N), *z = dalloc(N * (conv ? 9 : 3)), *u = dalloc(N * 2);
    auto *hi = halloc<unsigned char>(B * 144); auto *di = (unsigned char *)dalloc(B * 36); float *ho = halloc<float>(B * 43), *o = dalloc(B * 43);
    for (int i = 0; i < T; i++) hi[i] = rand() % 77;
    auto *mv = (unsigned short *)(hi + T); for (int i = 0; i < B * 40; i++) mv[i] = rand() % 4096;
    std::vector<std::vector<float *>> w;
    for (int l = 0; l < L; l++) {
        if (conv) { w.push_back({weight((size_t)9 * C * C, sc / 3), weight((size_t)9 * C * C, sc / 3)}); macs += 2. * 9 * C * C * 64; }
        else { w.push_back({weight((size_t)3 * C * C, sc), weight((size_t)C * C, sc), weight((size_t)2 * C * C, sc), weight((size_t)2 * C * C, sc), weight(8 * 4096, .1f)}); macs += 64. * 8 * C * C + 2. * 4096 * C; }
    }
    float *wf = weight(64 * C, sc), *wt = weight(64 * C, sc), *wv = weight(8 * C, sc), *v1 = weight(512 * 64, .05f), *v2 = weight(192, .1f);
    float *f = dalloc((size_t)T * 64), *g = dalloc((size_t)T * 64), *v = dalloc((size_t)T * 8), *vh = dalloc((size_t)B * 64);
    macs += 64. * 136 * C + 4096. * 64 + 512 * 64 + 192;
    return {[=] {
        const float *none = nullptr;
        CK(cudaMemcpyAsync(di, hi, B * 144, cudaMemcpyHostToDevice, S));
        run(embed, (int)N, (const unsigned char *)di, (const float *)emb, (const float *)pos, x, C, (int)N);
        for (auto &k : w) {
            if (conv) {
                run(im2col, (int)N, (const float *)x, z, C, (int)N); gemm(z, k[0], y, T, 9 * C, C); run(relu_add, (int)N, y, none, (const float *)bias, C, (int)N, 1);
                run(im2col, (int)N, (const float *)y, z, C, (int)N); gemm(z, k[1], u, T, 9 * C, C); run(relu_add, (int)N, u, (const float *)x, (const float *)bias, C, (int)N, 1);
                CK(cudaMemcpyAsync(x, u, N * 4, cudaMemcpyDeviceToDevice, S));
            } else {
                rms<<<T, 32, 0, S>>>(x, y, one, C, T); gemm(y, k[0], z, T, C, 3 * C);
                attend<<<B * 8, 64, 0, S>>>(z, k[4], y, C, B * 8);
                gemm(y, k[1], u, T, C, C); run(relu_add, (int)N, x, (const float *)u, (const float *)bias, C, (int)N, 0);
                rms<<<T, 32, 0, S>>>(x, y, one, C, T); gemm(y, k[2], u, T, C, 2 * C); run(relu_add, (int)N * 2, u, none, (const float *)bias, 2 * C, (int)N * 2, 1);
                gemm(u, k[3], y, T, 2 * C, C); run(relu_add, (int)N, x, (const float *)y, (const float *)bias, C, (int)N, 0);
            }
        }
        gemm(x, wf, f, T, C, 64); gemm(x, wt, g, T, C, 64); gemm(x, wv, v, T, C, 8);
        run(fromto, B * 40, (const float *)f, (const float *)g, (const unsigned short *)(di + T), o, 64, B * 40);
        gemm(v, v1, vh, B, 512, 64); run(relu_add, B * 64, vh, none, (const float *)bias, 64, B * 64, 1); gemm(vh, v2, o + B * 40, B, 64, 3);
        CK(cudaMemcpyAsync(ho, o, B * 172, cudaMemcpyDeviceToHost, S));
    }, macs};
}

int main(int c, char **a) {
    double secs = atof(a[1]); std::vector<int> bs;
    for (char *p = strtok(a[2], ","); p; p = strtok(nullptr, ",")) bs.push_back(atoi(p));
    CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin)); CK(cudaStreamCreate(&S)); CK(cublasCreate(&H)); CK(cublasSetStream(H, S));
    puts("| net | M mult-adds/pos | batch | latency us | pos/s, 1 in flight | pos/s, 3 in flight | submit us/batch |\n|---|---|---|---|---|---|---|");
    for (int i = 3; i + 2 < c; i += 3) for (int B : bs) {
        std::string k = a[i]; int p = atoi(a[i + 1]), q = atoi(a[i + 2]);
        Net n = k == "mlp" ? mlp(p, q, B) : deep(k == "conv", p, q, B);
        for (int j = 0; j < 5; j++) n.submit(); CK(cudaStreamSynchronize(S));
        std::vector<double> lat; double t0 = now();
        while (now() - t0 < secs) { double t = now(); n.submit(); CK(cudaStreamSynchronize(S)); lat.push_back(now() - t); }
        double one = lat.size() * B / (now() - t0); std::sort(lat.begin(), lat.end());
        cudaEvent_t ev[3]; for (auto &e : ev) CK(cudaEventCreate(&e));
        long m = 0; double sub = 0, t1 = now();
        while (now() - t1 < secs) { if (m >= 3) CK(cudaEventSynchronize(ev[m % 3])); double t = now(); n.submit(); CK(cudaEventRecord(ev[m % 3], S)); sub += now() - t; m++; }
        CK(cudaStreamSynchronize(S)); double three = m * B / (now() - t1);
        printf("| %s %d/%d | %.2f | %d | %.0f | %.0f | %.0f | %.0f |\n", k.c_str(), p, q, n.macs / 1e6, B, lat[lat.size() / 2] * 1e6, one, three, sub / m * 1e6); fflush(stdout);
        for (auto &e : ev) cudaEventDestroy(e);
        for (auto x : dev_) cudaFree(x); for (auto x : host_) cudaFreeHost(x); dev_.clear(); host_.clear();
    }
}
