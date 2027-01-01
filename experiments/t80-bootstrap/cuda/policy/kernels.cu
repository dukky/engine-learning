// Kernels of train_policy.py: the sparse input layer, the policy output over the legal moves, and AdamW.
// Everything else (two dense products, evaluation, export) is PyTorch. C functions take raw device pointers of
// torch tensors and launch on the default stream, which is also PyTorch's.
//
// Input layer: the engine and the trainer's export only ever see one row per (state, piece-square):
//   M[s * 768 + ps] = base[ps] + mid[c(s, kind) * 768 + ps] + thr[s * 768 + ps]      (rows S * 768 + 0..3: castling = base[768 + i])
// So the forward sums rows of M (one read per piece instead of three), and the gradients of base and mid are sums of
// the gradients of the rows of M they belong to. Same net as train2.py, other rounding.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return 1; } } while (0)
#define RX 126  // relations of a record at most
#define MF 36
#define MM 64

typedef unsigned char u8;
typedef uint16_t u16;

__device__ __forceinline__ float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ void add(float4 &a, float4 b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
__device__ __forceinline__ void fma4(float4 &a, float g, float4 b) { a.x += g * b.x; a.y += g * b.y; a.z += g * b.z; a.w += g * b.w; }

// ---- records -> input rows, policy indices, target probabilities; a thread per position
// heads (train3.py): 4 = a head for each class of the number of men (`cls`), 6 = for each kind of the piece that moves
__global__ void decode_k(const u8 *raw, int rec, int B, int S, int heads, const u8 *uplut, u16 *rows, int *nrow, u16 *head, float *tgt, int *nmv, int *cntR, int *cntM, int *cls) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const u8 *r = raw + (size_t)b * rec;
    int n = 0;
    u16 *o = rows + b * MF;
    for (int s = 0; s < 64; s++) {
        int p = r[s >> 1] >> (4 * (s & 1)) & 15;
        if (p && n < 32) {
            int row = (r[320 + s] % S) * 768 + (p - 1) * 64 + s;
            o[n++] = row;
            atomicAdd(cntR + row, 1);
        }
    }
    int men = 0;
    for (int s = 0; s < 32; s++) men += ((r[s] & 15) > 0) + ((r[s] >> 4) > 0);
    int cl = (men > 12) + (men > 18) + (men > 25);
    cls[b] = cl;
    for (int i = 0; i < 4; i++)
        if (r[32] >> i & 1) { o[n++] = S * 768 + i; atomicAdd(cntR + S * 768 + i, 1); }
    nrow[b] = n;
    const u16 *code = (const u16 *)(r + 64), *pr = (const u16 *)(r + 192);
    float sum = 0;
    int m = 0;
    for (int k = 0; k < MM; k++) {  // empty slots (0xFFFF) are always last
        int c = code[k];
        if (c == 0xFFFF) break;
        int fr = c & 63, to = c >> 6 & 63, q = c >> 12 & 3;
        int h = q ? 4096 + uplut[(fr & 7) * 8 + (to & 7)] * 3 + q - 1 : fr * 64 + to;
        if (heads == 4) h += cl * 4162;
        else if (heads == 6) h += ((r[fr >> 1] >> (4 * (fr & 1)) & 15) - 1) % 6 * 4162;
        head[b * MM + k] = h;
        atomicAdd(cntM + h, 1);
        float t = pr[k] / 65535.0f;
        tgt[b * MM + k] = t;
        sum += t;
        m++;
    }
    sum = 1.0f / fmaxf(sum, 1e-9f);
    for (int k = 0; k < m; k++) tgt[b * MM + k] *= sum;
    nmv[b] = m;
}

// ---- relations of a "finerel" or "full" record: 16-bit words from byte 384 on: their number, how many have an attacker of the side to
// move, then the rows, the other side's less 37,520
__global__ void relations_k(const u8 *raw, int rec, int B, int *rel, int *nrel, int *cnt) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const u16 *w = (const u16 *)(raw + (size_t)b * rec + 384);
    int n = min((int)w[0], RX), own = w[1];
    for (int k = 0; k < n; k++) {
        int r = w[2 + k] + (k < own ? 0 : 37520);
        rel[b * RX + k] = r;
        atomicAdd(cnt + r, 1);
    }
    nrel[b] = n;
}
// z += sum of the rows of W; a block per position, a thread per 4 columns
__global__ void add_rows_k(const float *W, const int *rel, const int *n, int H, float *z) {
    int b = blockIdx.x, c = threadIdx.x, H4 = H >> 2;
    float4 s = ((float4 *)z)[(size_t)b * H4 + c];
    for (int i = 0; i < n[b]; i++) add(s, ((const float4 *)W)[(size_t)rel[b * RX + i] * H4 + c]);
    ((float4 *)z)[(size_t)b * H4 + c] = s;
}

// ---- further rows of each move (train3.py, `moves`): `parts` rows a move, those whose bit is set in `mask`, from the facts at byte 640 of a "full" record
__global__ void moves_k(const u8 *raw, int B, int mask, int parts, const int *nmv, u16 *rows, int *cnt) {
    const int first[4] = {0, 2304, 5376, 8064}, states[4] = {6, 8, 7, 8};
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const u8 *r = raw + (size_t)b * 768;
    const u16 *code = (const u16 *)(r + 64), *fact = (const u16 *)(r + 640);
    for (int k = 0; k < nmv[b]; k++) {
        int c = code[k], fr = c & 63, to = c >> 6 & 63, kind = (r[fr >> 1] >> (4 * (fr & 1)) & 15) - 1;
        for (int i = 0, o = 0; i < 4; i++) {
            if (!(mask >> i & 1)) continue;
            int row = first[i] + (kind * states[i] + (fact[k] >> 3 * i & 7)) * 64 + (i == 3 ? fr : to);
            rows[(b * MM + k) * parts + o++] = row;
            atomicAdd(cnt + row, 1);
        }
    }
}
// the gradient of a move's logit, once for each of its further rows; and how many entries of the list a position has
__global__ void spread_k(const float *g, const int *nmv, int B, int parts, float *out) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    for (int k = 0; k < nmv[b]; k++)
        for (int i = 0; i < parts; i++) out[(b * MM + k) * parts + i] = g[b * MM + k];
}

// ---- lists per row: `start` = exclusive prefix sum of the counts; fill places (b * width + slot) in row order.
// The order inside a row depends on the atomics, so sums differ in the last bits between runs (--exact-order: a stable sort instead).
template <class K> __global__ void fill_k(const K *key, const int *n, int width, int B, const int *start, int *pos, int *list) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    for (int k = 0; k < n[b]; k++) {
        int r = key[b * width + k];
        list[start[r] + atomicAdd(pos + r, 1)] = b * width + k;
    }
}

// items of every row: at most L entries each, ri = exclusive prefix sum of ceil(count / L). iend is zeroed before (unused items stay empty)
__global__ void plan_k(const int *cnt, const int *start, const int *ri, int R, int L, int *item, int *iend) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    for (int o = 0, i = ri[r]; o < cnt[r]; o += L, i++) {
        item[i] = start[r] + o;
        iend[i] = start[r] + min(o + L, cnt[r]);
    }
}
__global__ void ceil_k(const int *cnt, int R, int L, int *out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < R) out[r] = (cnt[r] + L - 1) / L;
}

// ---- a = relu(b1 + sum of rows of M): a block per position, a thread per 4 columns
__global__ void forward_k(const float *M, const float *b1, const u16 *rows, const int *nrow, int H, float *a) {
    int b = blockIdx.x, c = threadIdx.x, H4 = H >> 2, n = nrow[b];
    const float4 *m = (const float4 *)M + c;
    const u16 *r = rows + b * MF;
    float4 s = ((const float4 *)b1)[c];
    for (int i = 0; i < n; i++) add(s, m[(size_t)r[i] * H4]);
    ((float4 *)a)[(size_t)b * H4 + c] = make_float4(fmaxf(s.x, 0), fmaxf(s.y, 0), fmaxf(s.z, 0), fmaxf(s.w, 0));
}

// ---- policy: logits of the legal moves, softmax, loss, gradient g per move and dh = d loss / d h; a block per position.
// 8 warps, warp w takes moves w, w + 8, ...; a lane holds 4 Q columns of h (H2 = 128 Q)
__device__ __forceinline__ float wsum(float x) {
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
template <int Q> __global__ void policy_k(const float *z, const float *Wp, const float *bp, const u16 *head, const float *Wm, const u16 *mrow, int parts, int mc4, const float *tgt, const int *nmv, float inv, float *h, float *dz, float *g, float *loss) {
    __shared__ float lg[MM], gs[MM];
    __shared__ float4 part[8][32 * Q];
    int b = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31, n = nmv[b], H4 = 32 * Q;
    const float4 *W = (const float4 *)Wp, *M = (const float4 *)Wm, *zz = (const float4 *)z + (size_t)b * H4;
    float4 x[Q], d[Q];
    for (int q = 0; q < Q; q++) {
        float4 t = zz[l * Q + q];
        x[q] = make_float4(fmaxf(t.x, 0), fmaxf(t.y, 0), fmaxf(t.z, 0), fmaxf(t.w, 0));
        d[q] = make_float4(0, 0, 0, 0);
    }
    for (int k = w; k < n; k += 8) {
        int m = head[b * MM + k];
        float s = 0;
        for (int q = 0; q < Q; q++) {
            float4 v = W[(size_t)m * H4 + l * Q + q];
            if (l * Q + q < mc4) for (int i = 0; i < parts; i++) add(v, M[(size_t)mrow[(b * MM + k) * parts + i] * mc4 + l * Q + q]);
            s += v.x * x[q].x + v.y * x[q].y + v.z * x[q].z + v.w * x[q].w;
        }
        s = wsum(s);
        if (l == 0) lg[k] = s + bp[m];
    }
    __syncthreads();
    if (w == 0) {
        float a0 = l < n ? lg[l] : -INFINITY, a1 = l + 32 < n ? lg[l + 32] : -INFINITY, mx = fmaxf(a0, a1);
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float e0 = expf(a0 - mx), e1 = expf(a1 - mx), sum = wsum(e0 + e1), ls = logf(sum);
        float t0 = l < n ? tgt[b * MM + l] : 0, t1 = l + 32 < n ? tgt[b * MM + l + 32] : 0, ts = wsum(t0 + t1), L = 0;
        if (l < n) { gs[l] = (e0 / sum * ts - t0) * inv; g[b * MM + l] = gs[l]; L -= t0 * (a0 - mx - ls); }
        if (l + 32 < n) { gs[l + 32] = (e1 / sum * ts - t1) * inv; g[b * MM + l + 32] = gs[l + 32]; L -= t1 * (a1 - mx - ls); }
        L = wsum(L);
        if (l == 0) loss[b] = L;
    }
    __syncthreads();
    for (int k = w; k < n; k += 8) {
        int m = head[b * MM + k];
        float gk = gs[k];
        for (int q = 0; q < Q; q++) {
            float4 v = W[(size_t)m * H4 + l * Q + q];
            if (l * Q + q < mc4) for (int i = 0; i < parts; i++) add(v, M[(size_t)mrow[(b * MM + k) * parts + i] * mc4 + l * Q + q]);
            fma4(d[q], gk, v);
        }
    }
    for (int q = 0; q < Q; q++) part[w][l * Q + q] = d[q];
    __syncthreads();
    if (w < Q) {  // 32 Q threads, one float4 each
        int c = threadIdx.x;
        float4 s = part[0][c], t = zz[c];
        for (int i = 1; i < 8; i++) add(s, part[i][c]);
        ((float4 *)h)[(size_t)b * H4 + c] = make_float4(fmaxf(t.x, 0), fmaxf(t.y, 0), fmaxf(t.z, 0), fmaxf(t.w, 0));
        ((float4 *)dz)[(size_t)b * H4 + c] = make_float4(t.x > 0 ? s.x : 0, t.y > 0 ? s.y : 0, t.z > 0 ? s.z : 0, t.w > 0 ? s.w : 0);
    }
}

// ---- gradient rows: an item is up to L entries of one row's list; partial sums per item, a block per item.
// item[i] = first entry, iend[i] = end. `wt` null: sum of x[b]; otherwise sum of wt[entry] * x[b]
__global__ void rows_k(const float *x, const float *wt, const int *list, const int *item, const int *iend, int width, int H, int Hx, float *P, float *Pb) {  // Hx: length of a row of x, of which the first H count
    int it = blockIdx.x, c = threadIdx.x, H4 = H >> 2;
    float4 s = make_float4(0, 0, 0, 0);
    float sb = 0;
    if (iend[it] == 0) return;
    const float4 *X = (const float4 *)x + c;
    for (int i = item[it], e = iend[it]; i < e; i++) {
        int k = list[i];
        float4 v = X[(size_t)(k / width) * (Hx >> 2)];
        if (wt) { float g = wt[k]; fma4(s, g, v); if (c == 0) sb += g; }
        else add(s, v);
    }
    ((float4 *)P)[(size_t)it * H4 + c] = s;
    if (wt && c == 0) Pb[it] = sb;
}

// ---- da *= (a > 0) in place, and d loss / d b1 = its column sums; a block per 32 columns, warp q sums positions q, q + 8, ...
__global__ void bias_k(float *x, const float *mask, int B, int H, float *g) {
    __shared__ float part[8][32];
    int w = blockIdx.x, c0 = w * 32, l = threadIdx.x & 31, q = threadIdx.x >> 5;
    float s = 0;
    for (int b = q; b < B; b += 8) { size_t o = (size_t)b * H + c0 + l; float v = mask[o] > 0 ? x[o] : 0; x[o] = v; s += v; }
    part[q][l] = s;
    __syncthreads();
    if (q == 0) { for (int i = 1; i < 8; i++) s += part[i][l]; g[c0 + l] = s; }
}

// ---- AdamW as torch.optim.AdamW: decay = 1 - lr wd, step = lr / (1 - b1^t), r2 = 1 / sqrt(1 - b2^t)
struct Adam { float decay, step, r2, c1, b2, c2, eps; };  // c = 1 - b, from double precision as in torch
__device__ __forceinline__ float upd(const Adam &a, float &m, float &v, float w, float g) {
    m += (g - m) * a.c1;
    v = v * a.b2 + a.c2 * g * g;
    return w * a.decay - a.step * m / (sqrtf(v) * a.r2 + a.eps);
}
__device__ __forceinline__ float4 step4(const Adam &a, float4 *w, float4 *m, float4 *v, size_t i, float4 g) {
    float4 W = w[i], M = m[i], V = v[i];
    W.x = upd(a, M.x, V.x, W.x, g.x); W.y = upd(a, M.y, V.y, W.y, g.y); W.z = upd(a, M.z, V.z, W.z, g.z); W.w = upd(a, M.w, V.w, W.w, g.w);
    w[i] = W; m[i] = M; v[i] = V;
    return W;
}
__device__ __forceinline__ float4 gsum(const float4 *P, int a, int e, int H4, int c) {
    float4 s = make_float4(0, 0, 0, 0);
    for (; a < e; a++) add(s, P[(size_t)a * H4 + c]);
    return s;
}

__global__ void adam_flat_k(float *w, float *m, float *v, const float *g, int n, Adam a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float M = m[i], V = v[i];
    w[i] = upd(a, M, V, w[i], g[i]);
    m[i] = M; v[i] = V;
}

// rows whose gradient is their items' sum (policy rows; castling rows, which also go to M)
__global__ void adam_rows_k(float *w, float *m, float *v, const float *P, const int *ri, int H, Adam a, float *out) {
    int r = blockIdx.x, c = threadIdx.x, H4 = H >> 2;
    size_t i = (size_t)r * H4 + c;
    float4 W = step4(a, (float4 *)w, (float4 *)m, (float4 *)v, i, gsum((const float4 *)P, ri[r], ri[r + 1], H4, c));
    if (out) ((float4 *)out)[i] = W;
}
__global__ void adam_bias_k(float *w, float *m, float *v, const float *Pb, const int *ri, int n, Adam a) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    float g = 0, M = m[r], V = v[r];
    for (int i = ri[r]; i < ri[r + 1]; i++) g += Pb[i];
    w[r] = upd(a, M, V, w[r], g);
    m[r] = M; v[r] = V;
}

// base, mid, thr and M of one piece-square: a block per piece-square, a thread per 4 columns. t = parameters followed by
// both moments, each as in the tensor. Pass 1 sums the gradients of base and mid, pass 2 steps thr and writes M.
struct Tab { float *w, *m, *v; };
__global__ void adam_ft_k(Tab base, Tab mid, Tab thr, const float *P, const int *ri, const int *midof, int S, int H, Adam a, float *Mr) {
    int ps = blockIdx.x, c = threadIdx.x, H4 = H >> 2;
    const float4 *p = (const float4 *)P, zero = make_float4(0, 0, 0, 0);
    float4 gb = zero, g0 = zero, g1 = zero, g2 = zero, g3 = zero, g4 = zero, g5 = zero;
#define PICK(k, E) switch (k) { case 0: E(g0); break; case 1: E(g1); break; case 2: E(g2); break; case 3: E(g3); break; case 4: E(g4); break; default: E(g5); }
    for (int s = 0; s < S; s++) {
        int r = s * 768 + ps, i = ri[r], e = ri[r + 1];
        if (i == e) continue;
        float4 g = gsum(p, i, e, H4, c);
        add(gb, g);
#define E1(x) add(x, g)
        if (S > 6) PICK(midof[r] / 768, E1)
    }
    gb = step4(a, (float4 *)base.w, (float4 *)base.m, (float4 *)base.v, (size_t)ps * H4 + c, gb);
    if (S > 6) {
#define E2(k, x) x = gb + step4(a, (float4 *)mid.w, (float4 *)mid.m, (float4 *)mid.v, (size_t)(k * 768 + ps) * H4 + c, x)
        E2(0, g0); E2(1, g1); E2(2, g2); E2(3, g3); E2(4, g4); E2(5, g5);
    }
    for (int s = 0; s < S; s++) {
        int r = s * 768 + ps;
        size_t o = (size_t)r * H4 + c;
        float4 t = step4(a, (float4 *)thr.w, (float4 *)thr.m, (float4 *)thr.v, o, gsum(p, ri[r], ri[r + 1], H4, c));
#define E3(x) add(t, x)
        if (S > 6) PICK(midof[r] / 768, E3) else add(t, gb);
        ((float4 *)Mr)[o] = t;
    }
}

extern "C" {
int k_decode(const u8 *raw, int rec, int B, int S, int heads, const u8 *uplut, u16 *rows, int *nrow, u16 *head, float *tgt, int *nmv, int *cntR, int *cntM, int *cls) {
    decode_k<<<(B + 127) / 128, 128>>>(raw, rec, B, S, heads, uplut, rows, nrow, head, tgt, nmv, cntR, cntM, cls);
    CK(cudaGetLastError()); return 0;
}
int k_fill(const u16 *key, const int *n, int width, int B, const int *start, int *pos, int *list) {
    fill_k<<<(B + 127) / 128, 128>>>(key, n, width, B, start, pos, list);
    CK(cudaGetLastError()); return 0;
}
int k_fill_int(const int *key, const int *n, int width, int B, const int *start, int *pos, int *list) {
    fill_k<<<(B + 127) / 128, 128>>>(key, n, width, B, start, pos, list);
    CK(cudaGetLastError()); return 0;
}
int k_relations(const u8 *raw, int rec, int B, int *rel, int *nrel, int *cnt) {
    relations_k<<<(B + 127) / 128, 128>>>(raw, rec, B, rel, nrel, cnt);
    CK(cudaGetLastError()); return 0;
}
int k_moves(const u8 *raw, int B, int mask, int parts, const int *nmv, u16 *rows, int *cnt) {
    moves_k<<<(B + 127) / 128, 128>>>(raw, B, mask, parts, nmv, rows, cnt);
    CK(cudaGetLastError()); return 0;
}
int k_spread(const float *g, const int *nmv, int B, int parts, float *out) {
    spread_k<<<(B + 127) / 128, 128>>>(g, nmv, B, parts, out);
    CK(cudaGetLastError()); return 0;
}
int k_add_rows(const float *W, const int *rel, const int *n, int H, int B, float *z) {
    add_rows_k<<<B, H / 4>>>(W, rel, n, H, z);
    CK(cudaGetLastError()); return 0;
}
int k_ceil(const int *cnt, int R, int L, int *out) {
    ceil_k<<<(R + 255) / 256, 256>>>(cnt, R, L, out);
    CK(cudaGetLastError()); return 0;
}
int k_plan(const int *cnt, const int *start, const int *ri, int R, int L, int *item, int *iend) {
    plan_k<<<(R + 255) / 256, 256>>>(cnt, start, ri, R, L, item, iend);
    CK(cudaGetLastError()); return 0;
}
int k_forward(const float *M, const float *b1, const u16 *rows, const int *nrow, int H, int B, float *a) {
    forward_k<<<B, H / 4>>>(M, b1, rows, nrow, H, a);
    CK(cudaGetLastError()); return 0;
}
int k_policy(const float *z, const float *Wp, const float *bp, const u16 *head, const float *Wm, const u16 *mrow, int parts, int mcols, const float *tgt, const int *nmv, int H2, int B, float *h, float *dz, float *g, float *loss) {
    float inv = 1.0f / B;
    if (H2 == 128) policy_k<1><<<B, 256>>>(z, Wp, bp, head, Wm, mrow, parts, mcols / 4, tgt, nmv, inv, h, dz, g, loss);
    else if (H2 == 256) policy_k<2><<<B, 256>>>(z, Wp, bp, head, Wm, mrow, parts, mcols / 4, tgt, nmv, inv, h, dz, g, loss);
    else if (H2 == 512) policy_k<4><<<B, 256>>>(z, Wp, bp, head, Wm, mrow, parts, mcols / 4, tgt, nmv, inv, h, dz, g, loss);
    else return 1;
    CK(cudaGetLastError()); return 0;
}
int k_rows(const float *x, const float *wt, const int *list, const int *item, const int *iend, int items, int width, int H, int Hx, float *P, float *Pb) {
    if (items) rows_k<<<items, H / 4>>>(x, wt, list, item, iend, width, H, Hx, P, Pb);
    CK(cudaGetLastError()); return 0;
}
int k_bias(float *x, const float *mask, int B, int H, float *g) {
    bias_k<<<H / 32, 256>>>(x, mask, B, H, g);
    CK(cudaGetLastError()); return 0;
}
int k_adam_flat(float *w, float *m, float *v, const float *g, int n, const Adam *a) {
    adam_flat_k<<<(n + 255) / 256, 256>>>(w, m, v, g, n, *a);
    CK(cudaGetLastError()); return 0;
}
int k_adam_rows(float *w, float *m, float *v, const float *P, const int *ri, int R, int H, const Adam *a, float *out) {
    adam_rows_k<<<R, H / 4>>>(w, m, v, P, ri, H, *a, out);
    CK(cudaGetLastError()); return 0;
}
int k_adam_bias(float *w, float *m, float *v, const float *Pb, const int *ri, int n, const Adam *a) {
    adam_bias_k<<<(n + 255) / 256, 256>>>(w, m, v, Pb, ri, n, *a);
    CK(cudaGetLastError()); return 0;
}
int k_adam_ft(float *const *t, const float *P, const int *ri, const int *midof, int S, int H, const Adam *a, float *M) {
    adam_ft_k<<<768, H / 4>>>(Tab{t[0], t[1], t[2]}, Tab{t[3], t[4], t[5]}, Tab{t[6], t[7], t[8]}, P, ri, midof, S, H, *a, M);
    CK(cudaGetLastError()); return 0;
}
}
