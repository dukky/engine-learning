// Shared by the tools for the net's last layer: games of a dump, the layer's inputs at a position, main axes of a matrix.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
namespace ll {
struct DumpGame { Pos start; u32 head[4]; int values[2][TUNED]; std::vector<SearchResult> trace; };
struct Dump {
    FILE* f;
    explicit Dump(const char* path) : f(fopen(path, "rb")) { if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(1); } }
    ~Dump() { fclose(f); }
    bool next(DumpGame& g) {
        if (fread(&g.start, sizeof(Pos), 1, f) != 1 || fread(g.head, sizeof g.head, 1, f) != 1 || fread(g.values, sizeof g.values, 1, f) != 1) return false;
        g.trace.resize(g.head[2]);
        return fread(g.trace.data(), sizeof(SearchResult), g.trace.size(), f) == g.trace.size();
    }
};
inline int bucket_of(const Pos& p) { const int n = POPC(p.col[0] | p.col[1]); return std::min(n < 2 ? 0 : (n - 2) * rn::OUT / 32, rn::OUT - 1); }
// x: the 32 inputs of the last layer and 1 for its bias; straight: what goes past it; eval as the engine's. Returns the output bucket.
inline int inputs(const ng::HostNet& net, const Pos& p, float* x, float& straight, int& eval, float* z_out = nullptr, float* z2_out = nullptr) {
    const u64 occ = p.col[0] | p.col[1];
    const int count = POPC(occ), b = bucket_of(p);
    static thread_local std::vector<int32_t> z1(32);
    std::fill(z1.begin(), z1.end(), 0);
    for (int q = 0; q < 2; q++) {  // q: whose accumulator
        const u64 opp = p.col[q ^ 1];
        const int faced = 3 * POPC((p.bb[KNIGHT] | p.bb[BISHOP]) & opp) + 5 * POPC(p.bb[ROOK] & opp) + 9 * POPC(p.bb[QUEEN] & opp);
        const int king = CTZ(p.bb[KING] & p.col[q]) ^ (q ? 56 : 0), queen = (p.bb[QUEEN] & opp) != 0;
        const int block = net.lay.block[net.lay.side[queen][std::min(faced, 103)] + net.lay.count[count]][king], flip = (q ? 56 : 0) ^ ((king & 7) >= 4 ? 7 : 0);
        int16_t a[rn::H];
        std::copy(net.ft_b.begin(), net.ft_b.end(), a);
        for (u64 o = occ; o; o &= o - 1) {
            const int s = CTZ(o), kind = piece_at(p, s);
            const int8_t* r = &net.rows8[((size_t)block * 768 + ((p.col[q] >> s & 1) ? 0 : 384) + kind * 64 + (s ^ flip)) * rn::H];
            for (int i = 0; i < rn::H; i++) a[i] = (int16_t)(a[i] + (r[i] << net.shift));
        }
        const int at = (q ^ p.stm) * rn::HALF;
        for (int i = 0; i < rn::HALF; i++) {
            const int l = std::min(std::max((int)a[i], 0), 255), m = std::min(std::max((int)a[i + rn::HALF], 0), 255), v = (l * m + 256) >> 9;
            if (v) for (int k = 0; k < rn::H1; k++) z1[k] += v * net.w1[(size_t)(b * rn::H1 + k) * rn::H + at + i];
        }
    }
    const float *t = &net.tail[(size_t)b * rn::TAIL], *w2 = t + rn::H1, *b2 = w2 + rn::H1 * rn::H2, *w3 = b2 + rn::H2;
    const float inv = 1.0f / (float)(65025.0f / 512.0f * 64.0f);
    float z2[rn::H2];
    for (int m = 0; m < rn::H2; m++) z2[m] = b2[m];
    straight = 0;
    for (int k = 0; k < rn::H1; k++) {
        const float z = (float)z1[k] * inv + t[k];
        if (z_out) z_out[k] = z;
        const float c = std::min(std::max(z, 0.0f), 1.0f), u = c * c;
        if (k == net.skip_from) { straight = z; continue; }
        for (int m = 0; m < rn::H2; m++) z2[m] += w2[k * rn::H2 + m] * u;
    }
    if (z2_out) std::copy(z2, z2 + rn::H2, z2_out);
    double sum = (double)net.out_b[b] / (255 * 64) + straight + w3[32];
    for (int m = 0; m < rn::H2; m++) { const float c = std::min(std::max(z2[m], 0.0f), 1.0f); x[m] = c * c; sum += w3[m] * x[m]; }
    x[32] = 1;
    eval = (int)std::lround(std::min(std::max(sum * 400, -20000.0), 20000.0)) / 2;
    return b;
}
// Eigenvalues (left on the diagonal of m) and vectors (columns of v) of a symmetric matrix; the order, largest first.
template <int N>
std::vector<int> jacobi(double (&m)[N][N], double (&v)[N][N], int n) {
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) v[i][j] = i == j;
    for (int round = 0; round < 60; round++)
        for (int p = 0; p < n; p++) for (int q = p + 1; q < n; q++) {
            if (std::abs(m[p][q]) < 1e-18) continue;
            const double th = (m[q][q] - m[p][p]) / (2 * m[p][q]), t = (th >= 0 ? 1 : -1) / (std::abs(th) + std::sqrt(th * th + 1)), c = 1 / std::sqrt(t * t + 1), s = t * c;
            for (int k = 0; k < n; k++) { const double a = m[k][p], b = m[k][q]; m[k][p] = c * a - s * b; m[k][q] = s * a + c * b; }
            for (int k = 0; k < n; k++) { const double a = m[p][k], b = m[q][k]; m[p][k] = c * a - s * b; m[q][k] = s * a + c * b; }
            for (int k = 0; k < n; k++) { const double a = v[k][p], b = v[k][q]; v[k][p] = c * a - s * b; v[k][q] = s * a + c * b; }
        }
    std::vector<int> order(n);
    for (int i = 0; i < n; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return m[a][a] > m[b][b]; });
    return order;
}
}  // namespace ll
