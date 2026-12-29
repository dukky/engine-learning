// Rustduck's shipped net (engine e9f66702: 64 input blocks by king square and faced material, 1536 wide,
// 8-bit rows, SCReLU linear output plus a pairwise 32-32-1 head), written in pieces of a warp's size so
// that the same functions serve the CUDA kernel (lane = thread in warp) and the CPU (lanes in a loop).
// Feature weights keep the file's order: Rustduck's neuron reordering leaves every value unchanged.
// Build the float tail without fused multiply-add (nvcc --fmad=false, clang -ffp-contract=off).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifndef INL
#define INL static inline
#endif

#ifdef NW_GEN
#include "net_shape.h"  // written by cuda/netcard.py
#endif
#ifndef RN_H
#define RN_H 1536  // neurons a side
#endif
#ifndef RN_OUT
#define RN_OUT 8   // sets of small layers, by the number of pieces
#endif
namespace rn {
constexpr int H = RN_H, HALF = H / 2, BLOCKS = 64, OUT = RN_OUT, H1 = 32, H2 = 32;
constexpr int ACC_CHUNKS = H / 16;    // accumulator work: 16 values a chunk, 3 a lane
constexpr int EVAL_CHUNKS = H / 8;    // output work: 8 pairs a chunk, per perspective 96
struct alignas(16) i8x16 { int32_t v[4]; };  // one 16-byte load on a card
struct alignas(16) i16x8 { int32_t v[4]; };
struct alignas(8) i8x8 { int32_t lo, hi; };

struct Net {
    const int8_t* ft;       // [BLOCKS * 768][H]
    const int16_t* ft_b;    // [H]
    const int16_t* out_w;   // [OUT][2][H]
    const int8_t* w1;       // [OUT][H1][H]
    const float* tail;      // per output bucket: b1[32], w2[32][32], b2[32], w3[32], b3
    int shift;
    int16_t out_b[OUT];
    double out_scale[OUT];
};
constexpr int TAIL = H1 + H1 * H2 + H2 + H2 + 1;

// What a perspective's accumulator was built for: input block and file mirroring.
INL uint32_t side_band(uint32_t npm) { return (npm >= 7) + (npm >= 16) + (npm >= 28); }
INL uint32_t king_bucket(int s) {  // s: king square from its side's view
    static const uint8_t half[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11,
                                     12, 12, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15};
    int r = s >> 3, f = s & 7;
    return half[r * 4 + (f < 4 ? f : 7 - f)];
}
// block | mirrored << 8. faced: the opponent's N = B = 3, R = 5, Q = 9.
INL uint32_t context(int persp, int king_sq, uint32_t faced) {
    int s = persp ? king_sq ^ 56 : king_sq;
    uint32_t block = king_bucket(s) + 16 * side_band(faced);
    return block | ((s & 7) >= 4 ? 256u : 0u);
}
INL uint32_t feature(uint32_t ctx, int persp, int colour, int kind, int sq) {
    int s = persp ? sq ^ 56 : sq;
    if (ctx & 256) s ^= 7;
    return (ctx & 255) * 768 + (colour == persp ? 0 : 384) + kind * 64 + s;
}

// Chunk c of an accumulator: dst = src + rows added - rows removed (src = ft_b for a rebuild).
INL void acc_chunk(const Net& net, int16_t* dst, const int16_t* src, const uint32_t* add, int na,
                   const uint32_t* sub, int ns, int c) {
    int h = c * 16;
    i16x8 lo = *(const i16x8*)(src + h), hi = *(const i16x8*)(src + h + 8);
    int16_t v[16];
    for (int j = 0; j < 4; j++) {
        v[2 * j] = (int16_t)lo.v[j]; v[2 * j + 1] = (int16_t)(lo.v[j] >> 16);
        v[8 + 2 * j] = (int16_t)hi.v[j]; v[9 + 2 * j] = (int16_t)(hi.v[j] >> 16);
    }
    for (int i = 0; i < na + ns; i++) {
        uint32_t f = i < na ? add[i] : sub[i - na];
        i8x16 r = *(const i8x16*)(net.ft + (size_t)f * H + h);
        int sign = i < na ? 1 : -1;
        for (int j = 0; j < 4; j++)
            for (int b = 0; b < 4; b++)
                v[4 * j + b] = (int16_t)(v[4 * j + b] + sign * ((int)(int8_t)(r.v[j] >> (8 * b)) << net.shift));
    }
    for (int j = 0; j < 4; j++) {
        lo.v[j] = (int32_t)((uint16_t)v[2 * j] | ((uint32_t)(uint16_t)v[2 * j + 1] << 16));
        hi.v[j] = (int32_t)((uint16_t)v[8 + 2 * j] | ((uint32_t)(uint16_t)v[9 + 2 * j] << 16));
    }
    *(i16x8*)(dst + h) = lo;
    *(i16x8*)(dst + h + 8) = hi;
}

// Output work: chunk c < 192 is perspective p = c / 96 (0 = side to move), pairs j*8 .. j*8+7 with their
// partners 768 further. Adds the linear terms into *lin and the first head layer's products into z1.
INL void eval_chunk(const Net& net, const int16_t* acc, int bucket, int p, int j, int64_t* lin, int32_t* z1) {
    int x[8];
    for (int half = 0; half < 2; half++) {
        int h = half * HALF + j * 8;
        i16x8 a = *(const i16x8*)(acc + h), w = *(const i16x8*)(net.out_w + bucket * 2 * H + p * H + h);
        for (int t = 0; t < 8; t++) {
            int v = (int16_t)(a.v[t / 2] >> (16 * (t & 1)));
            v = v < 0 ? 0 : v > 255 ? 255 : v;
            *lin += (int64_t)(v * (int16_t)(w.v[t / 2] >> (16 * (t & 1)))) * v;
            x[t] = half ? (x[t] * v + 256) >> 9 : v;
        }
    }
    int at = p * HALF + j * 8;
    for (int k = 0; k < H1; k++) {
        i8x8 w = *(const i8x8*)(net.w1 + ((size_t)(bucket * H1 + k)) * H + at);
        int32_t lo = w.lo, hi = w.hi, sum = 0;
        for (int t = 0; t < 4; t++) sum += (int8_t)(lo >> (8 * t)) * x[t] + (int8_t)(hi >> (8 * t)) * x[4 + t];
        z1[k] += sum;
    }
}

// The float tail and the final rounding, from the sums over all chunks. Returns the engine's static eval
// (the net's centipawns, halved as Rustduck does).
INL int finish(const Net& net, int bucket, int64_t lin, const int32_t* z1) {
    const float* t = net.tail + bucket * TAIL;
    const float *b1 = t, *w2 = t + H1, *b2 = w2 + H1 * H2, *w3 = b2 + H2, *b3 = w3 + H2;
    float z[H1], z2[H2], u3[H2];
    const float inv = 1.0f / (float)(65025.0f / 512.0f * 64.0f);
    for (int k = 0; k < H1; k++) z[k] = (float)z1[k] * inv + b1[k];
    for (int m = 0; m < H2; m++) z2[m] = b2[m];
    for (int k = 0; k < H1; k++) {
        float c = z[k] < 0.0f ? 0.0f : z[k] > 1.0f ? 1.0f : z[k];
        float u = c * c;
        for (int m = 0; m < H2; m++) z2[m] += w2[k * H2 + m] * u;
    }
    for (int m = 0; m < H2; m++) {
        float c = z2[m] < 0.0f ? 0.0f : z2[m] > 1.0f ? 1.0f : z2[m];
        u3[m] = w3[m] * (c * c);
    }
    for (int w = H2 / 2; w > 0; w /= 2)
        for (int m = 0; m < w; m++) u3[m] += u3[m + w];
    float head = *b3 + u3[0];
    double l = ((double)(lin / 255) * net.out_scale[bucket] + (double)net.out_b[bucket]) / (double)(255 * 64);
    double y = (l + (double)head) * 400.0;
    double r = y < 0 ? -floor(-y + 0.5) : floor(y + 0.5);  // half away from zero
    if (r > 20000) r = 20000;
    if (r < -20000) r = -20000;
    return (int)r / 2;
}

#ifndef __METAL_VERSION__
// The net file as host arrays (host functions only).
struct HostNet {
    std::vector<uint8_t> file;
    std::vector<int16_t> ft_b, out_w;
    std::vector<int8_t> w1;
    std::vector<float> tail;
    Net net;
    explicit HostNet(const char* path) {
        FILE* f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
        uint8_t buf[1 << 16];
        for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) file.insert(file.end(), buf, buf + n);
        fclose(f);
        const size_t rows = (size_t)BLOCKS * 768 * H;
        const size_t head_words = (size_t)(H1 * H + H1 + H2 * H1 + H2 + H2 + 1) * OUT;
        const size_t want = 8 + rows + 2 * ((size_t)H + OUT * 2 * H + OUT + head_words);
        if (file.size() != want || file[4] > 7) { fprintf(stderr, "not the expected net (%zu of %zu bytes)\n", file.size(), want); exit(1); }
        net.shift = file[4];
        uint32_t bits = file[5] | (file[6] << 8);
        for (int b = 0; b < OUT; b++) net.out_scale[b] = 1.0 / (1u << ((bits >> (2 * b)) & 3));
        const uint8_t* p = file.data() + 8 + rows;
        auto word = [&] { int16_t v = (int16_t)(p[0] | (p[1] << 8)); p += 2; return v; };
        ft_b.resize(H); for (auto& v : ft_b) v = word();
        out_w.resize((size_t)OUT * 2 * H); for (auto& v : out_w) v = word();
        for (int b = 0; b < OUT; b++) net.out_b[b] = word();
        w1.resize((size_t)OUT * H1 * H);
        tail.resize((size_t)OUT * TAIL);
        for (int b = 0; b < OUT; b++) {
            for (size_t i = 0; i < (size_t)H1 * H; i++) {
                int v = word(), w = (v + (v >= 0 ? 64 : -64)) / 128;
                w1[(size_t)b * H1 * H + i] = (int8_t)(w < -127 ? -127 : w > 127 ? 127 : w);
            }
            float* t = &tail[(size_t)b * TAIL];
            for (int k = 0; k < H1; k++) *t++ = (float)word() / 8192.0f;
            // the file holds W2 by output neuron, then input
            std::vector<float> w2((size_t)H1 * H2);
            for (int m = 0; m < H2; m++)
                for (int k = 0; k < H1; k++) w2[k * H2 + m] = (float)word() / 8192.0f;
            for (float v : w2) *t++ = v;
            for (int i = 0; i < H2 + H2 + 1; i++) *t++ = (float)word() / 8192.0f;
        }
        net.ft = (const int8_t*)file.data() + 8;
        net.ft_b = ft_b.data();
        net.out_w = out_w.data();
        net.w1 = w1.data();
        net.tail = tail.data();
    }
};

// A position's evaluation from nothing, chunk by chunk as a warp would do it.
static inline int evaluate(const Net& net, const uint64_t pieces[2][6], int stm) {
    alignas(16) int16_t acc[2][H];
    uint32_t count = 0;
    for (int persp = 0; persp < 2; persp++) {
        uint32_t faced = 0;
        const uint64_t* o = pieces[persp ^ 1];
        faced = 3 * __builtin_popcountll(o[1] | o[2]) + 5 * __builtin_popcountll(o[3]) + 9 * __builtin_popcountll(o[4]);
        uint32_t ctx = context(persp, __builtin_ctzll(pieces[persp][5]), faced);
        std::vector<uint32_t> rows;
        for (int c = 0; c < 2; c++)
            for (int k = 0; k < 6; k++)
                for (uint64_t b = pieces[c][k]; b; b &= b - 1) rows.push_back(feature(ctx, persp, c, k, __builtin_ctzll(b)));
        for (int c = 0; c < ACC_CHUNKS; c++) acc_chunk(net, acc[persp], net.ft_b, rows.data(), (int)rows.size(), nullptr, 0, c);
    }
    for (int c = 0; c < 2; c++)
        for (int k = 0; k < 6; k++) count += __builtin_popcountll(pieces[c][k]);
    int bucket = count < 2 ? 0 : (int)((count - 2) * OUT / 32);
    if (bucket > OUT - 1) bucket = OUT - 1;
    int64_t lin = 0;
    int32_t z1[H1] = {0};
    for (int p = 0; p < 2; p++)
        for (int j = 0; j < H / 16; j++) eval_chunk(net, acc[stm ^ p], bucket, p, j, &lin, z1);
    return finish(net, bucket, lin, z1);
}
#endif
}  // namespace rn
