// A net of the present shape (../gpu-search/cuda/netgen.h, 8-bit rows, layout "a+skip") evaluated from nothing on a CPU: slow and simple, for checks.
// From ../gpu-search/port/netwarp.cpp.
#pragma once
#include "../gpu-search/cuda/netgen.h"
static int plain_net(const ng::HostNet& n, const rg::BPos& p) {
    const u64 occ = p.q0 | p.q1 | p.q2;
    const int bucket = std::max(0, std::min(rn::OUT - 1, (POPC(occ) - 2) * rn::OUT / 32));
    static thread_local int acc[2][rn::H];
    for (int q = 0; q < 2; q++) {
        const u64 mine = q ? p.blk : occ & ~p.blk, opp = occ & ~mine;
        const int faced = 3 * POPC(p.q1 & ~p.q2 & opp) + 5 * POPC(p.q2 & ~(p.q0 | p.q1) & opp) + 9 * POPC(p.q0 & p.q2 & opp), k = CTZ(p.q1 & p.q2 & mine) ^ (q ? 56 : 0);
        const int block = n.lay.block[n.lay.side[(p.q0 & p.q2 & opp) ? 1 : 0][std::min(faced, 103)] + n.lay.count[POPC(occ)]][k];
        for (int j = 0; j < rn::H; j++) acc[q][j] = n.ft_b[j];
        for (u64 b = occ; b; b &= b - 1) {
            const int s = CTZ(b), kind = (int)(p.q0 >> s & 1) + 2 * (int)(p.q1 >> s & 1) + 4 * (int)(p.q2 >> s & 1) - 1;
            const int8_t* row = &n.rows8[((size_t)block * 768 + ((int)(p.blk >> s & 1) == q ? 0 : 384) + kind * 64 + (s ^ (q ? 56 : 0) ^ ((k & 7) >= 4 ? 7 : 0))) * rn::H];
            for (int j = 0; j < rn::H; j++) acc[q][j] += row[j] * (1 << n.shift);
        }
    }
    int z1[rn::H1] = {0};
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < rn::HALF; j++) {
            const int* a = acc[p.stm ^ i];
            const int x = (std::max(0, std::min(255, a[j])) * std::max(0, std::min(255, a[j + rn::HALF])) + 256) >> 9;
            if (x) for (int k = 0; k < rn::H1; k++) z1[k] += x * n.w1[(size_t)(bucket * rn::H1 + k) * rn::H + i * rn::HALF + j];
        }
    const float *t = &n.tail[(size_t)bucket * rn::TAIL], *w2 = t + rn::H1, *b2 = w2 + rn::H1 * rn::H2, *w3 = b2 + rn::H2, inv = 1.0f / (float)(65025.0f / 512.0f * 64.0f);
    float z2[rn::H2], u3[rn::H2], straight = 0;
    for (int m = 0; m < rn::H2; m++) z2[m] = b2[m];
    for (int k = 0; k < rn::H1; k++) {
        const float v = (float)z1[k] * inv + t[k], c = v < 0 ? 0 : v > 1 ? 1 : v, u = c * c;
        if (k == n.skip_from) straight = v;
        for (int m = 0; m < rn::H2; m++) z2[m] += w2[k * rn::H2 + m] * u;
    }
    for (int m = 0; m < rn::H2; m++) { const float c = z2[m] < 0 ? 0 : z2[m] > 1 ? 1 : z2[m]; u3[m] = w3[m] * (c * c); }
    for (int w = rn::H2 / 2; w; w /= 2) for (int m = 0; m < w; m++) u3[m] += u3[m + w];
    const float top = w3[rn::H2] + u3[0] + straight;
    const double y = (((double)n.out_b[bucket]) / (double)(255 * 64) + (double)top) * 400.0;
    double r = y < 0 ? -std::floor(-y + 0.5) : std::floor(y + 0.5);
    return (int)std::max(-20000.0, std::min(20000.0, r)) / 2;
}
