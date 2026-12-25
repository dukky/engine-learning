// The pairs of neurons (one and its partner 768 further) in an order in which the 256 with the smallest sums of rows come last, where a kernel
// has 10 bits for a sum and not 11. Sums are taken over 400 random positions; what does not fit in a game is only not kept.
// Needs ../chess.h and ../cuda/netgen.h before it.
#pragma once
#include <algorithm>
#include <vector>
#include "../positions.h"
static std::vector<int> pairs_by_size(const ng::HostNet& s) {
    std::vector<int> most(rn::HALF, 0), sum(rn::H), order;
    const u64 state = rng_s;
    for (const Pos& p : make_positions(400))
        for (int q = 0; q < 2; q++) {
            const u64 opp = p.col[q ^ 1];
            const int faced = 3 * POPC((p.bb[1] | p.bb[2]) & opp) + 5 * POPC(p.bb[3] & opp) + 9 * POPC(p.bb[4] & opp), k = CTZ(p.bb[5] & p.col[q]) ^ (q ? 56 : 0);
            const int block = s.lay.block[s.lay.side[(p.bb[4] & opp) ? 1 : 0][std::min(faced, 103)] + s.lay.count[POPC(p.col[0] | p.col[1])]][k];
            std::fill(sum.begin(), sum.end(), 0);
            for (int kind = 0; kind < 6; kind++) for (int c = 0; c < 2; c++) for (u64 b = p.bb[kind] & p.col[c]; b; b &= b - 1) {
                const int8_t* row = &s.rows8[((size_t)block * 768 + (c == q ? 0 : 384) + kind * 64 + (CTZ(b) ^ (q ? 56 : 0) ^ ((k & 7) >= 4 ? 7 : 0))) * rn::H];
                for (int j = 0; j < rn::H; j++) sum[j] += row[j];
            }
            for (int j = 0; j < rn::H; j++) most[j % rn::HALF] = std::max(most[j % rn::HALF], std::abs(sum[j]));
        }
    rng_s = state;
    for (int j = 0; j < rn::HALF; j++) order.push_back(j);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return most[a] > most[b]; });
    std::sort(order.begin(), order.begin() + rn::HALF / 3 * 2);
    std::sort(order.begin() + rn::HALF / 3 * 2, order.end());
    return order;
}
