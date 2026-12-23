// Random playout positions from a fixed seed, the same in every program.
#pragma once
#include <vector>
static u64 rng_s = 88172645463325252ull;
static u64 rnd() { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17; return rng_s; }

static std::vector<Pos> make_positions(int count, int fixed_plies = 0) {
    std::vector<Pos> v;
    while ((int)v.size() < count) {
        Pos p; pos_from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", p);
        int plies = fixed_plies ? fixed_plies : 6 + rnd() % 70; bool ok = true;
        for (int i = 0; i < plies && ok; i++) {
            u16 mv[256]; int n = gen_moves(p, mv, false); u16 lg[256]; int k = 0; Pos d;
            for (int j = 0; j < n; j++) { make_move(p, mv[j], d); if (legal_after(d, p.stm)) lg[k++] = mv[j]; }
            if (!k) ok = false; else { make_move(p, lg[rnd() % k], d); p = d; }
        }
        if (!ok || p.hm >= 90) continue;
        u16 mv[256]; int n = gen_moves(p, mv, false), k = 0; Pos d;
        for (int j = 0; j < n; j++) { make_move(p, mv[j], d); if (legal_after(d, p.stm)) k++; }
        if (k) v.push_back(p);
    }
    return v;
}
