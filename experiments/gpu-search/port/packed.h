// What the host prepares for the card's search: constants with their table of reductions, positions, moves.
// Needs ../chess.h, rd_board.h and rd_lane.h before it.
#pragma once
#include <cmath>
#include <vector>

// Rustduck's reduction table: its own logarithm, in double precision.
static double series_ln(int n) {
    double x = n, result = 0.0;
    while (x >= 2.0) { x /= 2.0; result += 0.6931471805599453; }
    double y = x - 1.0, term = y;
    for (int k = 1; k < 20; ++k) {
        if (k % 2 == 1) result += term / k;
        else result -= term / k;
        term *= y;
    }
    return result;
}
// The late move reductions of a set of constants, in 1/1024 ply, as the engine rounds them.
static void set_params(rg::Params& p, const int* v) {
    for (int k = 0; k < rg::TP_COUNT; k++) p.v[k] = v[k];
    static std::vector<double> ln;
    if (ln.empty()) for (int d = 0; d < 64; d++) ln.push_back(d ? series_ln(d) : 0.0);
    const double div = (double)v[rg::TP_DIV] / 1000.0, base = (double)v[rg::TP_BASE] / 1000.0;
    for (int d = 0; d < 64; d++)
        for (int m = 0; m < 64; m++) p.lmr[d * 64 + m] = d && m ? (short)(int)std::round((ln[d] * ln[m] / div + base) * 1024.0) : (short)0;
}
// The games use chess.h's position (rules, draws, adjudication); a search gets the packed one with Rustduck's key.
static rg::BPos packed(const Pos& p) {
    rg::BPos b = {};
    for (int k = 0; k < 6; k++)
        for (int c = 0; c < 2; c++)
            for (u64 s = p.bb[k] & p.col[c]; s; s &= s - 1) rg::place(b, c, k, CTZ(s));
    b.stm = p.stm; b.castle = p.castle; b.ep = 64; b.hm = p.hm;
    if (p.ep < 64 && rg::ep_capturable(b, p.stm == 0 ? p.ep - 8 : p.ep + 8, p.stm)) b.ep = p.ep;
    b.key = rg::full_hash(b);
    return b;
}
static u16 unpacked(const Pos& p, u32 m) {
    int from = rg::mfrom(m), to = rg::mto(m), kind = rg::mkind(m);
    bool capture = piece_at(p, to) != NOPIECE;
    int flag = kind >= 1 && kind <= 4 ? (capture ? 12 : 8) + kind - 1 : kind == 6 ? (to > from ? 2 : 3)
             : kind == 5 ? 5 : capture ? 4 : piece_at(p, from) == PAWN && std::abs(from - to) == 16 ? 1 : 0;
    return mk(from, to, flag);
}
