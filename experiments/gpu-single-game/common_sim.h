// Positions, moves and the reduction table as text and numbers, for the programs of this folder.
#pragma once
#include <cstdlib>
// What a correction may look at. The first fits gave the side to move a bonus whatever the position (an offset of 68 cp, and
// weights of the same sign for both sides), which no longer is one score seen from two sides: the search lost about 156 Elo with it.
// So a side's inputs count for it and the other side's against it, without an offset.
static inline void one_score(float* x) {
    static const bool off = getenv("BOTH_SIDES") != nullptr;
    if (off) return;
    for (int j = 0; j < rn::HALF; j++) { x[j] -= x[j + rn::HALF]; x[j + rn::HALF] = 0; }
    x[rn::H] = 0;
}
static BPos parse_fen(const std::string& fen) {
    BPos p = {};
    size_t i = 0;
    int r = 7, f = 0;
    for (; fen[i] != ' '; i++) {
        const char c = fen[i];
        if (c == '/') { r--; f = 0; }
        else if (c >= '1' && c <= '8') f += c - '0';
        else { const char* at = strchr("PNBRQKpnbrqk", c); const int k = (int)(at - "PNBRQKpnbrqk"); place(p, k / 6, k % 6, r * 8 + f++); }
    }
    p.stm = fen[++i] == 'b'; i += 2;
    for (; fen[i] != ' '; i++) if (fen[i] != '-') p.castle |= 1 << (strchr("KQkq", fen[i]) - "KQkq");
    p.ep = 64; i++;
    if (fen[i] != '-') {
        const int ep = (fen[i] - 'a') + 8 * (fen[i + 1] - '1');
        if (ep_capturable(p, p.stm ? ep + 8 : ep - 8, p.stm)) p.ep = (u8)ep;
        i++;
    }
    p.hm = (u8)atoi(fen.c_str() + i + 1);
    p.key = full_hash(p);
    return p;
}
static std::string uci(u32 m) {
    if (!m) return "0000";
    std::string s;
    for (int q : {mfrom(m), mto(m)}) { s += char('a' + q % 8); s += char('1' + q / 8); }
    if (promo_kind(m) >= 0) s += "pnbrq"[promo_kind(m)];
    return s;
}
static double ln(int n) {  // as Rustduck computes its reductions
    double x = n, result = 0.0;
    while (x >= 2.0) { x /= 2.0; result += 0.6931471805599453; }
    double y = x - 1.0, term = y;
    for (int k = 1; k < 20; ++k) { result += (k % 2 == 1 ? 1 : -1) * term / k; term *= y; }
    return result;
}

