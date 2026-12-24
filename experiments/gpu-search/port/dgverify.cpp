// A second look at a file of games and at the records made from it, with another board (../chess.h, not the one that
// played and converted): every move legal, every end and result right by the rules, and the records, unpacked by the
// trainer itself (`nnue-trainer unpack X.rfp X.bin`), equal to those of the replayed games in the same order.
//   c++ -std=c++17 -O3 port/dgverify.cpp -o bin/dgverify;  dgverify GAMES.rdg RECORDS.bin
// With one file, X.bin alone: its statistics.
#include <cmath>
#include <map>
#include "../chess.h"
#include "rd_board.h"
#include "datagen.h"

struct Stats {
    double n = 0, sum = 0, squares = 0, abs_sum = 0, pieces = 0, white = 0, results[3] = {0, 0, 0};
    std::map<int, double> bands;  // of |score| in net units (a pawn is about 200)
    double by_pieces[5] = {0};
    void add(int score, int result, int stm, int count) {
        n++; sum += score; squares += (double)score * score; abs_sum += std::abs(score); pieces += count; white += !stm; results[result]++;
        const int a = std::abs(score);
        bands[a <= 20 ? 20 : a <= 100 ? 100 : a <= 300 ? 300 : a <= 1000 ? 1000 : a <= 2000 ? 2000 : 99999]++;
        by_pieces[count <= 6 ? 0 : count <= 12 ? 1 : count <= 20 ? 2 : count <= 28 ? 3 : 4]++;
    }
    void print() {
        const double mean = sum / n;
        printf("%.0f positions: score mean %.1f, spread %.1f, mean size %.1f; White to move %.1f%%; pieces %.2f\n", n, mean, std::sqrt(squares / n - mean * mean), abs_sum / n, 100 * white / n, pieces / n);
        printf("  results by position: White wins %.1f%%, draws %.1f%%, Black wins %.1f%%\n", 100 * results[2] / n, 100 * results[1] / n, 100 * results[0] / n);
        printf("  size of the score:");
        for (auto& b : bands) printf("  %s%d %.1f%%", b.first == 99999 ? "above " : "to ", b.first == 99999 ? 2000 : b.first, 100 * b.second / n);
        printf("\n  pieces on the board:  to 6 %.1f%%  to 12 %.1f%%  to 20 %.1f%%  to 28 %.1f%%  more %.1f%%\n", 100 * by_pieces[0] / n, 100 * by_pieces[1] / n, 100 * by_pieces[2] / n, 100 * by_pieces[3] / n, 100 * by_pieces[4] / n);
    }
};
static Pos start_pos() {
    Pos p = {};
    static const int back[8] = {ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK};
    for (int f = 0; f < 8; f++) {
        p.bb[back[f]] |= BIT(f) | BIT(56 + f);
        p.bb[PAWN] |= BIT(8 + f) | BIT(48 + f);
    }
    p.col[0] = 0xffffull; p.col[1] = 0xffffull << 48;
    p.castle = 15; p.ep = 64;
    return p;
}
static std::string board_key(const Pos& p) {  // the whole position as repetition sees it
    std::string k((const char*)p.bb, sizeof p.bb);
    k.append((const char*)p.col, sizeof p.col);
    k += (char)p.stm; k += (char)p.castle;
    int ep = 64;
    if (p.ep < 64) {  // counts only if it can be taken
        u16 list[256];
        const int n = gen_moves(p, list, true);
        for (int i = 0; i < n; i++) if (MV_FL(list[i]) == 5) { Pos d; make_move(p, list[i], d); if (legal_after(d, p.stm)) ep = p.ep; }
    }
    k += (char)ep;
    return k;
}
int main(int argc, char** argv) {
    if (argc == 2) {
        FILE* f = fopen(argv[1], "rb");
        Stats s;
        u8 r[32];
        while (f && fread(r, 32, 1, f) == 1) { short v; u64 occ; memcpy(&v, r + 24, 2); memcpy(&occ, r, 8); s.add(v, r[26], r[27], POPC(occ)); }
        if (s.n) s.print();
        return !s.n;
    }
    if (argc < 3) return 2;
    FILE* records = fopen(argv[2], "rb");
    if (!records) return 1;
    dg::FileHead head;
    long good;
    unsigned long long games = 0, moves = 0, kept = 0, wrong_move = 0, wrong_end = 0, wrong_record = 0, plies = 0, results[3] = {0, 0, 0}, ends[16] = {0};
    double length2 = 0;
    Stats all;
    dg::read_games(argv[1], head, good, [&](const dg::Stored& g) {
        Pos p = start_pos();
        std::vector<std::string> seen;
        const size_t played = g.moves.size() - (dg::last_unplayed(g.end) ? 1 : 0);
        int win = 0, sign = 0, draw = 0, end = dg::PLAYING, result = 0;
        u16 list[256];
        auto legal = [&](int& n) { const int all_n = gen_moves(p, list, false); n = 0; for (int i = 0; i < all_n; i++) { Pos d; make_move(p, list[i], d); if (legal_after(d, p.stm)) list[n++] = list[i]; } };
        for (size_t i = 0; i <= g.moves.size(); i++) {
            int n;
            legal(n);
            const std::string key = board_key(p);
            if ((int)i >= g.opening && end == dg::PLAYING) {  // may the game go on?
                int minors = POPC(p.bb[KNIGHT] | p.bb[BISHOP]);
                if (i >= 400) end = dg::PLY_CAP;
                else if (!n) { end = in_check(p) ? dg::CHECKMATE : dg::STALEMATE; result = in_check(p) ? (p.stm ? 1 : -1) : 0; }
                else if (p.hm >= 100) end = dg::FIFTY;
                else if (std::count(seen.begin(), seen.end(), key) >= 2) end = dg::REPETITION;
                else if (!(p.bb[PAWN] | p.bb[ROOK] | p.bb[QUEEN]) && minors <= 1) end = dg::MATERIAL;
            }
            if (i == g.moves.size()) break;
            seen.push_back(key);
            const u32 m = g.moves[i];
            const int from = m & 63, to = (m >> 6) & 63, kind = (m >> 12) & 7;
            int at = -1;
            for (int k = 0; k < n; k++) {
                const int fl = MV_FL(list[k]), promo = fl >= 8 ? (fl & 3) + 1 : 0;
                if (MV_FROM(list[k]) == from && MV_TO(list[k]) == to && promo == (kind <= 4 ? kind : 0)) at = k;
            }
            if (at < 0) { wrong_move++; return; }
            const int fl = MV_FL(list[at]);
            if ((int)i >= g.opening) {
                if (end != dg::PLAYING) { wrong_end++; return; }  // it should have ended before this move
                const int score = g.scores[i - g.opening], size = std::abs(score);
                moves++;
                if (!in_check(p) && fl != 4 && fl < 8 && fl != 5 && size < 29000) {
                    u8 r[32], want[32] = {0};
                    const u64 occ = p.col[0] | p.col[1];
                    memcpy(want, &occ, 8);
                    int c = 0;
                    for (u64 o = occ; o; o &= o - 1, c++) { const int s = CTZ(o); want[8 + c / 2] |= (u8)((piece_at(p, s) | (int)((p.col[1] >> s) & 1) << 3) << (4 * (c & 1))); }
                    const short label = (short)(score * 2);
                    memcpy(want + 24, &label, 2);
                    want[26] = (u8)(g.result + 1); want[27] = p.stm;
                    if (fread(r, 32, 1, records) != 1 || memcmp(r, want, 32)) wrong_record++;
                    all.add(label, want[26], want[27], c);
                    kept++;
                }
                if (size >= 29000) { end = dg::ADJ_MATE; result = score > 0 ? 1 : -1; }
                else {
                    if (size >= 1000) { const int s = score > 0 ? 1 : -1; win = s == sign ? win + 1 : 1; sign = s; } else win = sign = 0;
                    draw = i >= 80 && size <= 10 ? draw + 1 : 0;
                    if (win >= 4) { end = dg::ADJ_WIN; result = sign; }
                    else if (draw >= 10) end = dg::ADJ_DRAW;
                }
                if (end != dg::PLAYING && i + 1 != g.moves.size()) { wrong_end++; return; }
            }
            if (i < played) { Pos d; make_move(p, list[at], d); p = d; }
            else break;
        }
        if (end != g.end || result != g.result) wrong_end++;
        games++; plies += played; length2 += (double)played * played; results[g.result + 1]++; ends[g.end & 15]++;
    });
    u8 extra;
    const bool left = fread(&extra, 1, 1, records) == 1;
    printf("%llu games replayed on the other board: %llu searched moves, %llu with an illegal move, %llu with a wrong end or result; %llu records, %llu different%s\n",
           games, moves, wrong_move, wrong_end, kept, wrong_record, left ? ", MORE RECORDS THAN MOVES" : "");
    const double mean = (double)plies / games;
    printf("plies a game %.1f (spread %.1f); kept %.1f%% of the searched moves, %.1f a game; games: White wins %.1f%%, draws %.1f%%, Black wins %.1f%%\n", mean, std::sqrt(length2 / games - mean * mean),
           100.0 * kept / moves, (double)kept / games, 100.0 * results[2] / games, 100.0 * results[1] / games, 100.0 * results[0] / games);
    all.print();
    return wrong_move || wrong_end || wrong_record || left || !games;
}
