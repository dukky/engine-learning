// Rustduck's self-play data generation (src/datagen.rs, engine e9f66702) as a state machine without a search of its
// own, so that the same rules drive the card (cuda/rddatagen.h) and the CPU (port/datacheck.cpp): random openings
// with a probe, game ends, adjudication; and the file of whole games that the training records are made from.
// Game g of a seed depends on (seed, g, nodes, opening plies) and the searching player only.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace dg {
using namespace rg;
constexpr u32 PROBE_NODES = 1000;
constexpr int OPENING_MAX = 400, MAX_PLIES = 400, MATE_SCORE = 30000 - 1000, WIN_SCORE = 1000, WIN_PLIES = 4,
              DRAW_SCORE = 10, DRAW_PLIES = 10, DRAW_MIN_PLY = 80;
// How a game ended. From ADJ_MATE to ADJ_DRAW the last move of the record was searched but not played.
enum End : u8 { PLAYING, CHECKMATE, STALEMATE, FIFTY, REPETITION, MATERIAL, ADJ_MATE, ADJ_WIN, ADJ_DRAW, PLY_CAP, NO_MOVE };
inline bool last_unplayed(int end) { return end >= ADJ_MATE && end <= ADJ_DRAW; }

inline u64 splitmix(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
inline BPos start_position() {
    BPos p = {};
    static const int back[8] = {ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK};
    for (int f = 0; f < 8; f++) {
        place(p, 0, back[f], f); place(p, 0, PAWN, 8 + f); place(p, 1, PAWN, 48 + f); place(p, 1, back[f], 56 + f);
    }
    p.castle = 15; p.ep = 64;
    p.key = full_hash(p);
    return p;
}
inline bool bare(const BPos& p) { return !(pawns(p) | rooks(p) | queens(p)) && POPC(knights(p) | bishops(p)) <= 1; }

struct DataGame {
    u32 index = 0;
    u64 rng = 0;
    int rand_plies = 8;
    BPos pos;
    std::vector<u64> keys;   // of the positions before `pos`, oldest first
    std::vector<u16> moves;  // from the start position
    std::vector<short> scores;  // of the moves after the opening, from White's view
    int opening = 0, count = 0;  // plies of the opening; searches of this game so far
    int win_run = 0, win_sign = 0, draw_run = 0, result = 0;
    End end = PLAYING;
    bool probing = false;

    DataGame() {}
    DataGame(u64 seed, u32 g, int rand_plies) : index(g), rng(splitmix(splitmix(seed) ^ g)), rand_plies(rand_plies) { open(); }
    u64 next_rand() { rng += 0x9E3779B97F4A7C15ull; return splitmix(rng); }
    int ply() const { return (int)moves.size(); }
    void play(u32 m) {
        BPos d;
        make(pos, m, d);
        keys.push_back(pos.key);
        moves.push_back((u16)m);
        pos = d;
    }
    void open() {  // the next random line that does not end the game; its probe is wanted next
        u16 list[256];
        for (;;) {
            opening = rand_plies + (int)(next_rand() & 1);
            pos = start_position();
            keys.clear(); moves.clear(); scores.clear();
            int n = 1;
            for (int i = 0; i < opening; i++) {
                n = gen(pos, false, 0, list);
                if (!n) break;
                play(list[next_rand() % (u64)n]);
            }
            if (n && gen(pos, false, 0, list)) break;
        }
        probing = true;
        count = 1;
    }
    // The search the game waits for is of `pos` after `keys`: `nodes` of them, the count-th of its player's tables
    // (1: cleared). False when the game is over.
    bool wants(u32 game_nodes, u32& nodes) {
        if (probing) { nodes = PROBE_NODES; return true; }
        nodes = game_nodes;
        return end == PLAYING;
    }
    void answer(u32 move, int score) {
        if (probing) {
            if (!move || std::abs(score) > OPENING_MAX) { open(); return; }
            probing = false;
            count = 0;
        } else {
            if (!move) { end = NO_MOVE; result = 0; return; }
            const int white = pos.stm ? -score : score, ply = this->ply();
            moves.push_back((u16)move);
            scores.push_back((short)white);
            if (std::abs(white) >= MATE_SCORE) { stop(ADJ_MATE, white > 0 ? 1 : -1); return; }
            if (std::abs(white) >= WIN_SCORE) {
                const int sign = white > 0 ? 1 : -1;
                win_run = sign == win_sign ? win_run + 1 : 1;
                win_sign = sign;
                if (win_run >= WIN_PLIES) { stop(ADJ_WIN, sign); return; }
            } else win_run = win_sign = 0;
            draw_run = ply >= DRAW_MIN_PLY && std::abs(white) <= DRAW_SCORE ? draw_run + 1 : 0;
            if (draw_run >= DRAW_PLIES) { stop(ADJ_DRAW, 0); return; }
            moves.pop_back();
            play(move);
        }
        // what the engine looks at before its next search
        if (ply() >= MAX_PLIES) { stop(PLY_CAP, 0); return; }
        u16 list[256];
        if (!gen(pos, false, 0, list)) { if (in_check(pos)) stop(CHECKMATE, pos.stm ? 1 : -1); else stop(STALEMATE, 0); return; }
        if (pos.hm >= 100) { stop(FIFTY, 0); return; }
        const size_t window = std::min((size_t)pos.hm, keys.size());
        if (std::count(keys.end() - window, keys.end(), pos.key) >= 2) { stop(REPETITION, 0); return; }
        if (bare(pos)) { stop(MATERIAL, 0); return; }
        count++;
    }
    void stop(End why, int who) { end = why; result = who; }
};

// ---- the file of whole games ----
// Header, then blocks, each complete in itself: a file cut short by a crash is good up to its last whole block.
struct FileHead {
    char magic[8];            // RDGAMES1
    u64 seed, net;            // the net file's checksum
    u32 nodes, rand_plies;
    u32 label;                // a record's score is score * label / 1024, rounded away from zero at the half
    u32 tt_bits, cont_bits, corr_bits;
    u32 soft, rule;           // no new depth after this many nodes, moved by the clock's rules or not (rd_lane.h); `nodes` is then the hard limit
    u32 tt8, other;           // sets of the table with 8-byte entries, 0 for the engine's own table
};
static_assert(sizeof(FileHead) == 64, "layout");
struct BlockHead { char magic[4]; u32 games, bytes, crc; };  // RDBK
// A game in a block: index (4 bytes), plies (2), opening plies (1), result + 1 | end << 2 (1), the moves (2 bytes
// each: from | to << 6 | kind << 12 | 0x8000, kind 1-4 promotion to N B R Q, 5 en passant, 6 castling), then the scores
// of the moves after the opening (2 bytes each, engine units, White's view). 4 bytes a searched move, 8 a game.
inline u32 crc32(const u8* p, size_t n, u32 c = 0) {
    static u32 t[256];
    if (!t[1]) for (u32 i = 0; i < 256; i++) { u32 x = i; for (int k = 0; k < 8; k++) x = x & 1 ? 0xEDB88320u ^ (x >> 1) : x >> 1; t[i] = x; }
    c = ~c;
    while (n--) c = t[(c ^ *p++) & 255] ^ (c >> 8);
    return ~c;
}
inline u64 file_sum(const char* path) {  // FNV-1a over the whole file
    u64 h = 0xcbf29ce484222325ull;
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    std::vector<u8> b(1 << 20);
    for (size_t n; (n = fread(b.data(), 1, b.size(), f)) > 0;) for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
    fclose(f);
    return h;
}
struct GameWriter {
    FILE* f = nullptr;
    std::vector<u8> block;
    u32 games = 0;
    unsigned long long bytes = 0;
    void add(const DataGame& g) {
        auto put = [&](const void* p, size_t n) { block.insert(block.end(), (const u8*)p, (const u8*)p + n); };
        const u16 plies = (u16)g.moves.size();
        const u8 opening = (u8)g.opening, how = (u8)((g.result + 1) | g.end << 2);
        put(&g.index, 4); put(&plies, 2); put(&opening, 1); put(&how, 1);
        put(g.moves.data(), g.moves.size() * 2);
        put(g.scores.data(), g.scores.size() * 2);
        games++;
    }
    bool flush() {  // a whole block, on disk
        if (!games) return true;
        BlockHead h = {{'R', 'D', 'B', 'K'}, games, (u32)block.size(), crc32(block.data(), block.size())};
        const bool ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(block.data(), 1, block.size(), f) == block.size() && !fflush(f);
        bytes += sizeof h + block.size();
        block.clear();
        games = 0;
        return ok;
    }
};
struct Stored { u32 index; int opening, result; End end; std::vector<u16> moves; std::vector<short> scores; };
// Calls f(game) for every game of the whole blocks; `good` gets the length of the file up to there. False without a header.
template <class F>
inline bool read_games(const char* path, FileHead& head, long& good, F f) {
    FILE* in = fopen(path, "rb");
    if (!in) return false;
    if (fread(&head, sizeof head, 1, in) != 1 || memcmp(head.magic, "RDGAMES1", 8)) { fclose(in); return false; }
    good = sizeof head;
    BlockHead h;
    std::vector<u8> b;
    while (fread(&h, sizeof h, 1, in) == 1 && !memcmp(h.magic, "RDBK", 4) && h.bytes < 1u << 30) {
        b.resize(h.bytes);
        if (fread(b.data(), 1, h.bytes, in) != h.bytes || crc32(b.data(), h.bytes) != h.crc) break;
        good += (long)sizeof h + h.bytes;
        const u8* p = b.data();
        for (u32 i = 0; i < h.games; i++) {
            Stored g;
            u16 plies;
            memcpy(&g.index, p, 4); memcpy(&plies, p + 4, 2);
            g.opening = p[6]; g.result = (p[7] & 3) - 1; g.end = (End)(p[7] >> 2);
            p += 8;
            g.moves.resize(plies); g.scores.resize(plies - g.opening);
            memcpy(g.moves.data(), p, plies * 2); p += plies * 2;
            memcpy(g.scores.data(), p, g.scores.size() * 2); p += g.scores.size() * 2;
            f(g);
        }
    }
    fclose(in);
    return true;
}
}  // namespace dg
