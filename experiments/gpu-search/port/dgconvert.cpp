// Training records from the games that rddatagen wrote: src/datagen.rs's filters (a position is left out when the side
// to move is in check, the move found is a capture or promotion, or the score is a mate score) and the packed format
// of tools/nnue-trainer (src/packed.rs). Rules can be changed here and the same games converted again.
//   c++ -std=c++17 -O3 port/dgconvert.cpp -o bin/dgconvert
//   dgconvert OUT.rfp GAMES.rdg...       dgconvert --text OUT.txt GAMES.rdg...  (datagen.rs's own lines, sorted by game)
#include <map>
#include "../chess.h"
#include "rd_board.h"
#include "datagen.h"
using namespace rg;

struct Rec { u64 occ; u8 nib[16]; short score; u8 result, stm; u32 pad; };
static_assert(sizeof(Rec) == 32, "layout");
static Rec record(const BPos& p, int score, int result) {
    Rec r = {};
    r.occ = occ_of(p);
    int n = 0;
    for (u64 o = r.occ; o; o &= o - 1, n++) {
        const int s = CTZ(o);
        r.nib[n / 2] |= (u8)((colour_at(p, s) << 3 | kind_at(p, s)) << (4 * (n & 1)));
    }
    r.score = (short)score; r.result = (u8)(result + 1); r.stm = p.stm;
    return r;
}

// ---- packed.rs, encoder side ----
constexpr u8 EMPTY = 0xff;
struct Board { u8 at[64]; u64 occ; int stm, result, score; };
static Board unpack(const Rec& r) {
    Board b;
    memset(b.at, EMPTY, 64);
    b.occ = r.occ; b.stm = r.stm; b.result = r.result; b.score = r.score;
    int n = 0;
    for (u64 o = r.occ; o; o &= o - 1, n++) b.at[CTZ(o)] = r.nib[n / 2] >> (4 * (n & 1)) & 15;
    return b;
}
struct Bits {
    std::vector<u64> words;
    u64 cur = 0;
    u32 n = 0;
    void put(u64 v, u32 bits) {
        if (!bits) return;
        cur |= v << n;
        n += bits;
        if (n >= 64) { words.push_back(cur); n -= 64; cur = n ? v >> (bits - n) : 0; }
    }
    void end() { if (n) words.push_back(cur); cur = 0; n = 0; }
};
static u32 width(u64 x) { return x ? 64 - (u32)__builtin_clzll(x) : 0; }
static u32 idx_bits(u32 n) { return n <= 1 ? 0 : width(n - 1); }
static u64 zigzag(long long v) { return ((u64)v << 1) ^ (u64)(v >> 63); }
static u32 eg_bits(u64 u, u32 k) { return 2 * width(u + (1ull << k)) - 1 - k; }
static void eg_put(Bits& w, u64 u, u32 k) {
    const u64 x = u + (1ull << k);
    const u32 nb = width(x);
    u32 zeros = nb - 1 - k;
    for (; zeros > 32; zeros -= 32) w.put(0, 32);
    w.put(0, zeros);
    w.put(1, 1);
    u32 low = nb - 1;
    u64 v = x & ((1ull << low) - 1);
    for (; low > 32; low -= 32, v >>= 32) w.put(v & 0xffffffffu, 32);
    w.put(v, low);
}
struct Op { int kind, a, b; };  // 0 move a -> b, 1 set a to piece b, 2 clear a
static void diff(const Board& prev, const Board& next, std::vector<Op>& ops) {
    ops.clear();
    u8 w[64];
    memcpy(w, prev.at, 64);
    const u8* t = next.at;
    for (bool more = true; more;) {
        more = false;
        for (int occupied = 0; occupied < 2 && !more; occupied++)
            for (int s = 0; s < 64; s++) {
                if (t[s] == EMPTY || w[s] == t[s] || (!occupied && w[s] != EMPTY)) continue;
                int from = 0;
                while (from < 64 && !(w[from] == t[s] && t[from] != t[s])) from++;
                if (from == 64) continue;
                ops.push_back({0, from, s});
                w[s] = t[s]; w[from] = EMPTY;
                more = true;
                break;
            }
    }
    for (int s = 0; s < 64; s++) if (w[s] != EMPTY && t[s] == EMPTY) { ops.push_back({2, s, 0}); w[s] = EMPTY; }
    for (int s = 0; s < 64; s++) if (w[s] != t[s]) { ops.push_back({1, s, t[s]}); w[s] = t[s]; }
}
static u32 ops_bits(u64 occ, const std::vector<Op>& ops) {
    u32 bits = 2;
    for (const Op& o : ops) {
        if (o.kind == 0) { bits += 7 + idx_bits(POPC(occ)); occ = (occ & ~BIT(o.a)) | BIT(o.b); }
        else if (o.kind == 1) { bits += 13; occ |= BIT(o.a); }
        else { bits += 3 + idx_bits(POPC(occ)); occ &= ~BIT(o.a); }
    }
    return bits;
}
static u32 key_bits(const Board& p) { return 85 + 4 * POPC(p.occ); }
struct Packer {
    FILE* f;
    std::vector<Rec> pending;
    size_t target = 1 << 16;
    u32 k_hint = 4;
    unsigned long long positions = 0, bytes = 8;
    explicit Packer(FILE* f) : f(f) { if (f) fwrite("RFPACK1\0", 1, 8, f); }
    void push(const Rec& r) {
        if (pending.size() >= 2 * target || (pending.size() >= target && fresh(pending.back(), r))) flush();
        pending.push_back(r);
    }
    static bool fresh(const Rec& a, const Rec& b) {  // a new game: a delta would not pay
        const Board q = unpack(a), p = unpack(b);
        if (q.result != p.result) return true;
        std::vector<Op> ops;
        diff(q, p, ops);
        return 2 + ops_bits(q.occ, ops) + 12 >= key_bits(p);
    }
    void flush() {
        if (pending.empty()) return;
        u32 unit = 0;
        for (const Rec& r : pending) { u32 a = unit, b = (u32)std::abs((int)r.score); while (b) { u32 c = a % b; a = b; b = c; } unit = a; }
        unit = std::max(unit, 1u);
        struct Plan { bool delta; std::vector<Op> ops; u64 u; };
        std::vector<Plan> plan;
        Board prev;
        for (size_t i = 0; i < pending.size(); i++) {
            const Board p = unpack(pending[i]);
            Plan c = {false, {}, 0};
            if (i && prev.result == p.result) {
                diff(prev, p, c.ops);
                c.u = zigzag((p.score - prev.score) / (int)unit);
                c.delta = (p.stm != prev.stm ? 1 : 2) + ops_bits(prev.occ, c.ops) + eg_bits(c.u, k_hint) < key_bits(p);
            }
            plan.push_back(c);
            prev = p;
        }
        u32 k = 0;
        u64 least = ~0ull;
        for (u32 t = 0; t <= 15; t++) { u64 s = 0; for (const Plan& c : plan) if (c.delta) s += eg_bits(c.u, t); if (s < least) { least = s; k = t; } }
        Bits w;
        u64 occ = 0;
        int stm = 0;
        for (size_t i = 0; i < pending.size(); i++) {
            const Board p = unpack(pending[i]);
            if (!plan[i].delta) {
                w.put(3, 2); w.put(p.occ & 0xffffffffu, 32); w.put(p.occ >> 32, 32);
                for (u64 o = p.occ; o; o &= o - 1) w.put(p.at[CTZ(o)], 4);
                w.put((u64)p.stm, 1); w.put((u64)p.result, 2); w.put((u16)(short)p.score, 16);
            } else {
                if (p.stm != stm) w.put(0, 1); else w.put(1, 2);
                for (const Op& o : plan[i].ops) {
                    if (o.kind == 0) { w.put(0, 1); w.put((u64)POPC(occ & (BIT(o.a) - 1)), idx_bits(POPC(occ))); w.put((u64)o.b, 6); occ = (occ & ~BIT(o.a)) | BIT(o.b); }
                    else if (o.kind == 1) { w.put(3, 3); w.put((u64)o.a, 6); w.put((u64)o.b, 4); occ |= BIT(o.a); }
                    else { w.put(7, 3); w.put((u64)POPC(occ & (BIT(o.a) - 1)), idx_bits(POPC(occ))); occ &= ~BIT(o.a); }
                }
                w.put(1, 2);
                eg_put(w, plan[i].u, k);
            }
            occ = p.occ;
            stm = p.stm;
        }
        w.end();
        k_hint = k;
        u8 head[20];
        const u32 n = (u32)pending.size(), len = (u32)w.words.size() * 8, crc = dg::crc32((const u8*)w.words.data(), len);
        const u16 un = (u16)unit;
        memcpy(head, "RFCK", 4); memcpy(head + 4, &n, 4); memcpy(head + 8, &len, 4); memcpy(head + 12, &crc, 4); memcpy(head + 16, &un, 2);
        head[18] = (u8)k; head[19] = 0;
        fwrite(head, 1, 20, f);
        fwrite(w.words.data(), 1, len, f);
        positions += n;
        bytes += 20 + len;
        pending.clear();
    }
};

static std::string fen_of(const BPos& p, int ply) {
    std::string s;
    for (int r = 7; r >= 0; r--) {
        int gap = 0;
        for (int f = 0; f < 8; f++) {
            const int k = kind_at(p, r * 8 + f);
            if (k < 0) { gap++; continue; }
            if (gap) s += char('0' + gap), gap = 0;
            s += (colour_at(p, r * 8 + f) ? "pnbrqk" : "PNBRQK")[k];
        }
        if (gap) s += char('0' + gap);
        if (r) s += '/';
    }
    s += p.stm ? " b " : " w ";
    std::string c;
    for (int b = 0; b < 4; b++) if (p.castle >> b & 1) c += "KQkq"[b];
    s += c.empty() ? "-" : c;
    s += ' ';
    if (p.ep < 64) { s += char('a' + p.ep % 8); s += char('1' + p.ep / 8); } else s += '-';
    return s + " " + std::to_string(p.hm) + " " + std::to_string(1 + ply / 2);
}

int main(int argc, char** argv) {
    const bool text = argc > 1 && !strcmp(argv[1], "--text");
    if (argc < 3 + text) { fprintf(stderr, "usage: dgconvert OUT.rfp GAMES.rdg... | dgconvert --text OUT.txt GAMES.rdg...\n"); return 2; }
    FILE* out = fopen(argv[1 + text], "wb");
    if (!out) { fprintf(stderr, "cannot write %s\n", argv[1 + text]); return 1; }
    Packer pack(text ? nullptr : out);
    std::map<u32, std::string> lines;
    unsigned long long games = 0, moves = 0, kept = 0, bad = 0, results[3] = {0, 0, 0}, ends[16] = {0};
    for (int a = 2 + text; a < argc; a++) {
        dg::FileHead head;
        long good = 0;
        std::vector<Rec> recs;
        const bool ok = dg::read_games(argv[a], head, good, [&](const dg::Stored& g) {
            BPos p = dg::start_position();
            std::string t;
            u16 list[256];
            recs.clear();
            for (size_t i = 0; i < g.moves.size(); i++) {
                const u32 m = g.moves[i];
                const int n = gen(p, false, 0, list);
                if (std::find(list, list + n, (u16)m) == list + n) { bad++; return; }
                if ((int)i >= g.opening) {
                    const int score = g.scores[i - g.opening];
                    const bool noisy = mkind(m) == 5 || promo_kind(m) >= 0 || ((occ_of(p) >> mto(m)) & 1);
                    if (!in_check(p) && !noisy && std::abs(score) < dg::MATE_SCORE) {
                        const long long v = (long long)score * head.label;
                        const int label = (int)(v >= 0 ? (v + 512) / 1024 : -((-v + 512) / 1024));
                        if (text) t += fen_of(p, (int)i) + " | " + std::to_string(label) + " | " + (g.result > 0 ? "1.0" : g.result ? "0.0" : "0.5") + "\n";
                        else recs.push_back(record(p, std::max(-32000, std::min(32000, label)), g.result));
                        kept++;
                    }
                    moves++;
                }
                BPos d;
                make(p, m, d);
                p = d;
            }
            games++;
            results[g.result + 1]++;
            ends[g.end & 15]++;
            if (text) lines[g.index] = t;
            else for (const Rec& r : recs) pack.push(r);
        });
        if (!ok) { fprintf(stderr, "%s: not a file of games\n", argv[a]); return 1; }
    }
    if (text) for (auto& l : lines) fwrite(l.second.data(), 1, l.second.size(), out);
    else pack.flush();
    fclose(out);
    fprintf(stderr, "%llu games, %llu searched moves, %llu positions kept (%.3f a move, %.1f a game), white wins/draws/black wins %llu/%llu/%llu, %llu bad games\n",
            games, moves, kept, (double)kept / std::max(moves, 1ull), (double)kept / std::max(games, 1ull), results[2], results[1], results[0], bad);
    fprintf(stderr, "ends: mate %llu, stalemate %llu, fifty %llu, repetition %llu, material %llu, mate score %llu, win %llu, draw %llu, length %llu\n",
            ends[1], ends[2], ends[3], ends[4], ends[5], ends[6], ends[7], ends[8], ends[9]);
    if (!text) fprintf(stderr, "%llu bytes, %.2f a position\n", pack.bytes, (double)pack.bytes / std::max(pack.positions, 1ull));
    return bad != 0;
}
