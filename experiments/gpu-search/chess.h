// Board, move generation and perft shared verbatim by the CPU build (clang++)
// and the GPU build (Metal Shading Language, compiled at run time).
// Everything here is plain integer code on 64-bit bitboards; no tables.
#ifndef CHESS_H
#define CHESS_H
// DEVICE_BUILD: the search is compiled for a GPU (Metal, or CUDA with -DGPU_CUDA).
#if defined(__METAL_VERSION__) || defined(GPU_CUDA)
#define DEVICE_BUILD 1
#endif
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define TH thread
#define DEV device
#define INL inline
typedef ulong u64; typedef uint u32; typedef ushort u16; typedef uchar u8;
#define CTZ(x) ((int)ctz((u64)(x)))
#define POPC(x) ((int)popcount((u64)(x)))
#define REV(x) reverse_bits((u64)(x))
#ifndef PLAIN_BITS  // 64-bit work in the 32-bit halves the GPU has
#undef CTZ
#undef POPC
#undef REV
inline int ctz_halves(ulong x) { const uint2 h = as_type<uint2>(x); return h.x ? (int)ctz(h.x) : 32 + (int)ctz(h.y); }
inline int popc_halves(ulong x) { const uint2 h = as_type<uint2>(x); return (int)(popcount(h.x) + popcount(h.y)); }
inline ulong rev_halves(ulong x) { const uint2 h = as_type<uint2>(x); return as_type<ulong>(uint2(reverse_bits(h.y), reverse_bits(h.x))); }
inline ulong bit_halves(int s) { const uint b = 1u << (s & 31); return as_type<ulong>(s & 32 ? uint2(0, b) : uint2(b, 0)); }
#define CTZ(x) ctz_halves((u64)(x))
#define POPC(x) popc_halves((u64)(x))
#define REV(x) rev_halves((u64)(x))
#define BIT(s) bit_halves((int)(s))
#endif
#elif defined(GPU_CUDA)
#include <cstdint>
#define TH
#define DEV
#define INL __host__ __device__ inline
typedef uint64_t u64; typedef uint32_t u32; typedef uint16_t u16; typedef uint8_t u8;
#ifdef __CUDA_ARCH__
#define CTZ(x) (__ffsll((long long)(u64)(x)) - 1)
#define POPC(x) __popcll((u64)(x))
#define REV(x) __brevll((u64)(x))
#else
#define CTZ(x) ((int)__builtin_ctzll(x))
#define POPC(x) ((int)__builtin_popcountll(x))
static inline u64 reverse64(u64 x) {
    x = ((x >> 1) & 0x5555555555555555ull) | ((x & 0x5555555555555555ull) << 1);
    x = ((x >> 2) & 0x3333333333333333ull) | ((x & 0x3333333333333333ull) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0Full) | ((x & 0x0F0F0F0F0F0F0F0Full) << 4);
    return __builtin_bswap64(x);
}
#define REV(x) reverse64(x)
#endif
#else
#include <cstdint>
#define TH
#define DEV
#define INL static inline
typedef uint64_t u64; typedef uint32_t u32; typedef uint16_t u16; typedef uint8_t u8;
#define CTZ(x) ((int)__builtin_ctzll(x))
#define POPC(x) ((int)__builtin_popcountll(x))
#ifdef __clang__
#define REV(x) __builtin_bitreverse64(x)
#else  // gcc has no such builtin
static inline u64 reverse64(u64 x) {
    x = ((x >> 1) & 0x5555555555555555ull) | ((x & 0x5555555555555555ull) << 1);
    x = ((x >> 2) & 0x3333333333333333ull) | ((x & 0x3333333333333333ull) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0Full) | ((x & 0x0F0F0F0F0F0F0F0Full) << 4);
    return __builtin_bswap64(x);
}
#define REV(x) reverse64(x)
#endif
#endif

#ifndef BIT
#define BIT(s) (((u64)1) << (s))
#endif
enum { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NOPIECE };
#define FILE_A 0x0101010101010101ul
#define FILE_H 0x8080808080808080ul

struct Pos {
    u64 bb[6];   // by piece type, both colours
    u64 col[2];  // by colour
    u64 key;     // zobrist-style key, incrementally updated
    u8 stm, castle, ep, hm;  // side to move, rights WK=1 WQ=2 BK=4 BQ=8, ep square or 64, halfmove clock (hm)
};

INL u64 mix64(u64 x) {
    x += 0x9E3779B97F4A7C15ul;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ul;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBul;
    return x ^ (x >> 31);
}
INL u64 zob_piece(int pt, int c, int sq) { return mix64((u64)((pt * 2 + c) * 64 + sq + 1)); }
INL u64 zob_castle(int r) { return mix64(1000 + (u64)r); }
INL u64 zob_ep(int sq) { return mix64(2000 + (u64)(sq & 7)); }
#define ZOB_STM 0xD1B54A32D192ED03ul

INL u64 knight_att(u64 b) {
    u64 l1 = (b >> 1) & 0x7f7f7f7f7f7f7f7ful, l2 = (b >> 2) & 0x3f3f3f3f3f3f3f3ful;
    u64 r1 = (b << 1) & 0xfefefefefefefefeul, r2 = (b << 2) & 0xfcfcfcfcfcfcfcfcul;
    u64 h1 = l1 | r1, h2 = l2 | r2;
    return (h1 << 16) | (h1 >> 16) | (h2 << 8) | (h2 >> 8);
}
INL u64 king_att(u64 b) {
    u64 a = ((b << 1) & ~FILE_A) | ((b >> 1) & ~FILE_H) | b;
    return (a | (a << 8) | (a >> 8)) & ~b;
}
INL u64 pawn_att(u64 b, int c) {  // squares attacked by pawns of colour c on b
    if (c == 0) return ((b & ~FILE_H) << 9) | ((b & ~FILE_A) << 7);
    return ((b & ~FILE_H) >> 7) | ((b & ~FILE_A) >> 9);
}
// Hyperbola quintessence: sliding attacks along one line, using bit reversal.
INL u64 line_att(u64 occ, u64 mask, int sq) {
    u64 s = BIT(sq), o = occ & mask;
    u64 f = o - 2 * s, b = REV(o) - 2 * REV(s);
    return (f ^ REV(b)) & mask;
}
INL u64 diag_mask(int sq) {
    int d = 8 * (sq & 7) - (sq & 56), n = -d & (d >> 31), s = d & (-d >> 31);
    return ((0x8040201008040201ul >> s) << n) & ~BIT(sq);
}
INL u64 anti_mask(int sq) {
    int d = 56 - 8 * (sq & 7) - (sq & 56), n = -d & (d >> 31), s = d & (-d >> 31);
    return ((0x0102040810204080ul >> s) << n) & ~BIT(sq);
}
#ifdef RG_TABLES
// Metal, with tables the host writes into the program (metal/rdsearch.mm). On Apple's GPU a shift, a bit reversal or a count costs four
// additions, and a 64-bit shift by a variable sixteen (metal/optest.mm). So the lines come from a table, the board is reversed
// once for all lines, and what they give is reversed back once. RG_LINES: diagonal, antidiagonal, file, rank without the square.
inline ulong2 rays_up(ulong2 line, ulong occ, ulong twice) { const ulong2 o = line & occ; return (o ^ (o - twice)) & line; }
inline u64 rays(ulong2 up, ulong2 down, int sq, u64 occ) {
    const ulong s = BIT(sq), r = BIT(63 - sq);
    const ulong2 a = rays_up(up, occ, s + s), b = rays_up(down, REV(occ), r + r);
    return a.x | a.y | REV(b.x | b.y);
}
inline u64 bishop_att(int sq, u64 occ) { return rays(RG_LINES[sq].xy, RG_LINES[63 - sq].xy, sq, occ); }
inline u64 rook_att(int sq, u64 occ) { return rays(RG_LINES[sq].zw, RG_LINES[63 - sq].zw, sq, occ); }
inline u64 knight_from(int sq) { return RG_LEAPS[sq].x; }
inline u64 king_from(int sq) { return RG_LEAPS[sq].y; }
inline u64 pawn_from(int sq, int c) { return c ? RG_LEAPS[sq].w : RG_LEAPS[sq].z; }
inline u32 bit_on(u64 x, int sq) { const uint2 h = as_type<uint2>(x); return (sq & 32 ? h.y : h.x) >> (sq & 31) & 1; }
#else
INL u64 knight_from(int sq) { return knight_att(BIT(sq)); }
INL u64 king_from(int sq) { return king_att(BIT(sq)); }
INL u64 pawn_from(int sq, int c) { return pawn_att(BIT(sq), c); }
INL u32 bit_on(u64 x, int sq) { return (u32)(x >> sq) & 1; }
INL u64 bishop_att(int sq, u64 occ) { return line_att(occ, diag_mask(sq), sq) | line_att(occ, anti_mask(sq), sq); }
INL u64 rook_att(int sq, u64 occ) {
    u64 fm = (FILE_A << (sq & 7)) & ~BIT(sq), rm = (0xFFul << (sq & 56)) & ~BIT(sq);
    return line_att(occ, fm, sq) | line_att(occ, rm, sq);
}
#endif

INL bool attacked(const TH Pos& p, int sq, int by) {
    u64 occ = p.col[0] | p.col[1], mine = p.col[by], s = BIT(sq);
    if (pawn_att(s, by ^ 1) & p.bb[PAWN] & mine) return true;
    if (knight_att(s) & p.bb[KNIGHT] & mine) return true;
    if (king_att(s) & p.bb[KING] & mine) return true;
    if (bishop_att(sq, occ) & (p.bb[BISHOP] | p.bb[QUEEN]) & mine) return true;
    if (rook_att(sq, occ) & (p.bb[ROOK] | p.bb[QUEEN]) & mine) return true;
    return false;
}
INL int king_sq(const TH Pos& p, int c) { return CTZ(p.bb[KING] & p.col[c]); }
INL bool in_check(const TH Pos& p) { return attacked(p, king_sq(p, p.stm), p.stm ^ 1); }
INL int piece_at(const TH Pos& p, int sq) {
    u64 s = BIT(sq);
    for (int t = 0; t < 6; t++) if (p.bb[t] & s) return t;
    return NOPIECE;
}

// Move: from(6) | to(6)<<6 | flags<<12.
// flags: 0 quiet, 1 double push, 2 O-O, 3 O-O-O, 4 capture, 5 en passant,
//        8..11 promote N,B,R,Q; 12..15 promote with capture.
INL u16 mk(int f, int t, int fl) { return (u16)(f | (t << 6) | (fl << 12)); }
#define MV_FROM(m) ((int)((m) & 63))
#define MV_TO(m) ((int)(((m) >> 6) & 63))
#define MV_FL(m) ((int)((m) >> 12))

template <class P> INL void add_pawn_moves(P mv, TH int& n, u64 tg, int delta, int fl, u64 promo_rank, bool qonly) {
    while (tg) {
        int to = CTZ(tg); tg &= tg - 1;
        int from = to - delta;
        if (BIT(to) & promo_rank) {
            int base = fl == 4 ? 12 : 8;
            if (qonly && fl != 4) { mv[n++] = mk(from, to, base + 3); continue; }
            mv[n++] = mk(from, to, base + 3); mv[n++] = mk(from, to, base + 2);
            mv[n++] = mk(from, to, base + 1); mv[n++] = mk(from, to, base);
        } else mv[n++] = mk(from, to, fl);
    }
}
template <class P> INL void add_moves(P mv, TH int& n, int from, u64 tg, u64 opp) {
    while (tg) {
        int to = CTZ(tg); tg &= tg - 1;
        mv[n++] = mk(from, to, (BIT(to) & opp) ? 4 : 0);
    }
}

// Pseudo-legal moves. caps_only: captures and queen promotions (for quiescence).
template <class P> INL int gen_moves(const TH Pos& p, P mv, bool caps_only) {
    int n = 0, us = p.stm, them = us ^ 1;
    u64 own = p.col[us], opp = p.col[them], occ = own | opp, empty = ~occ;
    u64 tg = caps_only ? opp : ~own;
    u64 pw = p.bb[PAWN] & own;
    if (us == 0) {
        u64 one = (pw << 8) & empty;
        u64 two = ((one & 0x0000000000FF0000ul) << 8) & empty;
        u64 pr = 0xFF00000000000000ul;
        add_pawn_moves(mv, n, ((pw & ~FILE_A) << 7) & opp, 7, 4, pr, caps_only);
        add_pawn_moves(mv, n, ((pw & ~FILE_H) << 9) & opp, 9, 4, pr, caps_only);
        add_pawn_moves(mv, n, one & (caps_only ? pr : ~0ul), 8, 0, pr, caps_only);
        if (!caps_only) add_pawn_moves(mv, n, two, 16, 1, pr, false);
    } else {
        u64 one = (pw >> 8) & empty;
        u64 two = ((one & 0x0000FF0000000000ul) >> 8) & empty;
        u64 pr = 0xFFul;
        add_pawn_moves(mv, n, ((pw & ~FILE_A) >> 9) & opp, -9, 4, pr, caps_only);
        add_pawn_moves(mv, n, ((pw & ~FILE_H) >> 7) & opp, -7, 4, pr, caps_only);
        add_pawn_moves(mv, n, one & (caps_only ? pr : ~0ul), -8, 0, pr, caps_only);
        if (!caps_only) add_pawn_moves(mv, n, two, -16, 1, pr, false);
    }
    if (p.ep < 64) {
        u64 att = pawn_att(BIT(p.ep), them) & pw;
        while (att) { int f = CTZ(att); att &= att - 1; mv[n++] = mk(f, p.ep, 5); }
    }
    u64 b = p.bb[KNIGHT] & own;
    while (b) { int f = CTZ(b); b &= b - 1; add_moves(mv, n, f, knight_att(BIT(f)) & tg, opp); }
    b = p.bb[BISHOP] & own;
    while (b) { int f = CTZ(b); b &= b - 1; add_moves(mv, n, f, bishop_att(f, occ) & tg, opp); }
    b = p.bb[ROOK] & own;
    while (b) { int f = CTZ(b); b &= b - 1; add_moves(mv, n, f, rook_att(f, occ) & tg, opp); }
    b = p.bb[QUEEN] & own;
    while (b) { int f = CTZ(b); b &= b - 1; add_moves(mv, n, f, (bishop_att(f, occ) | rook_att(f, occ)) & tg, opp); }
    int ks = CTZ(p.bb[KING] & own);
    add_moves(mv, n, ks, king_att(BIT(ks)) & tg, opp);
    if (!caps_only) {
        int sh = us == 0 ? 0 : 56, rk = us == 0 ? 1 : 4;
        if ((p.castle & rk) && !(occ & (0x60ul << sh)) && !attacked(p, 4 + sh, them) &&
            !attacked(p, 5 + sh, them) && !attacked(p, 6 + sh, them))
            mv[n++] = mk(4 + sh, 6 + sh, 2);
        if ((p.castle & (rk << 1)) && !(occ & (0x0Eul << sh)) && !attacked(p, 4 + sh, them) &&
            !attacked(p, 3 + sh, them) && !attacked(p, 2 + sh, them))
            mv[n++] = mk(4 + sh, 2 + sh, 3);
    }
    return n;
}

INL void put(TH Pos& p, int pt, int c, int sq) {  // toggle a piece
    u64 s = BIT(sq);
    p.bb[pt] ^= s; p.col[c] ^= s; p.key ^= zob_piece(pt, c, sq);
}
INL int castle_loss(int sq) {
    return sq == 4 ? 3 : sq == 0 ? 2 : sq == 7 ? 1 : sq == 60 ? 12 : sq == 56 ? 8 : sq == 63 ? 4 : 0;
}
// Copy-make. Does not test legality (caller tests the mover's king).
INL void make_move(const TH Pos& src, u16 m, TH Pos& d) {
    d = src;
    int us = src.stm, them = us ^ 1, from = MV_FROM(m), to = MV_TO(m), fl = MV_FL(m);
    int pt = piece_at(src, from);
    if (src.ep < 64) d.key ^= zob_ep(src.ep);
    d.key ^= zob_castle(src.castle);
    bool cap = fl == 4 || fl == 5 || fl >= 12;
    d.hm = (pt == PAWN || cap) ? 0 : src.hm + 1;
    if (cap) {
        if (fl == 5) put(d, PAWN, them, us == 0 ? to - 8 : to + 8);
        else put(d, piece_at(src, to), them, to);
    }
    put(d, pt, us, from);
    put(d, fl >= 8 ? (fl & 3) + 1 : pt, us, to);
    if (fl == 2) { put(d, ROOK, us, to + 1); put(d, ROOK, us, to - 1); }
    else if (fl == 3) { put(d, ROOK, us, to - 2); put(d, ROOK, us, to + 1); }
    d.ep = fl == 1 ? (u8)((from + to) >> 1) : 64;
    if (d.ep < 64) d.key ^= zob_ep(d.ep);
    d.castle = src.castle & ~(castle_loss(from) | castle_loss(to));
    d.key ^= zob_castle(d.castle);
    d.stm = (u8)them; d.key ^= ZOB_STM;
}
INL bool legal_after(const TH Pos& d, int mover) {  // mover's king safe in d
    return !attacked(d, king_sq(d, mover), mover ^ 1);
}

#define PERFT_MAXD 8
// Iterative perft with explicit stack; counts leaf nodes at `depth`.
INL u64 perft_run(const TH Pos& root, int depth) {
    if (depth == 0) return 1;
    Pos st[PERFT_MAXD + 1];
    u16 mv[PERFT_MAXD * 256];
    int n[PERFT_MAXD + 1], idx[PERFT_MAXD + 1];
    u64 total = 0;
    int ply = 0;
    st[0] = root; n[0] = gen_moves(st[0], mv, false); idx[0] = 0;
    while (ply >= 0) {
        if (idx[ply] == n[ply]) { ply--; continue; }
        u16 m = mv[ply * 256 + idx[ply]++];
        make_move(st[ply], m, st[ply + 1]);
        if (!legal_after(st[ply + 1], st[ply].stm)) continue;
        if (ply + 1 == depth) { total++; continue; }
        ply++;
        n[ply] = gen_moves(st[ply], mv + ply * 256, false); idx[ply] = 0;
    }
    return total;
}

#ifndef __METAL_VERSION__
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
static_assert(sizeof(Pos) == 80, "Pos layout");
static inline bool pos_from_fen(const char* fen, Pos& p) {
    memset(&p, 0, sizeof p);
    int sq = 56;
    const char* c = fen;
    for (; *c && *c != ' '; c++) {
        if (*c == '/') sq -= 16;
        else if (*c >= '1' && *c <= '8') sq += *c - '0';
        else {
            const char* s = strchr("PNBRQKpnbrqk", *c);
            if (!s) return false;
            int i = (int)(s - "PNBRQKpnbrqk"), pt = i % 6, col = i / 6;
            p.bb[pt] |= BIT(sq); p.col[col] |= BIT(sq); sq++;
        }
    }
    if (*c) c++;
    p.stm = (*c == 'b'); while (*c && *c != ' ') c++; if (*c) c++;
    for (; *c && *c != ' '; c++) p.castle |= *c == 'K' ? 1 : *c == 'Q' ? 2 : *c == 'k' ? 4 : *c == 'q' ? 8 : 0;
    if (*c) c++;
    p.ep = 64;
    if (*c >= 'a' && *c <= 'h') { p.ep = (u8)((c[1] - '1') * 8 + (*c - 'a')); c += 2; } else if (*c) c++;
    if (*c) c++;
    p.hm = (u8)atoi(c);
    for (int t = 0; t < 6; t++) for (int col = 0; col < 2; col++) {
        u64 b = p.bb[t] & p.col[col];
        while (b) { p.key ^= zob_piece(t, col, CTZ(b)); b &= b - 1; }
    }
    if (p.ep < 64) p.key ^= zob_ep(p.ep);
    p.key ^= zob_castle(p.castle);
    if (p.stm) p.key ^= ZOB_STM;
    return true;
}
#endif
#endif
