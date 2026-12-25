// Rustduck's board primitives (engine e9f66702) for a graphics card: the same results, and the same order of
// generated moves, as its own code, in a form without tables. Compiled for the card and for the CPU, where
// port/primcheck.cpp compares every function with Rustduck's. Include ../chess.h first (bit helpers, attacks).
#pragma once
#ifndef __METAL_VERSION__
#include <utility>
#include <vector>
#endif
// Metal keeps constants of a program in an address space of their own; elsewhere this says nothing.
#ifdef __METAL_VERSION__
#define RG_K constant
#else
#define RG_K
#endif

// The larger functions, kept as calls on a card when RG_CALLS is set (smaller code, fewer registers).
#if defined(__CUDACC__) && defined(RG_CALLS)
#define RG_BIG __host__ __device__ __noinline__
#else
#define RG_BIG INL
#endif

#ifdef GPU_CUDA
#define INM __host__ __device__ inline
#else
#define INM inline
#endif

namespace rg {
RG_K constexpr int VAL[7] = {100, 320, 330, 500, 900, 20000, 0};
INL int piece_value(int k) {
    return k == 0 ? 100 : k == 1 ? 320 : k == 2 ? 330 : k == 3 ? 500 : k == 4 ? 900 : k == 5 ? 20000 : 0;
}

// Three bit planes hold kind + 1 of each square (0 empty), a fourth marks Black's pieces. 48 bytes.
struct alignas(16) BPos {
    u64 q0, q1, q2, blk, key;
    u8 stm, castle, ep, hm;  // rights WK=1 WQ=2 BK=4 BQ=8; ep square or 64
    u32 pad;
};
// Moves as Rustduck packs them: from | to<<6 | kind<<12 | 0x8000; kind 1-4 promotion N B R Q, 5 en passant, 6 castling.
INL int mfrom(u32 m) { return m & 63; }
INL int mto(u32 m) { return (m >> 6) & 63; }
INL int mkind(u32 m) { return (m >> 12) & 7; }
INL u16 mv_make(int f, int t, int kind) { return (u16)(0x8000 | f | (t << 6) | (kind << 12)); }
INL int promo_kind(u32 m) { int k = mkind(m); return k >= 1 && k <= 4 ? k : -1; }

INL u64 occ_of(const BPos& p) { return p.q0 | p.q1 | p.q2; }
INL u64 side_of(const BPos& p, int c) { return c ? p.blk : occ_of(p) & ~p.blk; }
INL u64 pawns(const BPos& p) { return p.q0 & ~(p.q1 | p.q2); }
INL u64 knights(const BPos& p) { return p.q1 & ~(p.q0 | p.q2); }
INL u64 bishops(const BPos& p) { return p.q0 & p.q1; }
INL u64 rooks(const BPos& p) { return p.q2 & ~(p.q0 | p.q1); }
INL u64 queens(const BPos& p) { return p.q0 & p.q2; }
INL u64 kings(const BPos& p) { return p.q1 & p.q2; }
INL u64 diag_sliders(const BPos& p) { return p.q0 & (p.q1 | p.q2); }
INL u64 ortho_sliders(const BPos& p) { return p.q2 & ~p.q1; }
INL u64 of_kind(const BPos& p, int k) {
    u32 c = (u32)k + 1;
    u64 r = c & 1 ? p.q0 : ~p.q0;
    r &= c & 2 ? p.q1 : ~p.q1;
    return r & (c & 4 ? p.q2 : ~p.q2);
}
INL int kind_at(const BPos& p, int sq) {  // -1 empty
#if defined(RG_TABLES)
    const uint3 h = sq & 32 ? uint3(as_type<uint2>(p.q0).y, as_type<uint2>(p.q1).y, as_type<uint2>(p.q2).y) : uint3(as_type<uint2>(p.q0).x, as_type<uint2>(p.q1).x, as_type<uint2>(p.q2).x);
    const uint3 b = h >> (sq & 31) & 1;
    return (int)(b.x | b.y << 1 | b.z << 2) - 1;
#endif
    return (int)(((u32)(p.q0 >> sq) & 1) | (((u32)(p.q1 >> sq) & 1) << 1) | (((u32)(p.q2 >> sq) & 1) << 2)) - 1;
}
INL int colour_at(const BPos& p, int sq) { return (int)bit_on(p.blk, sq); }
INL int king_of(const BPos& p, int c) { return CTZ(kings(p) & side_of(p, c)); }

// The n-th number (from 1) of Rustduck's key sequence; no table to fetch.
INL u64 zob(u32 n) {
#ifdef RG_TABLES
    return RG_ZOBS[n];
#endif
    u64 z = 0x9e3779b97f4a7c15ul * (u64)(n + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    return z ^ (z >> 31);
}
INL u64 zob_pc(int c, int k, int sq) { return zob((u32)((c * 6 + k) * 64 + sq + 1)); }
INL u64 zob_cas(int r) { return zob(768u + (u32)r + 1); }
INL u64 zob_file(int ep) { return zob(784u + (u32)(ep & 7) + 1); }
INL u64 zob_side() { return zob(793u); }

INL u64 full_hash(const BPos& p) {
    u64 key = 0;
    for (u64 b = occ_of(p); b; b &= b - 1) {
        int s = CTZ(b);
        key ^= zob_pc(colour_at(p, s), kind_at(p, s), s);
    }
    key ^= zob_cas(p.castle);
    if (p.ep < 64) key ^= zob_file(p.ep);
    if (p.stm) key ^= zob_side();
    return key;
}

// ---- lines ----
INL u64 file_line(int sq) { return FILE_A << (sq & 7); }
INL u64 rank_line(int sq) { return 0xFFul << (sq & 56); }
#ifdef RG_TABLES
INL u64 empty_bishop(int sq) { const ulong4 l = RG_LINES[sq]; return l.x | l.y; }
INL u64 empty_rook(int sq) { const ulong4 l = RG_LINES[sq]; return l.z | l.w; }
#else
INL u64 empty_bishop(int sq) { return diag_mask(sq) | anti_mask(sq); }
INL u64 empty_rook(int sq) { return (file_line(sq) | rank_line(sq)) & ~BIT(sq); }
#endif
// Squares strictly between a and b, which share a line.
INL u64 between(int a, int b) {
    int lo = a < b ? a : b, hi = a < b ? b : a;
#ifdef RG_TABLES
    const ulong4 l = RG_LINES[lo];
    const u64 line = (lo & 7) == (hi & 7) ? l.z : (lo >> 3) == (hi >> 3) ? l.w : (hi & 7) > (lo & 7) ? l.x : l.y;
#else
    u64 line = (lo & 7) == (hi & 7) ? file_line(lo) : (lo >> 3) == (hi >> 3) ? rank_line(lo)
             : (hi & 7) > (lo & 7) ? diag_mask(lo) : anti_mask(lo);
#endif
    return line & (BIT(hi) - 1) & ~((BIT(lo) << 1) - 1);
}

#ifdef RG_TABLES
// Of the pieces of `diag` and `ortho` the nearest on the four half-lines of `ray` (RG_RAYS: towards higher squares; the others are
// the same on the reversed board). Only additions and logic, and no line has to be reversed for it.
INL u64 nearest_up(ulong4 ray, u64 occ, u64 diag, u64 ortho) {
    ulong4 o = ray & occ;
    o &= 0 - o;
    return ((o.x | o.y) & diag) | ((o.z | o.w) & ortho);
}
#endif
// A slider's attacks: along diagonals, files and ranks or both. back: the reversed occupied squares, the same for all of a board.
#ifdef RG_TABLES
#define RG_REVERSED(occ) REV(occ)
INL ulong4 rays_four(ulong4 line, u64 occ, u64 twice) { const ulong4 o = line & occ; return (o ^ (o - twice)) & line; }
INL u64 slider_att(int sq, u64 occ, u64 back, bool diag, bool ortho) {
    const u64 s = BIT(sq), r = BIT(63 - sq), d = diag ? ~0ul : 0, o = ortho ? ~0ul : 0;
    const ulong4 a = rays_four(RG_LINES[sq], occ, s + s), b = rays_four(RG_LINES[63 - sq], back, r + r);
    return ((a.x | a.y) & d) | ((a.z | a.w) & o) | REV(((b.x | b.y) & d) | ((b.z | b.w) & o));
}
#else
#define RG_REVERSED(occ) 0
INL u64 slider_att(int sq, u64 occ, u64, bool diag, bool ortho) { return (diag ? bishop_att(sq, occ) : 0) | (ortho ? rook_att(sq, occ) : 0); }
#endif
// Whether `sq` is attacked by side `by` when the board's occupied squares are `occ` and by's pieces `mine`.
RG_BIG bool attacked_by(const BPos& p, int sq, int by, u64 mine, u64 occ) {
    if ((pawn_from(sq, by ^ 1) & pawns(p) & mine) | (knight_from(sq) & knights(p) & mine) | (king_from(sq) & kings(p) & mine)) return true;
    u64 d = diag_sliders(p) & mine, o = ortho_sliders(p) & mine;
#ifdef RG_TABLES
    return (nearest_up(RG_RAYS[sq], occ, d, o) | nearest_up(RG_RAYS[63 - sq], REV(occ), REV(d), REV(o))) != 0;
#endif
    if ((empty_bishop(sq) & d) && (bishop_att(sq, occ) & d)) return true;
    return (empty_rook(sq) & o) && (rook_att(sq, occ) & o);
}
INL bool in_check(const BPos& p) {
    return attacked_by(p, king_of(p, p.stm), p.stm ^ 1, side_of(p, p.stm ^ 1), occ_of(p));
}

// ---- make ----
INL void lift(BPos& p, int sq) { u64 k = ~BIT(sq); p.q0 &= k; p.q1 &= k; p.q2 &= k; p.blk &= k; }
INL void place(BPos& p, int c, int kind, int sq) {
#ifdef RG_TABLES
    const int with = kind + 1;
    const u64 b = BIT(sq);
    p.q0 |= with & 1 ? b : 0; p.q1 |= with & 2 ? b : 0; p.q2 |= with & 4 ? b : 0;
    p.blk |= c ? b : 0;
#else
    u64 code = (u64)(kind + 1);
    p.q0 |= (code & 1) << sq; p.q1 |= ((code >> 1) & 1) << sq; p.q2 |= ((code >> 2) & 1) << sq;
    p.blk |= (u64)c << sq;
#endif
}
// Whether `cap` may legally take, en passant, the pawn that has just arrived on `to`.
INL bool ep_capturable(const BPos& p, int to, int cap) {
    u64 pushed = BIT(to);
    u64 mine = side_of(p, cap), beside = (((pushed & ~FILE_A) >> 1) | ((pushed & ~FILE_H) << 1)) & pawns(p) & mine;
    if (!beside) return false;
    int k = king_of(p, cap), e = cap ^ 1;
    u64 enemy = side_of(p, e), target = cap == 0 ? pushed << 8 : pushed >> 8;
    if ((pawn_from(k, cap) & pawns(p) & enemy & ~pushed) | (knight_from(k) & knights(p) & enemy)) return false;
    for (; beside; beside &= beside - 1) {
        u64 occ = (occ_of(p) ^ (beside & (0 - beside)) ^ pushed) | target;
        if (!((bishop_att(k, occ) & diag_sliders(p) & enemy) | (rook_att(k, occ) & ortho_sliders(p) & enemy))) return true;
    }
    return false;
}
INL int rights_lost(int sq) { return sq == 0 ? 2 : sq == 4 ? 3 : sq == 7 ? 1 : sq == 56 ? 8 : sq == 60 ? 12 : sq == 63 ? 4 : 0; }
RG_BIG void make(const BPos& src, u32 m, BPos& d) {
    int us = src.stm, from = mfrom(m), to = mto(m), kind = mkind(m);
    int pc = kind_at(src, from), cap = kind == 5 ? PAWN : kind_at(src, to);
    int cap_sq = kind == 5 ? (us == 0 ? to - 8 : to + 8) : to;
    int placed = kind >= 1 && kind <= 4 ? kind : pc;
    d = src;
    u64 key = src.key ^ zob_side() ^ zob_pc(us, pc, from) ^ zob_pc(us, placed, to);
    if (cap >= 0) { lift(d, cap_sq); key ^= zob_pc(us ^ 1, cap, cap_sq); }
    lift(d, from);
    place(d, us, placed, to);
    if (kind == 6) {
        int rf = to > from ? to + 1 : to - 2, rt = to > from ? to - 1 : to + 1;
        lift(d, rf);
        place(d, us, ROOK, rt);
        key ^= zob_pc(us, ROOK, rf) ^ zob_pc(us, ROOK, rt);
    }
    d.hm = pc == PAWN || cap >= 0 ? 0 : src.hm + 1;
    if (src.ep < 64) key ^= zob_file(src.ep);
    d.ep = 64;
    if (pc == PAWN && (to - from == 16 || from - to == 16) && ep_capturable(d, to, us ^ 1)) {
        d.ep = (u8)((from + to) >> 1);
        key ^= zob_file(d.ep);
    }
    int castle = src.castle & ~(rights_lost(from) | rights_lost(to));
    if (castle != src.castle) key ^= zob_cas(src.castle) ^ zob_cas(castle);
    d.castle = (u8)castle;
    d.stm = (u8)(us ^ 1);
    d.key = key;
}
INL void make_null(const BPos& src, BPos& d) {
    d = src;
    d.key ^= zob_side();
    if (src.ep < 64) d.key ^= zob_file(src.ep);
    d.ep = 64;
    d.stm ^= 1;
    d.hm = src.hm + 1;
}

// ---- threat maps ----
struct Maps { u64 pawn, minor, rook, all; };
RG_BIG Maps threat_maps(const BPos& p, int by) {
    Maps m;
    u64 mine = side_of(p, by), occ = occ_of(p), b;
    m.pawn = pawn_att(pawns(p) & mine, by);
    m.minor = m.pawn | knight_att(knights(p) & mine);
#ifdef RG_TABLES  // one loop for 32 boards that have their sliders of different kinds
    const u64 back = RG_REVERSED(occ), dg = diag_sliders(p), ort = ortho_sliders(p);
    u64 by_kind[3] = {0, 0, 0};  // bishops, rooks, queens
    for (b = (dg | ort) & mine; b; b &= b - 1) {
        const int s = CTZ(b);
        const bool diag = bit_on(dg, s), ortho = bit_on(ort, s);
        const u64 att = slider_att(s, occ, back, diag, ortho);
        by_kind[0] |= !ortho ? att : 0; by_kind[1] |= !diag ? att : 0; by_kind[2] |= diag && ortho ? att : 0;
    }
    m.minor |= by_kind[0];
    m.rook = m.minor | by_kind[1];
    m.all = m.rook | by_kind[2] | king_att(kings(p) & mine);
#else
    for (b = bishops(p) & mine; b; b &= b - 1) m.minor |= bishop_att(CTZ(b), occ);
    m.rook = m.minor;
    for (b = rooks(p) & mine; b; b &= b - 1) m.rook |= rook_att(CTZ(b), occ);
    m.all = m.rook | king_att(kings(p) & mine);
    for (b = queens(p) & mine; b; b &= b - 1) { int s = CTZ(b); m.all |= bishop_att(s, occ) | rook_att(s, occ); }
#endif
    return m;
}

// ---- legal moves, in Rustduck's order ----
// Generation hands its moves to a sink, as sets of target squares; this one lists them.
struct ListSink {
    u16* out;
    int n;
    INM void from(int sq, u64 t) { for (; t; t &= t - 1) out[n++] = mv_make(sq, CTZ(t), 0); }
    INM void shift(u64 t, int delta, int kind) {
        for (; t; t &= t - 1) { int to = CTZ(t); out[n++] = mv_make(to - delta, to, kind); }
    }
    INM void promos(u64 t, int delta) {
        for (; t; t &= t - 1) {
            int to = CTZ(t);
            for (int k = 4; k >= 1; k--) out[n++] = mv_make(to - delta, to, k);
        }
    }
    INM void one(int f, int to, int kind) { out[n++] = mv_make(f, to, kind); }
};
INL u64 up(u64 b, int us, int white, int black) { return us == 0 ? b << white : b >> black; }

// enemy_att: every square the opponent attacks if known (used only when not in check), else 0.
template <class S>
INL void gen_to(const BPos& p, bool caps, u64 enemy_att, S& out) {
    int us = p.stm, e = us ^ 1;
    u64 occ = occ_of(p), them = side_of(p, e), own = occ & ~them, empty = ~occ;
    int k = king_of(p, us);
    u64 king_bit = BIT(k);
    // checks and pins
    int checks = 0;
    u64 evasion = ~0ul, pinned = 0;
    u64 leapers = ((pawn_from(k, us) & pawns(p)) | (knight_from(k) & knights(p)) | (king_from(k) & kings(p))) & them;
    for (; leapers; leapers &= leapers - 1) { checks++; evasion = checks == 1 ? leapers & (0 - leapers) : 0; }
    u64 snipers = ((empty_bishop(k) & diag_sliders(p)) | (empty_rook(k) & ortho_sliders(p))) & them;
    u64 pinners = 0;
    for (; snipers; snipers &= snipers - 1) {
        int s = CTZ(snipers);
        u64 line = between(k, s), b = line & occ;
        if (!b) { checks++; evasion = checks == 1 ? line | BIT(s) | king_bit : 0; }
        else if (!(b & (b - 1)) && (b & own)) { pinned |= b; pinners |= BIT(s); }
    }
    if (checks) enemy_att = 0;
    // the squares a pinned piece may still reach
#define RG_ALLOWED(result, sq)                                                         \
    u64 result = evasion;                                                              \
    if (pinned & BIT(sq))                                                              \
        for (u64 q_ = pinners; q_; q_ &= q_ - 1) {                                     \
            int s_ = CTZ(q_);                                                          \
            u64 line_ = between(k, s_);                                                \
            if (line_ & BIT(sq)) { result &= line_ | BIT(s_) | king_bit; break; }      \
        }
    u64 target = caps ? them : ~own;
    u64 pw = pawns(p) & own;
    int fwd = us == 0 ? 8 : -8, west = us == 0 ? 7 : -9, east = us == 0 ? 9 : -7;
    u64 promo_rank = us == 0 ? 0xFFul << 48 : 0xFFul << 8, third = us == 0 ? 0xFFul << 16 : 0xFFul << 40;
    if (checks < 2) {
        u64 free = pw & ~pinned, normal = free & ~promo_rank, promo = free & promo_rank;
        if (!caps) {
            u64 single = up(normal, us, 8, 8) & empty;
            out.shift(single & evasion, fwd, 0);
            out.shift(up(single & third, us, 8, 8) & empty & evasion, 2 * fwd, 0);
        }
        out.shift(up(normal & ~FILE_A, us, 7, 9) & them & evasion, west, 0);
        out.shift(up(normal & ~FILE_H, us, 9, 7) & them & evasion, east, 0);
        if (promo) {
            u64 push = up(promo, us, 8, 8) & empty & evasion;
            if (caps) out.shift(push, fwd, 4);
            else out.promos(push, fwd);
            out.promos(up(promo & ~FILE_A, us, 7, 9) & them & evasion, west);
            out.promos(up(promo & ~FILE_H, us, 9, 7) & them & evasion, east);
        }
        for (u64 pp = pw & pinned; pp; pp &= pp - 1) {
            int sq = CTZ(pp);
            u64 bit = BIT(sq), one = up(bit, us, 8, 8) & empty;
            RG_ALLOWED(allowed, sq)
            bool is_promo = bit & promo_rank;
            u64 w = up(bit & ~FILE_A, us, 7, 9) & them & allowed, ea = up(bit & ~FILE_H, us, 9, 7) & them & allowed;
            if (is_promo) {
                if (caps) out.shift(one & allowed, fwd, 4);
                else out.promos(one & allowed, fwd);
                out.promos(w, west);
                out.promos(ea, east);
            } else {
                if (!caps) {
                    out.shift(one & allowed, fwd, 0);
                    out.shift(up(one & third, us, 8, 8) & empty & allowed, 2 * fwd, 0);
                }
                out.shift(w, west, 0);
                out.shift(ea, east, 0);
            }
        }
    }
    if (p.ep < 64)
        for (u64 from = pawn_from(p.ep, e) & pw; from; from &= from - 1) {
            int sq = CTZ(from), cap = us == 0 ? p.ep - 8 : p.ep + 8;
            u64 occ2 = (occ & ~BIT(sq) & ~BIT(cap)) | BIT(p.ep);
            if (!attacked_by(p, k, e, them & ~BIT(cap), occ2)) out.one(sq, p.ep, 5);
        }
    if (checks < 2) {
#ifdef RG_TABLES  // knights, then sliders, in one loop, for the same reason
        const u64 dg = diag_sliders(p) & own, ort = ortho_sliders(p) & own, back = RG_REVERSED(occ);
        for (u64 n = knights(p) & own & ~pinned, b = dg | ort; n | b;) {
            const bool leaps = n != 0;
            const int sq = CTZ(leaps ? n : b);
            if (leaps) n &= n - 1; else b &= b - 1;
            const u64 att = leaps ? knight_from(sq) : slider_att(sq, occ, back, bit_on(dg, sq), bit_on(ort, sq));
            RG_ALLOWED(allowed, sq)
            out.from(sq, att & target & allowed);
        }
#else
        for (u64 b = knights(p) & own & ~pinned; b; b &= b - 1) {
            int sq = CTZ(b);
            out.from(sq, knight_from(sq) & target & evasion);
        }
        u64 dg = diag_sliders(p) & own, ort = ortho_sliders(p) & own;
        for (u64 b = dg | ort; b; b &= b - 1) {
            int sq = CTZ(b);
            u64 att = 0;
            if (dg & BIT(sq)) att |= bishop_att(sq, occ);
            if (ort & BIT(sq)) att |= rook_att(sq, occ);
            RG_ALLOWED(allowed, sq)
            out.from(sq, att & target & allowed);
        }
#endif
    }
#undef RG_ALLOWED
    u64 lifted = occ & ~king_bit, safe = king_from(k) & target;
    if (enemy_att) safe &= ~enemy_att;
    else
        for (u64 t = safe; t; t &= t - 1)
            if (attacked_by(p, CTZ(t), e, them, lifted)) safe &= ~(t & (0 - t));
    out.from(k, safe);
    if (!caps && !checks) {
        int base = us == 0 ? 0 : 56, kr = us == 0 ? 1 : 4;
        if ((p.castle & (kr * 3)) && k == base + 4) {
            u64 rk = rooks(p) & own;
            for (int side = 0; side < 2; side++) {
                int right = kr << side, corner = side ? base : base + 7, a = side ? base + 3 : base + 5, b = side ? base + 2 : base + 6;
                u64 gap = (side ? 0x0Eul : 0x60ul) << base;
                if (!(p.castle & right) || !(rk & BIT(corner)) || (occ & gap)) continue;
                bool bad = enemy_att ? bit_on(enemy_att, a) | bit_on(enemy_att, b)
                                     : attacked_by(p, a, e, them, lifted) || attacked_by(p, b, e, them, lifted);
                if (!bad) out.one(k, b, 6);
            }
        }
    }
}
RG_BIG int gen(const BPos& p, bool caps, u64 enemy_att, u16* out) {
    ListSink s;
    s.out = out; s.n = 0;
    gen_to(p, caps, enemy_att, s);
    return s.n;
}

// ---- exchange evaluation ----
// Of several like sliders reaching t, Rustduck takes the first in a fixed order of directions.
INL int ray_order(int t, int s) {
    int df = (s & 7) - (t & 7), dr = (s >> 3) - (t >> 3);
    if (df && dr) return dr > 0 ? (df > 0 ? 0 : 2) : (df > 0 ? 1 : 3);
    return df > 0 ? 4 : df < 0 ? 5 : dr > 0 ? 6 : 7;
}
INL u64 least_valuable(const BPos& p, u64 mine, int t, int& value) {
    u64 c = mine & pawns(p);
    int k = 0;
    if (!c) { c = mine & knights(p); k = 1; }
    if (!c) { c = mine & bishops(p); k = 2; }
    if (!c) { c = mine & rooks(p); k = 3; }
    if (!c) { c = mine & queens(p); k = 4; }
    if (!c) { c = mine; k = 5; }
    value = piece_value(k);
    u64 bit = c & (0 - c);
    if (c != bit && k >= 2 && k <= 4) {
        int best = 8;
        for (u64 b = c; b; b &= b - 1) {
            int o = ray_order(t, CTZ(b));
            if (o < best) { best = o; bit = b & (0 - b); }
        }
    }
    return bit;
}
struct Swap {
    u64 occ, attackers, diag, ortho;
#ifdef RG_TABLES
    u64 diag_r, ortho_r;  // on the reversed board
#endif
    int t, value, first;
};
INL u64 swap_sliders(const Swap& s) {  // that reach the square now
#ifdef RG_TABLES
    return nearest_up(RG_RAYS[s.t], s.occ, s.diag, s.ortho) | REV(nearest_up(RG_RAYS[63 - s.t], REV(s.occ), s.diag_r, s.ortho_r));
#else
    return (bishop_att(s.t, s.occ) & s.diag) | (rook_att(s.t, s.occ) & s.ortho);
#endif
}
INL void swap_start(const BPos& p, u32 m, Swap& s) {
    int from = mfrom(m), to = mto(m), kind = mkind(m), us = p.stm;
    int pc = kind_at(p, from), cap = kind == 5 ? PAWN : kind_at(p, to), pk = promo_kind(m);
    s.occ = occ_of(p);
    if (kind == 5) s.occ &= ~BIT(us == 0 ? to - 8 : to + 8);
    s.occ = (s.occ & ~BIT(from)) | BIT(to);
    s.t = to;
    s.first = (cap >= 0 ? piece_value(cap) : 0) + (pk >= 0 ? piece_value(pk) - 100 : 0);
    s.value = piece_value(pk >= 0 ? pk : pc);
}
INL void swap_attackers(const BPos& p, Swap& s) {
    u64 white = ~p.blk;
    s.diag = diag_sliders(p);
    s.ortho = ortho_sliders(p);
#ifdef RG_TABLES
    s.diag_r = REV(s.diag); s.ortho_r = REV(s.ortho);
#endif
    s.attackers = (pawn_from(s.t, 1) & pawns(p) & white) | (pawn_from(s.t, 0) & pawns(p) & p.blk) | (knight_from(s.t) & knights(p)) |
                  (king_from(s.t) & kings(p)) | swap_sliders(s);
}
INL void swap_next(const BPos& p, Swap& s, u64 mine) {
    s.occ &= ~least_valuable(p, mine, s.t, s.value);
    s.attackers |= swap_sliders(s);
}
RG_BIG int see(const BPos& p, u32 m) {
    if (mkind(m) == 6) return 0;
    Swap s;
    swap_start(p, m, s);
    swap_attackers(p, s);
    // What the side that just captured is sure of, kept as a window: no more than `best`, no less than `sure`, both from
    // its view, which flips with every capture. Either side may stop; the size is exact, not only the sign.
    int gain = s.first, best = gain, sure = -2147483647, side = p.stm ^ 1;
    bool flipped = false;
    for (;;) {
        s.attackers &= s.occ;
        const u64 mine = s.attackers & (side ? p.blk : ~p.blk);
        if (!mine) break;
        gain = s.value - gain;
        if (gain <= -best) break;  // wins no more than an earlier choice already gives
        const int was = best;
        best = gain < -sure ? gain : -sure;
        sure = -was;
        flipped = !flipped;
        swap_next(p, s, mine);
        side ^= 1;
    }
    return flipped ? -best : best;
}
RG_BIG bool see_ge(const BPos& p, u32 m, int thr) {
    if (mkind(m) == 6) return 0 >= thr;
    Swap s;
    swap_start(p, m, s);
    int gain = s.first;
    if (gain < thr) return false;
    if (gain - s.value >= thr) return true;
    bool ge = false;
    int bound = -thr, side = p.stm ^ 1;
    swap_attackers(p, s);
    for (int i = 1; i < 32; i++) {
        s.attackers &= s.occ;
        u64 mine = s.attackers & (side ? p.blk : ~p.blk);
        if (!mine) return !ge;
        gain = s.value - gain;
        if (ge) { if (gain < bound) return false; }
        else if (gain <= bound) return true;
        ge = !ge;
        bound = -bound;
        swap_next(p, s, mine);
        side ^= 1;
    }
    return !ge;
}

// ---- does a legal move give check ----
struct CheckInfo { u64 b_att, r_att, discoverers; int k; };
RG_BIG CheckInfo check_info(const BPos& p) {
    CheckInfo c;
    int us = p.stm;
    u64 occ = occ_of(p), own = side_of(p, us);
    c.k = king_of(p, us ^ 1);
    c.b_att = bishop_att(c.k, occ);
    c.r_att = rook_att(c.k, occ);
    c.discoverers = 0;
    for (u64 s = ((empty_bishop(c.k) & diag_sliders(p)) | (empty_rook(c.k) & ortho_sliders(p))) & own; s; s &= s - 1) {
        u64 b = between(c.k, CTZ(s)) & occ;
        if (b && !(b & (b - 1)) && (b & own)) c.discoverers |= b;
    }
    return c;
}
RG_BIG bool gives_check(const BPos& p, const CheckInfo& c, u32 m) {
    int us = p.stm, from = mfrom(m), to = mto(m), kind = mkind(m);
    u64 own = side_of(p, us), fb = BIT(from), tb = BIT(to);
    int pc = kind_at(p, from);
    if (kind == 0) {
        u64 squares = pc == PAWN ? pawn_from(c.k, us ^ 1) : pc == KNIGHT ? knight_from(c.k) : pc == KING ? 0
                    : (pc != ROOK ? c.b_att : 0) | (pc != BISHOP ? c.r_att : 0);
        if (squares & tb) return true;
        if (!(c.discoverers & fb)) return false;
    }
    // rare: look at the position after the move
    u64 occ = (occ_of(p) & ~fb) | tb, d = diag_sliders(p) & own & ~fb, o = ortho_sliders(p) & own & ~fb;
    if (kind == 6) {
        int rf = to > from ? to + 1 : to - 2, rt = to > from ? to - 1 : to + 1;
        occ = (occ & ~BIT(rf)) | BIT(rt);
        o = (o & ~BIT(rf)) | BIT(rt);
    } else if (kind == 5) {
        if (pawn_from(c.k, us ^ 1) & tb) return true;
        occ &= ~BIT(us == 0 ? to - 8 : to + 8);
    } else if (kind) {
        if (kind == KNIGHT) { if (knight_from(c.k) & tb) return true; }
        else { if (kind != ROOK) d |= tb; if (kind != BISHOP) o |= tb; }
    }
    return (bishop_att(c.k, occ) & d) || (rook_att(c.k, occ) & o);
}

// ---- draws ----
INL bool insufficient(const BPos& p) {
    if (POPC(occ_of(p)) > 6) return false;
    if (pawns(p) | rooks(p) | queens(p)) return false;
    u64 n = knights(p), b = bishops(p), light = 0x55AA55AA55AA55AAul;
    if (POPC(n | b) <= 1) return true;
    if (!n) return !(b & light) || !(b & ~light);
    return !b && POPC(n) == 2 && (!(n & p.blk) || !(n & ~p.blk));
}

// Upcoming repetition: the reversible moves by the change they make to the key, in a two-choice hash table.
struct Cycle { u64 delta; u32 move, pad; };  // move: piece<<12 | low square<<6 | high square; 0 empty
RG_K constexpr int CYCLE_BITS = 13;
struct CycleTable { const DEV Cycle* slot; u64 mul_a, mul_b; const DEV u32* filter; };  // filter: a bit for each delta's top 16
#ifdef __CUDA_ARCH__
#define RG_SHARED(p) __ldg(p)  // shared by all lanes, read only: through the processor's cache
#else
#define RG_SHARED(p) (*(p))
#endif
INL u32 cycle_filtered(const RG_K CycleTable& t, u64 delta) {  // 0: surely not in the table
    const u32 top = (u32)(delta >> 48);
    return (RG_SHARED(t.filter + (top >> 5)) >> (top & 31)) & 1;
}
INL u32 cycle_lookup(const RG_K CycleTable& t, u64 delta) {
    const Cycle a = t.slot[(delta * t.mul_a) >> (64 - CYCLE_BITS)];
    if (a.delta == delta && a.move) return a.move;
    const Cycle b = t.slot[(delta * t.mul_b) >> (64 - CYCLE_BITS)];
    return b.delta == delta ? b.move : 0;
}
// Whether reversible move `m` of the table is playable for the side to move, other than as `except`.
INL bool cycle_playable(const BPos& p, u32 m, u32 except) {
    int pc = (int)(m >> 12), lo = (m >> 6) & 63, hi = m & 63, c = pc / 6, kind = pc % 6;
    if (c != p.stm) return false;
    u64 own = of_kind(p, kind) & side_of(p, c), occ = occ_of(p);
    int from, to;
    if ((own & BIT(lo)) && !(occ & BIT(hi))) from = lo, to = hi;
    else if ((own & BIT(hi)) && !(occ & BIT(lo))) from = hi, to = lo;
    else return false;
    if (kind >= BISHOP && kind <= QUEEN && (between(from, to) & occ)) return false;
    return !(except && mfrom(except) == from && mto(except) == to);
}

#ifndef __METAL_VERSION__  // the host's
static inline std::vector<u32> cycle_filter(const std::vector<Cycle>& table) {
    std::vector<u32> bits(2048, 0);
    for (const Cycle& c : table) if (c.move) bits[c.delta >> 53] |= 1u << ((c.delta >> 48) & 31);
    return bits;
}
// The host builds the table (any placement gives the same answers).
static inline std::vector<Cycle> build_cycles(u64& mul_a, u64& mul_b) {
    std::vector<Cycle> items;
    for (int c = 0; c < 2; c++)
        for (int k = KNIGHT; k <= KING; k++)
            for (int lo = 0; lo < 64; lo++) {
                u64 t = k == KNIGHT ? knight_att(BIT(lo)) : k == KING ? king_att(BIT(lo))
                      : (k != ROOK ? empty_bishop(lo) : 0) | (k != BISHOP ? empty_rook(lo) : 0);
                t &= ~((BIT(lo) << 1) - 1);
                if (lo == 63) t = 0;
                for (; t; t &= t - 1) {
                    int hi = CTZ(t);
                    items.push_back({zob_pc(c, k, lo) ^ zob_pc(c, k, hi) ^ zob_side(), (u32)(((c * 6 + k) << 12) | (lo << 6) | hi), 0});
                }
            }
    u64 seed = 1;
    for (;;) {
        mul_a = mix64(seed++) | 1;
        mul_b = mix64(seed++) | 1;
        std::vector<Cycle> table((size_t)1 << CYCLE_BITS, Cycle{0, 0, 0});
        bool ok = true;
        for (Cycle cur : items) {
            size_t pos = (cur.delta * mul_a) >> (64 - CYCLE_BITS);
            int kicks = 0;
            for (; kicks < 1000; kicks++) {
                std::swap(table[pos], cur);
                if (!cur.move) break;
                size_t a = (cur.delta * mul_a) >> (64 - CYCLE_BITS), b = (cur.delta * mul_b) >> (64 - CYCLE_BITS);
                pos = a == pos ? b : a;
            }
            if (kicks == 1000) { ok = false; break; }
        }
        if (ok) return table;
    }
}
#endif
}  // namespace rg
