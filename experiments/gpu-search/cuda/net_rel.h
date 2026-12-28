// A test, not the kernel of a net: what relation inputs would cost (THREATS.md). Built with -DNW_REL=1 (only finds the changed relations and their row numbers), 256 or 512 (also adds
// that many columns of their rows). The rows come from the file named by REL_ROWS (engine: scripts/netref_faults.py rows; values divisible by 4, as sums are kept in quarters here). What was
// added is ANDed with a mask set at the start of the run: 0, and all scores stay those of the net without relations; REL_MASK=1, and they are those of the net with them (port/netpoints.cpp).
#pragma once
namespace nf {
constexpr u32 REL_PAIRS = 768, REL_NUMBERS = 512, REL_MOST = 256;  // places in the net's list that are free until the first small layer; at most 88 pairs a position were ever seen
struct Rel { const unsigned short* pair; const u8* rows; u32 mask; };

static Rel make_rel() {
    std::vector<unsigned short> pair(7 * 4096, 0xffff);
    for (int side = 0; side < 2; side++)  // the other side's pawns are kind 6 and counted from 0 again
        for (int k = 0, n = 0; k < 6; k++)
            for (int a = 0; a < 64; a++) {
                const u64 b = BIT(a);
                const bool pawn = k == 0;
                const u64 to = pawn ? (a < 8 || a > 55 ? 0 : pawn_att(b, side)) : k == 1 ? knight_att(b) : k == 5 ? king_att(b) : (k != 3 ? bishop_att(a, 0) : 0) | (k != 2 ? rook_att(a, 0) : 0);
                for (int v = 0; v < 64; v++) if (to >> v & 1) { if (!side || pawn) pair[(side ? 6 : k) * 4096 + a * 64 + v] = (unsigned short)n; n++; }
            }
    const size_t columns = NW_REL == 1 ? 0 : NW_REL, bytes = 75040 * columns;
    std::vector<u8> rows(bytes), file(16 + bytes);
    if (columns) {
        FILE* f = fopen(getenv("REL_ROWS") ? getenv("REL_ROWS") : "", "rb");
        if (!f || fread(file.data(), 1, file.size(), f) != file.size() || file[6] + 256u * file[7] != columns) { fprintf(stderr, "REL_ROWS: not rows of %zu columns\n", columns); exit(1); }
        fclose(f);
        for (size_t r = 0; r < 75040; r++) for (u32 t = 0; t < 32; t++) for (u32 half = 0; half < 2; half++) for (u32 k = 0; k < columns / 64; k++) {  // a thread's pairs, four or eight, in the order of net_cheap.h
            const int v = (signed char)file[16 + r * columns + half * columns / 2 + t * (columns / 64) + k], w = (int)(half * columns / 128 + k / 2);
            if (v % 4) { fprintf(stderr, "REL_ROWS: values must be divisible by 4\n"); exit(1); }
            rows[r * columns + t * (columns / 32) + w / 2 * 4 + w % 2 + 2 * (k % 2)] = (u8)(v / 4);
        }
    }
    const u32 mask = getenv("REL_MASK") && atoi(getenv("REL_MASK")) ? ~0u : 0u;
    auto up = [](const void* d, size_t n) { void* p = gpu_alloc(n); gpu_up(p, d, n); return p; };
    fprintf(stderr, "relations: %zu columns, mask %x\n", columns, mask);
    return Rel{(const unsigned short*)up(pair.data(), pair.size() * 2), columns ? (const u8*)up(rows.data(), bytes) : nullptr, mask};
}
__device__ inline u32 rel_code(const Planes& p, int s) {  // kind, and 8 for Black
    return ((u32)(p.q0 >> s) & 1) + 2 * ((u32)(p.q1 >> s) & 1) + 4 * ((u32)(p.q2 >> s) & 1) - 1 + 8 * ((u32)(p.blk >> s) & 1);
}
__device__ inline u64 rel_reach(u32 code, int s, u64 occ) {
    const u32 k = code & 7;
    u64 r = 0;
    if (k == 2 || k == 4) r = bishop_att(s, occ);
    if (k == 3 || k == 4) r |= rook_att(s, occ);
    if (k == 1) r = knight_att(BIT(s));
    if (k == 5) r = king_att(BIT(s));
    if (k == 0) r = pawn_att(BIT(s), (int)(code >> 3));
    return r;
}
__device__ inline int rel_nth(u64 x, int n) {  // the square of set bit n, which must be there (w_nth of port/rd_warp.h)
    u32 w = (u32)x;
    int at = 0, c = __popc(w);
    if (n >= c) { n -= c; at = 32; w = (u32)(x >> 32); }
    for (int s = 16; s; s >>= 1) { c = __popc(w & ((1u << s) - 1)); if (n >= c) { n -= c; at += s; w >>= s; } }
    return at;
}
// The relations that `from` has and `pos` lacks and the reverse, a thread a piece, into list[REL_PAIRS...]: attacker's square, victim's, their codes (4 bits each), 1 << 20 if it is gone.
__device__ inline u32 rel_find(const Planes& pos, const Planes& from, u32* list, u32 lane) {
    const u64 occ = pos.q0 | pos.q1 | pos.q2, was = from.q0 | from.q1 | from.q2, d = changed(pos, from), all = occ | was;
    const int n = POPC(all);
    u32 total = 0;
    for (int first = 0; first < n; first += 32) {  // a second time only if squares left and pieces are more than 32
        const int t = first + (int)lane;
        int s = 0;
        u64 gone = 0, came = 0;
        if (t < n) {
            s = rel_nth(all, t);
            if (was >> s & 1) gone = rel_reach(rel_code(from, s), s, was) & was & ~(from.q1 & from.q2);
            if (occ >> s & 1) came = rel_reach(rel_code(pos, s), s, occ) & occ & ~(pos.q1 & pos.q2);
            const u64 stays = d >> s & 1 ? 0 : gone & came & ~d;
            gone ^= stays; came ^= stays;
        }
        const u32 mine = POPC(gone) + POPC(came);
        u32 at = mine;
        for (int o = 1; o < 32; o <<= 1) { const u32 y = __shfl_up_sync(NF_ALL, at, o); if (lane >= (u32)o) at += y; }
        const u32 found = __shfl_sync(NF_ALL, at, 31);
        at += total - mine;
        total += found;
        while (gone | came) {
            const bool off = gone != 0;
            u64& b = off ? gone : came;
            const Planes& p = off ? from : pos;
            const int v = CTZ(b);
            b &= b - 1;
            if (at < REL_MOST) list[REL_PAIRS + at] = (u32)s | (u32)v << 6 | rel_code(p, s) << 12 | rel_code(p, v) << 16 | (off ? 1u << 20 : 0u);
            at++;
        }
    }
    __syncwarp();
    return min(total, REL_MOST);
}
// Adds them for side q to the thread's values of the first round of neurons.
__device__ inline void rel_add(u32 (&a)[8], const Rel& rel, u32* list, u32 total, u32 q, u32 flip, u32 lane) {
    for (u32 i = lane; i < total; i += 32) {  // the row of each, a thread a pair
        const u32 p = list[REL_PAIRS + i], ca = (p >> 15 & 1) ^ q, ka = p >> 12 & 7, cv = (p >> 19 & 1) ^ q, kv = p >> 16 & 7;
        const u32 n = __ldg(rel.pair + ((ca && !ka ? 6 : ka) * 4096 + ((p & 63) ^ flip) * 64 + ((p >> 6 & 63) ^ flip)));
        list[REL_NUMBERS + i] = (ca * 3752 + n) * 10 + cv * 5 + kv | (p >> 20) << 31;
    }
    __syncwarp();
#if NW_REL == 1
    u32 x = 0;
    for (u32 i = lane; i < total; i += 32) x += list[REL_NUMBERS + i];
    a[0] += x & rel.mask;
#else
    constexpr int W = NW_REL / 64;  // a thread's words, two values each
    u32 e[W], off = 0;
    for (int w = 0; w < W; w++) e[w] = 0;
    for (u32 i = 0; i < total; i += 4) {  // four rows a wait
        u32 x[4][W / 2];
        for (u32 j = 0; j < 4; j++) {
            const u32 r = list[REL_NUMBERS + (i + j < total ? i + j : i)];
#if NW_REL == 512
            const int4 y = __ldg((const int4*)(rel.rows + (size_t)(r & 0x7fffffff) * 512) + lane);
            x[j][0] = y.x; x[j][1] = y.y; x[j][2] = y.z; x[j][3] = y.w;
#else
            const unsigned long long y = __ldg((const unsigned long long*)(rel.rows + (size_t)(r & 0x7fffffff) * 256) + lane);
            x[j][0] = (u32)y; x[j][1] = (u32)(y >> 32);
#endif
            const u32 turn = r >> 31 ? 0x7f7f7f7fu : 0x80808080u, take = i + j < total ? ~0u : 0u;
            off += (r >> 31 ? 127 : 128) & take;
            for (int k = 0; k < W / 2; k++) x[j][k] = (x[j][k] ^ turn) & take;
        }
        for (int k = 0; k < W / 2; k++) for (int j = 0; j < 4; j++) { e[2 * k] += x[j][k] & 0x00ff00ffu; e[2 * k + 1] += x[j][k] >> 8 & 0x00ff00ffu; }
    }
    for (int w = 0; w < W; w++) {
        const u32 v = sub16(e[w], off * 0x10001u);
        const int to = W == 8 ? w : w + (w & 2);  // 256 columns: words 0, 1 and their partners 4, 5
        a[to] = add16(a[to], v & rel.mask);
    }
#endif
}
}  // namespace nf
