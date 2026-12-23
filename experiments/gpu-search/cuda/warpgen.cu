// Prototype for a warp per game: the move-generation step of rd_lane.h (threats, legal moves in Rustduck's order,
// quiets apart, captures with their exchange value into good and bad) done by the 32 threads of a warp for one
// position, against today's form, a thread a position. Same lists or it says so.
//   nvcc -arch=sm_61 -std=c++17 -O3 -DNETW=0 cuda/warpgen.cu -o bin/warpgen;  bin/warpgen starts.bin [positions]
#define GPU_CUDA 1
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "../chess.h"
#include "../search.h"
#include "../selfplay.h"
#include "../port/rd_board.h"
using namespace rg;

struct Item { BPos p; u32 caps, tt; u32 pad[2]; };
struct Lists { u16 mv[256]; int sc[256]; int n, nu, ng, nb; };

// ---- a thread a position: PH_GEN as rd_lane.h has it, without the capture-history term ----
INL void serial_gen(const Item& it, Lists& out, u16* buf) {
    const BPos cur = it.p;
    const bool caps = it.caps;
    const int us = cur.stm;
    u64 known = 0, lost_minor = 0, lost_rook = 0, lost_queen = 0, them = side_of(cur, us ^ 1);
    if (caps) {
        u64 guarded = pawn_att(pawns(cur) & them, us ^ 1) & them;
        lost_minor = guarded & pawns(cur);
        lost_rook = guarded & (pawns(cur) | knights(cur) | bishops(cur));
        lost_queen = lost_rook | (guarded & rooks(cur));
    } else known = threat_maps(cur, us ^ 1).all;
    const int n = gen(cur, caps, known, buf);
    int nu = 0, ng = 0, nb = 0;
    for (int i = 0; i < n; i++) {
        u32 m = buf[i];
        int kind = mkind(m);
        if (m == it.tt) { buf[i] = 0; continue; }
        if (!(((them >> mto(m)) & 1) || kind == 4 || kind == 5)) { out.mv[nu++] = (u16)m; buf[i] = 0; }
    }
    for (int i = 0; i < n; i++) {
        u32 m = buf[i];
        if (!m) continue;
        int mover = kind_at(cur, mfrom(m)), to = mto(m);
        if (caps) {
            u64 lost = mover == KNIGHT || mover == BISHOP ? lost_minor : mover == ROOK ? lost_rook : mover == QUEEN ? lost_queen : 0;
            if ((lost >> to) & 1) continue;
        }
        int s = see(cur, m);
        if (caps && s < 0) continue;
        int vk = mkind(m) == 5 ? PAWN : kind_at(cur, to);
        int victim = vk >= 0 ? piece_value(vk) : 0, attacker = piece_value(mover);
        int score = s >= 0 ? (victim * 16 + s) * 1024 - (attacker < 1023 ? attacker : 1023) : s * 16 + victim - attacker;
        int at = s >= 0 ? nu + ng++ : n - 1 - nb++;
        out.sc[at] = score; out.mv[at] = (u16)m;
    }
    out.n = n; out.nu = nu; out.ng = ng; out.nb = nb;
}
__global__ void serial_k(const Item* items, Lists* out, u32 count) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u16 buf[256];
    serial_gen(items[i], out[i], buf);
}

// ---- a warp a position ----
#define WALL 0xffffffffu
__device__ inline u32 w_or(u32 v) { for (int o = 16; o; o >>= 1) v |= __shfl_xor_sync(WALL, v, o); return v; }
__device__ inline u64 w_or64(u64 v) { return (u64)w_or((u32)(v >> 32)) << 32 | w_or((u32)v); }
__device__ inline int w_scan(int v, int lane, int& total) {  // sum of the threads before this one
    int s = v;
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(WALL, s, o); if (lane >= o) s += y; }
    total = __shfl_sync(WALL, s, 31);
    return s - v;
}
// The square of the n-th set bit (from 0), 64 if there are not so many.
__device__ inline int nth_bit(u64 b, int n) {
    int at = 0, c = __popc((u32)b);
    u32 w = (u32)b;
    if (n >= c) { n -= c; at = 32; w = (u32)(b >> 32); if (n >= (int)__popc(w)) return 64; }
    for (int s = 16; s; s >>= 1) {
        c = __popc(w & ((1u << s) - 1));
        if (n >= c) { n -= c; at += s; w >>= s; }
    }
    return at;
}
struct Shared { u64 set[32]; u32 how[32]; int first[33]; };
// how: from square (0-63), or 64 + (delta + 16) for pawn sets; bit 8: castling
__device__ inline int find_source(const Shared* sh, int i) {
    int s = 0;
    for (int o = 16; o; o >>= 1) if (sh->first[s + o] <= i) s += o;
    return s;
}
// Returns false for the rare positions left to the serial form (promotions, pinned pawns, en passant, double check).
__device__ inline bool warp_gen(const Item* it, Lists* out, Shared* sh, u32 lane) {
    // every thread the same 48 bytes: one 32-byte and one 16-byte transaction
    const int4 a = *(const int4*)&it->p.q0, b = *(const int4*)&it->p.q2;
    const int4 st = *(const int4*)&it->p.key;
    BPos p;
    p.q0 = (u64)(u32)a.y << 32 | (u32)a.x; p.q1 = (u64)(u32)a.w << 32 | (u32)a.z;
    p.q2 = (u64)(u32)b.y << 32 | (u32)b.x; p.blk = (u64)(u32)b.w << 32 | (u32)b.z;
    p.stm = st.z & 255; p.castle = (st.z >> 8) & 255; p.ep = (st.z >> 16) & 255; p.hm = (st.z >> 24) & 255; p.key = 0; p.pad = 0;
    const int2 kind_of_call = *(const int2*)&it->caps;
    const bool caps = kind_of_call.x;
    const u32 tt = kind_of_call.y;
    const int us = p.stm, e = us ^ 1, l = (int)lane;
    const u64 occ = occ_of(p), them = side_of(p, e), own = occ & ~them, empty = ~occ;
    const int k = king_of(p, us);
    const u64 king_bit = BIT(k), pw = pawns(p) & own;
    const u64 promo_rank = us == 0 ? 0xFFull << 48 : 0xFFull << 8, third = us == 0 ? 0xFFull << 16 : 0xFFull << 40;
    if (p.ep < 64 || (pw & promo_rank)) return false;
    // checks and pins: a thread a sniper
    const u64 leapers = ((pawn_att(king_bit, us) & pawns(p)) | (knight_att(king_bit) & knights(p))) & them;
    const u64 snipers = ((empty_bishop(k) & diag_sliders(p)) | (empty_rook(k) & ortho_sliders(p))) & them;
    u64 pin = 0, line = 0;
    bool gives = false;
    int s = nth_bit(snipers, l);
    if (s < 64) {
        line = between(k, s);
        const u64 mid = line & occ;
        line |= BIT(s);
        if (!mid) gives = true;
        else if (!(mid & (mid - 1)) && (mid & own)) pin = mid;
    }
    const u32 checkers = __ballot_sync(WALL, gives);
    const int checks = POPC(leapers) + __popc(checkers);
    if (checks > 1) return false;
    u64 evasion = ~0ull;
    if (checkers) {
        const int t = __ffs(checkers) - 1;
        evasion = ((u64)__shfl_sync(WALL, (u32)(line >> 32), t) << 32 | __shfl_sync(WALL, (u32)line, t)) | king_bit;
    } else if (checks) evasion = leapers;
    const u64 pinned = snipers ? w_or64(pin) : 0;
    if (pinned & pw) return false;
    // what the opponent attacks: a thread a slider
    u64 attacked = 0;
    if (!caps && !checks) {
        const u64 dg = diag_sliders(p) & them, ort = ortho_sliders(p) & them;
        const int q = nth_bit(dg | ort, l);
        if (q < 64) {
            if (dg >> q & 1) attacked |= bishop_att(q, occ);
            if (ort >> q & 1) attacked |= rook_att(q, occ);
        }
        attacked = w_or64(attacked) | pawn_att(pawns(p) & them, e) | knight_att(knights(p) & them) | king_att(kings(p) & them);
    }
    const u64 target = caps ? them : ~own;
    const u64 lifted = occ & ~king_bit;
    u64 safe = king_att(king_bit) & target;
    if (!caps && !checks) safe &= ~attacked;
    else if (safe) {
        const int q = nth_bit(safe, l);
        u64 bad = 0;
        if (q < 64 && attacked_by(p, q, e, them, lifted)) bad = BIT(q);
        safe &= ~w_or64(bad);
    }
    // sources of moves in the generator's order, a thread each: four pawn sets, knights, sliders, king, castling
    const u64 kn = knights(p) & own & ~pinned, sl = (diag_sliders(p) | ortho_sliders(p)) & own;
    const int nk = POPC(kn), ns = POPC(sl);
    u64 set = 0;
    u32 how = 0;
    if (l < 4) {
        const u64 single = up(pw, us, 8, 8) & empty;
        const int fwd = us == 0 ? 8 : -8, west = us == 0 ? 7 : -9, east = us == 0 ? 9 : -7;
        set = l == 0 ? (caps ? 0 : single) : l == 1 ? (caps ? 0 : up(single & third, us, 8, 8) & empty)
            : l == 2 ? up(pw & ~FILE_A, us, 7, 9) & them : up(pw & ~FILE_H, us, 9, 7) & them;
        set &= evasion;
        how = 64 + 16 + (l == 0 ? fwd : l == 1 ? 2 * fwd : l == 2 ? west : east);
    } else if (l < 4 + nk + ns) {
        const bool knight = l < 4 + nk;
        const int q = nth_bit(knight ? kn : sl, knight ? l - 4 : l - 4 - nk);
        how = q;
        if (knight) set = knight_att(BIT(q));
        else {
            if (diag_sliders(p) >> q & 1) set |= bishop_att(q, occ);
            if (ortho_sliders(p) >> q & 1) set |= rook_att(q, occ);
            if (pinned >> q & 1) {  // along the line through the king and itself, up to the pinning piece
                u64 ray = 0;
                for (u64 z = snipers; z; z &= z - 1) {
                    const int w = CTZ(z);
                    const u64 li = between(k, w);
                    if ((li >> q & 1) && !((li & occ) & ~BIT(q))) { ray = li | BIT(w); break; }
                }
                set &= ray;
            }
        }
        set &= target & evasion;
    } else if (l == 4 + nk + ns) { set = safe; how = k; }
    else if (l < 7 + nk + ns && !caps && !checks) {
        const int side = l - 5 - nk - ns, base = us == 0 ? 0 : 56, right = (us == 0 ? 1 : 4) << side;
        const int corner = side ? base : base + 7, x = side ? base + 3 : base + 5, y = side ? base + 2 : base + 6;
        const u64 gap = (side ? 0x0Eull : 0x60ull) << base;
        if ((p.castle & right) && k == base + 4 && (rooks(p) & own & BIT(corner)) && !(occ & gap) &&
            !(((attacked >> x) | (attacked >> y)) & 1)) { set = BIT(y); how = 256 | k; }
    }
    int n;
    const int first = w_scan(POPC(set), l, n);
    sh->set[l] = set; sh->how[l] = how; sh->first[l] = first;
    if (l == 31) sh->first[32] = n;
    __syncwarp();
    // the moves, a thread each, 32 at a time
    u64 lost_minor = 0, lost_rook = 0, lost_queen = 0;
    if (caps) {
        const u64 guarded = pawn_att(pawns(p) & them, e) & them;
        lost_minor = guarded & pawns(p);
        lost_rook = guarded & (pawns(p) | knights(p) | bishops(p));
        lost_queen = lost_rook | (guarded & rooks(p));
    }
    int nu = 0, ng = 0, nb = 0;
    // quiets have to be counted before the captures can be placed after them
    if (!caps)
        for (int i0 = 0; i0 < n; i0 += 32) {
            const int i = i0 + l;
            u32 m = 0;
            if (i < n) {
                const int j = find_source(sh, i), to = nth_bit(sh->set[j], i - sh->first[j]);
                const u32 h = sh->how[j];
                m = mv_make(h & 64 ? to - (int)(h - 80) : (int)(h & 63), to, h & 256 ? 6 : 0);
                if (m == tt || (them >> to & 1)) m = 0;
            }
            const u32 all = __ballot_sync(WALL, m != 0);
            if (m) out->mv[nu + __popc(all & ((1u << l) - 1))] = (u16)m;
            nu += __popc(all);
        }
    for (int i0 = 0; i0 < n; i0 += 32) {
        const int i = i0 + l;
        u32 m = 0;
        int sv = 0, score = 0;
        if (i < n) {
            const int j = find_source(sh, i), to = nth_bit(sh->set[j], i - sh->first[j]);
            const u32 h = sh->how[j];
            m = mv_make(h & 64 ? to - (int)(h - 80) : (int)(h & 63), to, h & 256 ? 6 : 0);
            if (m == tt || !(them >> to & 1)) m = 0;
            if (m) {
                const int mover = kind_at(p, mfrom(m));
                if (caps) {
                    const u64 lost = mover == KNIGHT || mover == BISHOP ? lost_minor : mover == ROOK ? lost_rook : mover == QUEEN ? lost_queen : 0;
                    if (lost >> to & 1) m = 0;
                }
                if (m) {
                    sv = see(p, m);
                    const int victim = piece_value(kind_at(p, to)), attacker = piece_value(mover);
                    score = sv >= 0 ? (victim * 16 + sv) * 1024 - min(attacker, 1023) : sv * 16 + victim - attacker;
                    if (caps && sv < 0) m = 0;
                }
            }
        }
        const u32 good = __ballot_sync(WALL, m && sv >= 0), bad = __ballot_sync(WALL, m && sv < 0), below = (1u << l) - 1;
        if (m) {
            const int at = sv >= 0 ? nu + ng + __popc(good & below) : n - 1 - nb - __popc(bad & below);
            out->mv[at] = (u16)m; out->sc[at] = score;
        }
        ng += __popc(good); nb += __popc(bad);
    }
    if (l == 0) { out->n = n; out->nu = nu; out->ng = ng; out->nb = nb; }
    return true;
}
template <int PER>
__global__ void warp_k(const Item* items, Lists* out, u32 count) {
    __shared__ Shared sh[PER];
    const u32 t = blockIdx.x * blockDim.x + threadIdx.x, i = t / 32, lane = t % 32;
    if (i >= count) return;
    if (!warp_gen(items + i, out + i, sh + threadIdx.x / 32, lane) && lane == 0) {
        u16 buf[256];
        serial_gen(items[i], out[i], buf);
    }
}

static BPos convert(const Pos& p) {
    BPos b = {};
    for (int k = 0; k < 6; k++)
        for (int c = 0; c < 2; c++)
            for (u64 s = p.bb[k] & p.col[c]; s; s &= s - 1) place(b, c, k, CTZ(s));
    b.stm = p.stm; b.castle = p.castle; b.ep = 64; b.hm = p.hm;
    if (p.ep < 64 && ep_capturable(b, p.stm == 0 ? p.ep - 8 : p.ep + 8, p.stm)) b.ep = p.ep;
    b.key = full_hash(b);
    return b;
}
template <class F> static double timed(F f) {  // milliseconds a launch, by the card's clock
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    const int reps = 200;
    for (int i = 0; i < 20; i++) f();
    cudaEventRecord(a);
    for (int i = 0; i < reps; i++) f();
    cudaEventRecord(b);
    cudaError_t e = cudaEventSynchronize(b);
    if (e != cudaSuccess) { fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); exit(1); }
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    return ms / reps;
}
int main(int argc, char** argv) {
    auto starts = read_starts(argv[1]);
    const int count = argc > 2 ? std::stoi(argv[2]) : 24000;
    u64 seed = 12345;
    auto rnd = [&](u32 n) { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return (u32)((seed >> 33) % n); };
    for (int caps = 1; caps >= 0; caps--) {
        std::vector<Item> items(count);
        u16 buf[256];
        for (int i = 0; i < count; i++) {  // random moves from the openings
            for (;;) {
                BPos p = convert(starts[rnd((u32)starts.size())]);
                const int plies = rnd(80);
                int n = 0;
                for (int j = 0; j < plies; j++) {
                    n = gen(p, false, 0, buf);
                    if (!n) break;
                    int c = gen(p, true, 0, buf + 128);  // captures more often than by chance
                    u32 m = c && rnd(4) == 0 ? buf[128 + rnd(c)] : buf[rnd(n)];
                    BPos d;
                    make(p, m, d);
                    p = d;
                }
                n = gen(p, false, 0, buf);
                if (!n || (caps && in_check(p))) continue;
                items[i] = {p, (u32)caps, rnd(3) ? 0u : (u32)buf[rnd(n)], {0, 0}};
                break;
            }
        }
        Item* d_items; Lists *d_a, *d_b;
        cudaMalloc(&d_items, count * sizeof(Item)); cudaMalloc(&d_a, count * sizeof(Lists)); cudaMalloc(&d_b, count * sizeof(Lists));
        cudaMemset(d_a, 0, count * sizeof(Lists)); cudaMemset(d_b, 0, count * sizeof(Lists));
        cudaMemcpy(d_items, items.data(), count * sizeof(Item), cudaMemcpyHostToDevice);
        serial_k<<<(count + 63) / 64, 64>>>(d_items, d_a, count);
        warp_k<2><<<(count + 1) / 2, 64>>>(d_items, d_b, count);
        std::vector<Lists> x(count), y(count);
        cudaMemcpy(x.data(), d_a, count * sizeof(Lists), cudaMemcpyDeviceToHost);
        cudaError_t e = cudaMemcpy(y.data(), d_b, count * sizeof(Lists), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); return 1; }
        int same = 0, shown = 0;
        for (int i = 0; i < count; i++) {
            Lists h = {};
            serial_gen(items[i], h, buf);
            auto eq = [&](const Lists& o) {
                if (o.n != h.n || o.nu != h.nu || o.ng != h.ng || o.nb != h.nb) return false;
                for (int j = 0; j < h.n; j++) {
                    const bool quiet = j < h.nu, tactical = (j >= h.nu && j < h.nu + h.ng) || j >= h.n - h.nb;
                    if ((quiet || tactical) && o.mv[j] != h.mv[j]) return false;
                    if (tactical && o.sc[j] != h.sc[j]) return false;
                }
                return true;
            };
            const bool ok = eq(x[i]) && eq(y[i]);
            same += ok;
            if (!ok && shown++ < 3) printf("DIFF %d: serial n %d %d %d %d, warp %d %d %d %d\n", i, h.n, h.nu, h.ng, h.nb, y[i].n, y[i].nu, y[i].ng, y[i].nb);
        }
        printf("%s: %d of %d lists identical (host, a thread each, a warp each)\n", caps ? "captures" : "all moves", same, count);
        for (int b : {32, 64, 128, 256}) printf("  a thread a position, blocks of %d: %.3f ms\n", b, timed([&] { serial_k<<<(count + b - 1) / b, b>>>(d_items, d_a, count); }));
        printf("  a warp a position, 1 a block: %.3f ms\n", timed([&] { warp_k<1><<<count, 32>>>(d_items, d_b, count); }));
        printf("  a warp a position, 2 a block: %.3f ms\n", timed([&] { warp_k<2><<<(count + 1) / 2, 64>>>(d_items, d_b, count); }));
        printf("  a warp a position, 4 a block: %.3f ms\n", timed([&] { warp_k<4><<<(count + 3) / 4, 128>>>(d_items, d_b, count); }));
        cudaFree(d_items); cudaFree(d_a); cudaFree(d_b);
    }
}
