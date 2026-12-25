// Rustduck's whole one-thread search (as port/rd_search.h, engine e9f66702) as a state machine: no recursion,
// all state of a search in one `Lane`, and a stop at every net evaluation, so that a card can run thousands
// side by side and serve their evaluations together. Same move, score, depth and node count as rd_search.h
// with the same table sizes (port/lanecheck.cpp). Include ../chess.h and rd_board.h first.
#pragma once

#if defined(__METAL_VERSION__) || (defined(GPU_CUDA) && (!defined(GPU_EMU) || defined(GPU_WARP)))
#define RG_HOT 1
#endif
#if defined(__METAL_VERSION__) || defined(GPU_METAL)
#define RG_CLOSE 1  // Metal: every lane's own load fetches a line of 128 bytes, and those lines are what the search waits for; so less of them
#endif
namespace rg {
RG_K constexpr int MATE = 30000, INF = 1000000, NO_EVAL = -2147483647 - 1, MAXP = 128;
RG_K constexpr int HISTORY_MAX = 16384, CORR_BOUND = MATE - 2 * MAXP - 1;
#ifndef RG_PLY
#define RG_PLY 64        // deepest ply; a search that would go deeper stops and says so
#endif
#ifndef RG_FRAMES
#define RG_FRAMES 72     // nested searches: one a ply, one more for a singular verification
#endif
#ifndef RG_ARENA
#define RG_ARENA 3072    // quiet moves of all open nodes, twice
#endif
#ifndef RG_TACTICS
#define RG_TACTICS 640   // captures of all open nodes
#endif
// Games a warp: 32 / RG_GAP, on every RG_GAP-th thread. The others only help with the lists. For few games with much memory each,
// which otherwise fill too few warps to keep the card busy.
#ifndef RG_GAP
#define RG_GAP 1
#endif
#ifndef RG_SLOTS
#define RG_SLOTS 8       // accumulators kept a lane (power of two): the last plies of the line
#endif
#define RG_GAME 104      // keys of the game before the root

#ifndef RG_OPT
#define RG_OPT 15  // TIMING: each bit a change of 24 December; 16: a child's table lines asked for when its move is played
#endif
// The search's constants that a tune moves, with the engine's defaults: main ca0e1d1e, which this search equals, and the two
// full-board terms of 1a657d23, which are off and not on main. TP_SEDBL at SEDBL_OFF gives the search before ca0e1d1e. Built with -DRG_TUNE each game reads its own set; else the compiler knows them.
enum { TP_ASP, TP_CUT, TP_PRIO, TP_NMP, TP_RFP2, TP_RFP3, TP_FUT, TP_SEEQ, TP_SEM, TP_TTPV, TP_FULL, TP_FULLPCT, TP_CHILD, TP_EXTRA, TP_DIV, TP_BASE, TP_SEDBL, TP_COUNT };
RG_K constexpr int SEDBL_OFF = 100000;
struct Params {
    int v[TP_COUNT];
    short lmr[4096];  // [depth][move], 1/1024 ply: from TP_DIV and TP_BASE (lmr_fill)
    u32 limit, soft; int rule;  // with RG_TUNE: this player's node_limit, soft_limit and soft_rule (see CfgBase)
};
#define TP_VALUES {21, 2240, 1040, 4608, 90, 249, 75, 17, 28, 1024, 0, 0, 1056, 1143, 1940, -260, 48}
RG_K constexpr int TP_DEFAULT[TP_COUNT] = TP_VALUES;
#ifdef __METAL_VERSION__
INL int tp_default(int k) { return TP_DEFAULT[k]; }
#else
INL constexpr int tp_default(int k) { constexpr int v[TP_COUNT] = TP_VALUES; return v[k]; }  // a card's code cannot read the array above
#endif
#ifdef RG_TUNE
#ifdef __CUDA_ARCH__
#define RG_LIMIT(a, b) __ldg(&par->a)
#define PAR(k) __ldg(par->v + (k))
#else
#define RG_LIMIT(a, b) par->a
#define PAR(k) par->v[k]
#endif
#else
#define RG_LIMIT(a, b) g.b
#define PAR(k) tp_default(k)
#endif
// Metal knows no derived structs, so what all settings hold is a list of members:
//   soft_limit: no new depth is begun after this many nodes; 0 none. soft_rule: that number moves as the engine's clock does
//   (soft_target). o_*, words: offsets into a lane's table block, in 16-bit words. eval_mask: sets of two entries in the
//   evaluation cache - 1. par: one set, or with RG_TUNE one a game's player.
//   far: a second level of the hash table for the player at work, in the host's memory on a card: `far_sets` sets of eight 8-byte
//   entries. It gets every entry from depth `far_depth` on and is asked at main-search nodes that deep when the first level (tt8)
//   has nothing. Left out of a card's program unless it is built with -DRG_FAR.
#ifdef RG_FAR
#define RG_FAR_SETS g.far_sets
#else
#define RG_FAR_SETS 0
#endif
struct Slot;
#define RG_CFG_BASE                                                                     \
    u32 node_limit, soft_limit;                                                         \
    int soft_rule, max_depth;                                                           \
    u32 o_hist, o_counter, o_cont, o_cap, o_corr, o_ccorr, o_eval, words, eval_mask;    \
    CycleTable cycles;                                                                  \
    const DEV Params* par;                                                              \
    DEV Slot* far;                                                                      \
    int far_sets, far_depth;
#ifdef __METAL_VERSION__
#define RG_DERIVED
#else
struct CfgBase { RG_CFG_BASE };
#define RG_DERIVED : CfgBase
struct Cfg RG_DERIVED {
    int eval_bits;  // evaluation cache, 8 bytes an entry; changes no result (at least 1)
    int tt_bits, cont_bits, corr_bits;  // as rd::Options: buckets of four; cont -1 full, 0 none; corr 0 none
    int tt8;  // instead of tt_bits: this many sets of eight 8-byte entries (64 bytes a set, any number); 0 the engine's own table
    int counter, capture, threat, singular, probcut;
    // Cuts of quality for speed; 0 is Rustduck's search. lazy: skip the net where the parent's evaluation plus the
    // material won is outside the window by this margin. qcap: captures end this many plies into quiescence.
    // see: only ask whether an exchange loses, not its value, when sorting captures.
    int lazy, qcap, see;
};
#ifdef RG_DUEL
__constant__ Cfg duel_cfg[2];  // the two players' settings, for lanes used by both
#endif
#endif
// The same with the choices known to the compiler: less code, and nothing to test at run time.
template <int TT, int CONT, int CORR, int COUNTER, int CAPTURE, int THREAT, int TT8 = 0>
struct FixedCfg RG_DERIVED {
#ifdef __METAL_VERSION__
    RG_CFG_BASE
#endif
    static RG_K constexpr int tt_bits = TT, cont_bits = CONT, corr_bits = CORR, counter = COUNTER, capture = CAPTURE, threat = THREAT, tt8 = TT8;
    static RG_K constexpr int singular = 1, probcut = 1, lazy = 0, qcap = 0, see = 0;
#ifndef __METAL_VERSION__
    static bool fits(const Cfg& g) {
        return g.tt_bits == TT && g.cont_bits == CONT && g.corr_bits == CORR && g.counter == COUNTER && g.capture == CAPTURE &&
               g.threat == THREAT && g.tt8 == TT8 && g.singular == 1 && g.probcut == 1 && !g.lazy && !g.qcap && !g.see;
    }
#endif
};
#ifndef __METAL_VERSION__
INL void cfg_layout(Cfg& g) {
    u32 at = g.tt8 ? (u32)g.tt8 * 32 : (4u << g.tt_bits) * 8;  // the table first: 16 bytes an entry, or 8
    g.o_hist = at; at += g.threat ? 4 * 8192 : 8192;
    g.o_counter = at; at += g.counter ? 8192 : 0;
    g.o_cont = at; at += g.cont_bits < 0 ? 768 * 384 : g.cont_bits ? 1u << g.cont_bits : 0;
    g.o_cap = at; at += g.capture ? 2 * 6 * 64 * 6 : 0;
    g.o_corr = at; at += g.corr_bits ? 8u << g.corr_bits : 0;
    g.o_ccorr = at; at += g.corr_bits ? 2 * 768 : 0;
    g.o_eval = at = (at + 31) & ~31u; at += 4u << g.eval_bits;
    g.eval_mask = (1u << g.eval_bits) / 2 - 1;
    g.words = (at + 31) & ~31u;
}
#endif

// What becomes of 16 bytes of a lane's tables (at word `at`) before the game's count-th search: kept, cleared or,
// for the histories at every fourth search, halved, as Rustduck does. keep: 1 the table, 2 histories, 4 corrections.
enum { T_KEEP, T_CLEAR, T_HALVE };
template <class G>
INL int tables_job(const G& g, u32 at, int count, int keep) {
    if (at >= g.o_eval) return T_KEEP;  // true for any game
    int part = at < g.o_hist ? 1 : at < g.o_corr ? 2 : 4;
    if (count == 1 || !(keep & part)) return T_CLEAR;
    return part == 2 && count % 4 == 0 && !(at >= g.o_counter && at < g.o_cont) ? T_HALVE : T_KEEP;
}
INL int halve2(int v) {  // two 16-bit numbers, each towards zero
    int lo = (short)v / 2, hi = (short)(v >> 16) / 2;
    return (int)((u32)(u16)lo | ((u32)(u16)hi << 16));
}

struct Ent { int sc; u32 mv; };  // a capture with its score
enum Mode : u8 { M_ROOT, M_NEG, M_QS };
enum Pick : u8 { PK_QCAPS, PK_QEVADE, PK_PROBCUT, PK_MAIN };
enum Resume : u8 { R_NULL, R_PCQ, R_PCN, R_SE, R_FIRST, R_RED, R_ZW, R_FULL, R_QS, RR_FIRST, RR_RED, RR_ZW, RR_FULL };
enum Phase { PH_ENTER, PH_BODY, PH_EVALWAIT, PH_EVALED, PH_PROBCUT, PH_NEXT, PH_MOVE, PH_REDUCE, PH_AFTER, PH_RETURN,
             PH_RET, PH_ROOT, PH_ROOTNEXT, PH_ROOTAFTER, PH_ROOTEND,
             PH_GO,
             PH_GEN, PH_SCORE, PH_FUTILE, PH_FIFTY, PH_KNIGHTS, PH_STALE, PH_ROOTORDER, PH_COUNT };
enum StageG : u8 { SG_TT, SG_GOOD, SG_PRIORITY, SG_QUIET, SG_BAD };

struct alignas(16) CorrAt { u16 slot[4]; int eval; short cont, pad; };  // correction entries, corrected evaluation
#ifdef RG_CLOSE  // a frame and its corrections are one line
#define RG_CORR f.corr
#else
#define RG_CORR L->C[fp]
#endif
struct alignas(16) Frame {
    int alpha, beta, alpha0, best;
    u64 tt;  // the probed entry, 0 when there is none
    u64 thr_all;  // squares the opponent attacks
    short raw, se;  // the net's evaluation, and the one the node uses
    short depth, base, n;
    short est;  // evaluation guessed from the parent's, -32768 none (only used with Cfg::lazy)
    u16 prev, best_move, tt_move, counter, k0, k1, cur;
    short null_save;
    u16 ex;  // the move a singular verification leaves out
    // the picker: a node's quiets are at Q[base], unscored first, then the promising ones; the others start at
    // Q[base + room4(nu)]. Its captures are at A[tbase]: good ones from the front, bad ones from the back of nt.
    short tbase;
    u8 nt, nu, pending, np, nq, ng, nb, tt_pending, idx, ntq, ntc;
    u8 ply, mode, pick, resume, stage, check, cut, allow_null, improving, tt_pv, futile, quiet, exempt, gives, test, passed, xs, floor0, qfloor0, qd;  // xs: extensions on the way here
    // floor0, qfloor0: the node, or the quiescence search, can have a draw by repetition
    // test: PH_GO first asks whether the move wins `thr`; passed: the futility test has let the move through
    int thr;
    signed char known, ext;
#ifdef RG_CLOSE
    CorrAt corr;
#endif
};

// Parts of a frame that few steps need, in arrays of their own.
struct alignas(16) Threats { u64 pawn, minor, rook, pad; };             // squares attacked by pieces up to this kind
// The best a quiet move can promise by the futility rule.
// How full the board is: pieces of both sides, minor 3, rook 5, queen 9, against 40, held to 22 either way.
INL int fullness(const BPos& p) { const int c = 3 * POPC(knights(p) | bishops(p)) + 5 * POPC(rooks(p)) + 9 * POPC(queens(p)) - 40; return c < -22 ? -22 : c > 22 ? 22 : c; }
INL int by_fullness(int margin, int pct, const BPos& p) { return pct ? margin + margin * pct * fullness(p) / (100 * 22) : margin; }
INL int futility_of(const Frame& f, const BPos& p, const Params* par) { return f.check ? 2147483647 : f.se + by_fullness(PAR(TP_FUT) * f.depth / 2, PAR(TP_FULLPCT), p); }

struct alignas(16) Quad { u32 a, b, c, d; };
struct Result { u32 move; int score; u32 nodes; int depth; };
#ifdef RG_CLOSE
#define RG_LINE alignas(128)
struct alignas(128) Lane {
#else
#define RG_LINE
struct alignas(16) Lane {
#endif
    BPos P[RG_PLY + 2];
#ifdef RG_CLOSE
    alignas(128) Frame F[RG_FRAMES];
#else
    Frame F[RG_FRAMES];
    CorrAt C[RG_FRAMES];
#endif
    Threats T[RG_FRAMES];
    alignas(16) u32 Q[RG_ARENA];   // quiets, packed
    alignas(16) Ent A[RG_TACTICS];
    u16 tried[RG_ARENA];           // moves searched: quiets from a node's base up, captures from its end down
    alignas(16) u32 R[256];        // the root's moves
#if (!defined(RG_HOT) || defined(GPU_EMU)) && !defined(GPU_METAL)
    u64 akey[RG_SLOTS];  // the position each accumulator belongs to (the plain net of the CPU stand-in)
#endif
    int se[RG_PLY + 2];
    u16 kill[RG_PLY + 2][2];
    alignas(16) u64 K[RG_GAME + RG_PLY + 2];  // keys of the game before the root, then of the line
    alignas(16) u16 KT[(RG_GAME + RG_PLY + 9) & ~7];  // the top 16 bits of each, eight to a load
    RG_LINE int ngame;
    alignas(16) int fp, phase, ret;  // these four travel together
    u32 nodes;
    int null_idx;
    int D, wa, wb, best_score, completed;
    u32 best_move, overflow;
    int state, item, rq, rq_ply;  // rq: 1 while waiting for the evaluation of P[rq_ply]
    Result res;
    int max_fp, max_arena, age;
    // For soft_target: depths in a row with the same best move, the score before, and each root move's nodes over all depths
    // (by its two squares, as the engine counts them; RM is the order of generation).
    int stable, before, plain;  // plain: this search takes the hard limit only (one that starts with nodes used up)
    u32 root_from, RN[256];
    u16 RM[256];
};

INL int iabs(int v) { return v < 0 ? -v : v; }
INL int root_slot(const Lane* L, int n, u32 m) {
    for (int i = 0; i < n; i++) if (!((L->RM[i] ^ m) & 0xfff)) return i;
    return 0;
}
// The engine's rules for its clock, with nodes for time: more when the best move has just changed or the score fell, less when the
// best move has long been the same or took most of the nodes.
INL u32 soft_target(const Lane* L, u32 soft, int n, u32 nodes) {
    const int scale = L->stable <= 0 ? 150 : L->stable == 1 ? 120 : L->stable == 2 ? 100 : L->stable == 3 ? 85 : 70;
    u64 target = (u64)soft * (u32)scale / 100;
    if (L->D >= 4 && L->best_score < L->before - 40) target = target * 125 / 100;
    if (L->D >= 8 && nodes) {
        const int share = (int)((u64)L->RN[root_slot(L, n, L->best_move)] * 100 / nodes);
        target = target * (u32)((share < 168 ? 168 - share : 0) * 75 / 100) / 100;
    }
    return (u32)target;
}
INL bool over_soft(const Lane* L, u32 soft, int rule, int n, u32 nodes) {
    return soft && nodes >= (rule ? soft_target(L, soft, n, nodes) : soft);
}
INL int imax(int a, int b) { return a > b ? a : b; }
INL int imin(int a, int b) { return a < b ? a : b; }
INL int iclamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

// ---- table entries: move 0-15, score 17-32, eval 33-48, depth+1 49-56, bound 57-58, age 59-62, pv 63 ----
enum { EXACT = 0, LOWER = 1, UPPER = 2 };
INL int e_depth(u64 d) { return (int)((d >> 49) & 0xff) - 1; }
INL int e_score(u64 d) { return (short)(d >> 17); }
INL int e_eval(u64 d) { return (short)(d >> 33); }
INL int e_bound(u64 d) { int b = (int)((d >> 57) & 3); return b == 3 ? 0 : b; }
INL bool e_fits(u64 d, int clock) { int s = iabs(e_score(d)); return s < MATE - 1000 || MATE - s <= 100 - clock; }
INL int to_tt(int s, int ply) { return s >= MATE - 1000 ? s + ply : s <= -MATE + 1000 ? s - ply : s; }
INL int from_tt(int s, int ply) { return s >= MATE - 1000 ? s - ply : s <= -MATE + 1000 ? s + ply : s; }
struct alignas(16) Slot { u64 key, data; };
struct Bucket { Slot s[4]; };
INL Bucket load_bucket(const Slot* b) {
    Bucket e;
#ifdef RG_HOT
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int4 x = *(const int4*)(b + i);
        e.s[i].key = (u64)(u32)x.y << 32 | (u32)x.x;
        e.s[i].data = (u64)(u32)x.w << 32 | (u32)x.z;
    }
#else
    for (int i = 0; i < 4; i++) e.s[i] = b[i];
#endif
    return e;
}
// The small table's entry, 8 bytes: move 0-14, score 15-30, depth+1 31-36, bound 37-38, age 39-41, pv 42, the key's lower 21 bits.
// It holds no evaluation, which is a function of the position and usually in the evaluation cache. Sets of eight, chosen by the
// key's upper half, so that a set is the same four loads as four of the larger entries.
enum : u64 { E8_KEY = (1u << 21) - 1 };
INL int e8_depth(u64 e) { return (int)((e >> 31) & 63) - 1; }
INL u64 e8_wide(u64 e) {  // the same entry in the form above, without an evaluation
    const u64 mv = e & 0x7fff;
    return (mv ? mv | 0x8000 : 0) | ((e >> 15) & 0xffff) << 17 | (u64)0x8000 << 33 | ((e >> 31) & 63) << 49 | ((e >> 37) & 3) << 57 |
           ((e >> 39) & 7) << 59 | ((e >> 42) & 1) << 63;
}
INL u32 e8_set(u64 key, int sets) { return (u32)(((key >> 32) * (u64)(u32)sets) >> 32); }
INL u64 e8_at(const Bucket& e, int i) { return i & 1 ? e.s[i >> 1].data : e.s[i >> 1].key; }
INL u64 tt8_probe(const Slot* tt, int sets, u64 key) {
    const Bucket e = load_bucket(tt + e8_set(key, sets) * 4);
    for (int i = 0; i < 8; i++) {
        const u64 x = e8_at(e, i);
        if (x >> 43 == (key & E8_KEY) && e8_depth(x) >= 0) return e8_wide(x);
    }
    return 0;
}
RG_BIG void tt8_store(Slot* tt, int sets, int age, u64 key, int depth, int score, int bound, u32 best, bool pv) {
    Slot* b = tt + e8_set(key, sets) * 4;
    const Bucket e = load_bucket(b);
    int victim = 0, value = 2147483647;
    u64 old = 0;
    bool same = false;
    for (int i = 0; i < 8; i++) {
        const u64 x = e8_at(e, i);
        const int d = e8_depth(x);
        if (d < 0) {
            if (value > NO_EVAL) { victim = i; old = 0; value = NO_EVAL; }
            continue;
        }
        if (x >> 43 == (key & E8_KEY)) { victim = i; old = x; same = true; break; }
        const int v = d - 10 * ((age - (int)((x >> 39) & 7)) & 7);
        if (v < value) { victim = i; old = x; value = v; }
    }
    const int cd = iclamp(depth, 0, 61);
    if (same && bound != EXACT && (int)((old >> 39) & 7) == (age & 7) && cd + 4 <= e8_depth(old)) return;
    u64 mv = best & 0x7fff;
    if (same && !mv) mv = old & 0x7fff;
    pv = pv || (same && ((old >> 42) & 1));
    const u64 x = mv | (u64)(u16)iclamp(score, -32767, 32767) << 15 | (u64)(cd + 1) << 31 | (u64)bound << 37 | (u64)(age & 7) << 39 |
                  (u64)pv << 42 | (key & E8_KEY) << 43;
    ((u64*)b)[victim] = x;
}
template <class G>
INL u64 tt_probe(const G& g, const Slot* tt, u64 key) {
    if (g.tt8) return tt8_probe(tt, g.tt8, key);
    const Slot* b = tt + ((key & ((1ul << g.tt_bits) - 1)) << 2);
    const Bucket e = load_bucket(b);  // all of it first: a load at a time would wait four times
    for (int i = 0; i < 4; ++i)
        if ((e.s[i].key ^ e.s[i].data) == key && e_depth(e.s[i].data) >= 0) return e.s[i].data;
    return 0;
}
template <class G>
RG_BIG void tt_store(const G& g, Slot* tt, int age, u64 key, int depth, int score, bool has_eval, int raw, int bound, u32 best, bool pv) {
    if (g.tt8) {
        if (RG_FAR_SETS && depth >= g.far_depth) tt8_store(g.far, g.far_sets, age, key, depth, score, bound, best, pv);
        tt8_store(tt, g.tt8, age, key, depth, score, bound, best, pv);
        return;
    }
    Slot* b = tt + ((key & ((1ul << g.tt_bits) - 1)) << 2);
    int victim = 0, value = 2147483647;
    u64 old = 0;
    bool same = false;
    const Bucket e = load_bucket(b);
    for (int i = 0; i < 4; ++i) {
        const Slot s = e.s[i];
        int di = e_depth(s.data);
        if (di < 0) {
            if (value > NO_EVAL) { victim = i; old = s.data; value = NO_EVAL; }
            continue;
        }
        if ((s.key ^ s.data) == key) { victim = i; old = s.data; same = true; break; }
        int v = di - 10 * ((age - (int)((s.data >> 59) & 15)) & 15);
        if (v < value) { victim = i; old = s.data; value = v; }
    }
    int cd = iclamp(depth, 0, 254);
    if (same && bound != EXACT && (int)((old >> 59) & 15) == age && cd + 4 <= e_depth(old)) return;
    if (same && !best) best = (u32)(old & 0xffff);
    pv = pv || (same && (old >> 63));
    int sc = iclamp(score, -32767, 32767), se = has_eval ? iclamp(raw, -32768, 32767) : -32768;
    u64 d = (u64)best | ((u64)(u16)sc << 17) | ((u64)(u16)se << 33) | ((u64)(cd + 1) << 49) | ((u64)bound << 57) |
            ((u64)age << 59) | ((u64)pv << 63);
    Slot s;
    s.key = key ^ d;
    s.data = d;
    b[victim] = s;
}

// ---- evaluations the lane has had: the key's upper 48 bits, the value below them ----
// Most cutoffs by the evaluation alone leave nothing in the table, and a game's next search meets much of the last
// one's tree again: about half of all evaluations repeat an earlier one of the same game.
// Two entries a set, the newer first.
struct alignas(16) EvalPair { u32 a, a_key, b, b_key; };
INL void eval_store(EvalPair* sets, u32 mask, u64 key, int value) {
    EvalPair* at = sets + ((u32)key & mask);
    EvalPair e = *at;
    e.b = e.a; e.b_key = e.a_key;
    e.a = ((u32)key & 0xffff0000u) | (u16)(short)value; e.a_key = (u32)(key >> 32);
    *at = e;
}
template <class G>
INL int eval_find(const G& g, const short* w, u64 key) {  // NO_EVAL when it is not there
    const EvalPair e = *((const EvalPair*)(w + g.o_eval) + ((u32)key & g.eval_mask));
    const u32 lo = (u32)key, hi = (u32)(key >> 32);
    return e.a_key == hi && !((e.a ^ lo) >> 16) ? (int)(short)e.a : e.b_key == hi && !((e.b ^ lo) >> 16) ? (int)(short)e.b : NO_EVAL;
}

#ifdef __METAL_VERSION__
// The net leaves its value in a list, 32 lanes to a line, and the search itself keeps it: a write of its own line, where the net would
// read and write it and the search read it once more. So the place is given by the key and not by age.
INL void eval_keep(DEV EvalPair* sets, u32 mask, u64 key, int value) {
    ((DEV uint2*)(sets + ((u32)key & mask)))[(u32)key >> 15 & 1] = uint2(((u32)key & 0xffff0000u) | (u16)(short)value, (u32)(key >> 32));
}
#define RG_ARRIVED(key) (eval_keep((DEV EvalPair*)(w + g.o_eval), g.eval_mask, key, arrived), arrived)
#else
#define RG_ARRIVED(key) eval_find(g, w, key)
#endif
#ifdef __CUDA_ARCH__
#define RG_TOUCH(at) { u32 gone_; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(gone_) : "l"(at)); }
#else
#define RG_TOUCH(at) (void)(at)
#endif
// ---- histories ----
INL void gravity(short& h, int delta) {
    int v = h;
    h = (short)(v + delta - v * iabs(delta) / HISTORY_MAX);
}
template <class G>
INL u32 hist_at(const G& g, int side, u64 threats, u32 m) {
    u32 i = ((u32)side << 12) | (mfrom(m) << 6) | mto(m);
    if (g.threat) i |= (bit_on(threats, mfrom(m)) << 14) | (bit_on(threats, mto(m)) << 13);
    return g.o_hist + i;
}
INL int cont_row(const BPos& p, u32 prev) {
    if (!prev) return -1;
    int k = kind_at(p, mto(prev));
    return k < 0 ? -1 : (colour_at(p, mto(prev)) * 6 + k) * 64 + mto(prev);
}
template <class G>
INL u32 cont_at(const G& g, int row, int kind, int to) {
    u32 x = (u32)(row * 384 + kind * 64 + to);
    return g.o_cont + (g.cont_bits < 0 ? x : (x * 0x9E3779B1u) >> (32 - g.cont_bits));
}
template <class G>
INL u32 cap_at(const G& g, const BPos& p, u32 m) {
    int victim = mkind(m) == 5 ? 0 : imax(kind_at(p, mto(m)), 0);
    return g.o_cap + (u32)(((p.stm * 6 + imax(kind_at(p, mfrom(m)), 0)) * 64 + mto(m)) * 6 + victim);
}
INL u64 corr_hash(u64 b, u64 mul) { return (b ^ (b >> 29)) * mul; }
template <class G>
RG_BIG void corr_index(const G& g, const BPos& p, u32 prev, CorrAt& c) {
    u64 w = side_of(p, 0), b = p.blk;
    u64 wp = corr_hash(pawns(p) & w, 0x04ABCDAB2DBC1C77ul), bp = corr_hash(pawns(p) & b, 0x1854234621EBEA3Bul);
    u64 wmin = corr_hash(knights(p) & w, 0x21709310D5842321ul) ^ corr_hash(bishops(p) & w, 0xEB4995A65D3437A3ul);
    u64 bmin = corr_hash(knights(p) & b, 0x64374F030C657BB7ul) ^ corr_hash(bishops(p) & b, 0x8D6E3FF40D57462Ful);
    u64 wmaj = corr_hash(rooks(p) & w, 0xE9686BEFA32F445Ful) ^ corr_hash(queens(p) & w, 0x753B4FAC0276969Bul);
    u64 bmaj = corr_hash(rooks(p) & b, 0x99A4FA061C160B2Bul) ^ corr_hash(queens(p) & b, 0x07F4651D4E08B4EFul);
    u64 wk = corr_hash(kings(p) & w, 0x83EEEB6E10D13959ul), bk = corr_hash(kings(p) & b, 0xE2D49E4A4CAE7BE7ul);
    int s = 64 - g.corr_bits;
    c.slot[0] = c.slot[1] = c.slot[2] = c.slot[3] = 0;
    if (g.corr_bits) {
        c.slot[0] = (u16)((wp ^ bp) >> s);
        c.slot[1] = (u16)((wmin ^ wmaj ^ wk) >> s);
        c.slot[2] = (u16)((bmin ^ bmaj ^ bk) >> s);
        c.slot[3] = (u16)((wmin ^ bmin ^ wk ^ bk) >> s);
    }
    c.cont = (short)cont_row(p, prev);
}
template <class G>
INL u32 corr_at(const G& g, int stm, int k, int slot) { return g.o_corr + ((u32)(stm * 4 + k) << g.corr_bits) + (u32)slot; }
template <class G>
INL int corr_apply(const G& g, const short* w, const CorrAt& c, int stm, int raw) {
    if (!g.corr_bits) return iclamp(raw, -CORR_BOUND, CORR_BOUND);
    int sum = 59 * w[corr_at(g, stm, 0, c.slot[0])] + 50 * w[corr_at(g, stm, 1, c.slot[1])] +
              50 * w[corr_at(g, stm, 2, c.slot[2])] + 47 * w[corr_at(g, stm, 3, c.slot[3])];
    if (c.cont >= 0) sum += 42 * w[g.o_ccorr + stm * 768 + c.cont];
    return iclamp(raw + (sum >> 10), -CORR_BOUND, CORR_BOUND);
}
INL bool is_capture(const BPos& p, u32 m) { return mkind(m) == 5 || bit_on(occ_of(p), mto(m)); }
template <class G>
INL void corr_update(const G& g, short* w, const CorrAt& c, const BPos& p, int depth, int best, u32 best_move, int bound) {
    if (!g.corr_bits || iabs(best) >= 25000 - MAXP) return;
    if (best_move && (promo_kind(best_move) >= 0 || is_capture(p, best_move))) return;
    if (bound == LOWER && best <= c.eval) return;
    if (bound == UPPER && best >= c.eval) return;
    int bonus = iclamp((best - c.eval) * depth / 5, -(1105 / 4), 1105 / 4);
    if (RG_OPT & 2) {  // five different tables: read all, then write all
        const u32 at[5] = {corr_at(g, p.stm, 0, c.slot[0]), corr_at(g, p.stm, 1, c.slot[1]), corr_at(g, p.stm, 2, c.slot[2]),
                           corr_at(g, p.stm, 3, c.slot[3]), g.o_ccorr + (u32)(p.stm * 768 + imax(c.cont, 0))};
        const int v0 = w[at[0]], v1 = w[at[1]], v2 = w[at[2]], v3 = w[at[3]], v4 = w[at[4]];
#define RG_MOVED(v) (short)iclamp((v) + bonus - (v) * iabs(bonus) / 1105, -1105, 1105)
        w[at[0]] = RG_MOVED(v0); w[at[1]] = RG_MOVED(v1); w[at[2]] = RG_MOVED(v2); w[at[3]] = RG_MOVED(v3);
        if (c.cont >= 0) w[at[4]] = RG_MOVED(v4);
#undef RG_MOVED
        return;
    }
    for (int k = 0; k < 5; k++) {
        if (k == 4 && c.cont < 0) break;
        u32 at = k == 4 ? g.o_ccorr + p.stm * 768 + c.cont : corr_at(g, p.stm, k, c.slot[k]);
        int v = w[at];
        w[at] = (short)iclamp(v + bonus - v * iabs(bonus) / 1105, -1105, 1105);
    }
}
INL int scale_eval(int raw, int hm) { return raw * (180 - imin(hm, 100)) / 180; }
INL int refine(u64 e, int se, int ply) {
    if (!e) return se;
    int s = from_tt(e_score(e), ply), b = e_bound(e);
    if (iabs(s) >= MATE - 1000) return se;
    return b == LOWER ? imax(se, s) : b == UPPER ? imin(se, s) : s;
}

// ---- draws ----
#ifdef RG_CLOSE  // the line's keys are in its positions
INL u64 past_key(const Lane* L, int i) { return i < L->ngame ? L->K[i] : L->P[i - L->ngame].key; }
#define RG_KEEP_KEY(at, key)
#else
INL u64 past_key(const Lane* L, int i) { return L->K[i]; }
#define RG_KEEP_KEY(at, key) L->K[at] = key;
#endif
INL bool repeats(const Lane* L, const BPos& p, int ply) {
    int last = L->ngame + ply, clock = p.hm;
    if (last < 2 || clock < 4) return false;
    for (int i = last - 2;; i -= 8, clock -= 8) {  // four loads in flight, not one
        const u64 k[4] = {past_key(L, i), past_key(L, imax(i - 2, 0)), past_key(L, imax(i - 4, 0)), past_key(L, imax(i - 6, 0))};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (k[j] == p.key) return true;
            if (i - 2 * j < 2 || clock - 2 * j < 2) return false;
        }
    }
}
template <class G>
INL bool upcoming(const G& g, const Lane* L, const BPos& p, int ply, u32 except) {
    int last = L->ngame + ply, limit = imin(imin(p.hm, last - L->null_idx), last);
    for (int i = 3; i <= limit; i += 8) {
        const u64 k[4] = {past_key(L, last - i), past_key(L, imax(last - i - 2, 0)), past_key(L, imax(last - i - 4, 0)), past_key(L, imax(last - i - 6, 0))};
        u32 may = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) may |= cycle_filtered(g.cycles, p.key ^ k[j]) << j;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (i + 2 * j > limit) return false;
            if (!((may >> j) & 1)) continue;
            u32 m = cycle_lookup(g.cycles, p.key ^ k[j]);
            if (m && cycle_playable(p, m, except)) return true;
        }
    }
    return false;
}
// Both at once, eight earlier positions to a load: 1 if the position is repeated, 2 if it can be (asked with `may`).
// With a high move clock the two loops above are the longest chains of loads in a node, and a warp waits for the
// longest of its 32. The top 16 bits of a key settle a repetition but for 1 in 65,536, and they are what the filter
// of the cycle table wants.
template <class G>
INL int past_scan(const G& g, const Lane* L, const BPos& p, int ply, u32 except, bool may) {
    const int last = L->ngame + ply, clock = p.hm, odd = last & 1;
    const int far_even = clock < 4 ? 0 : imin((clock & ~1) + 2, last & ~1), far_odd = may ? imin(imin(clock, last - L->null_idx), last) : 0;
    const int far = imax(far_even, far_odd);
    if (far < 2) return 0;
    const u32 top = (u32)(p.key >> 48) * 0x10001u;
    int up = 0;
    const int low = (last - far) >> 3;
    for (int c = (last - 2) >> 3; c >= low; c -= 2) {  // sixteen at a time, so that two loads wait together, then eight
        const Quad e0 = *(const Quad*)(L->KT + c * 8), e1 = *(const Quad*)(L->KT + imax(c - 1, 0) * 8);
        const u32 x[8] = {e0.a ^ top, e0.b ^ top, e0.c ^ top, e0.d ^ top, e1.a ^ top, e1.b ^ top, e1.c ^ top, e1.d ^ top};
        u32 even = 0, other = 0, bits[8];
#ifdef __CUDA_ARCH__
        #pragma unroll
#endif
        for (int k = 0; k < 8; k++) bits[k] = may ? RG_SHARED(g.cycles.filter + (((x[k] >> (16 - 16 * odd)) & 0xffff) >> 5)) : 0;
#ifdef __CUDA_ARCH__
        #pragma unroll
#endif
        for (int k = 0; k < 8; k++) {
            const int at = (c - (k >> 2)) * 8 + 2 * (k & 3), de = last - (at + odd), dq = last - (at + 1 - odd);
            if (de >= 2 && de <= far_even && !((x[k] >> (16 * odd)) & 0xffff)) even |= 1u << k;
            if (dq >= 3 && dq <= far_odd && ((bits[k] >> ((x[k] >> (16 - 16 * odd)) & 31)) & 1)) other |= 1u << k;
        }
        for (; even; even &= even - 1) {
            const int k = CTZ(even);
            if (past_key(L, (c - (k >> 2)) * 8 + 2 * (k & 3) + odd) == p.key) return 1;
        }
        for (; other && !up; other &= other - 1) {
            const int k = CTZ(other);
            const u32 m = cycle_lookup(g.cycles, p.key ^ past_key(L, (c - (k >> 2)) * 8 + 2 * (k & 3) + 1 - odd));
            if (m && cycle_playable(p, m, except)) up = 2;
        }
    }
    return up;
}
// Two knights against a bare king: mated, mate in one, or a draw. `buf` holds the moves.
#ifdef __CUDACC__  // rare: kept out of line
__host__ __device__ __noinline__
#else
INL
#endif
int two_knights(const BPos& p, int ply, u16* buf) {
    if (POPC(knights(p)) != 2) return 0;
    int n = gen(p, false, 0, buf);
    if (!n) return in_check(p) ? -MATE + ply : 0;
    if (!(knights(p) & side_of(p, p.stm))) return 0;
    for (int i = 0; i < n; i++) {
        BPos d;
        make(p, buf[i], d);
        if (in_check(d) && !gen(d, false, 0, buf + 128)) return MATE - ply - 1;
    }
    return 0;
}

// ---- move lists ----
// A quiet move and its score in one word, so that four go in one load: score + 30000 (17 bits), then the move.
INL u32 pack_quiet(int score, u32 m) { return (u32)(score + 30000) << 15 | (m & 0x7fff); }
INL u32 quiet_move(u32 v) { return (v & 0x7fff) | 0x8000; }
INL int room4(int n) { return (n + 3) & ~3; }
#ifdef GPU_CUDA
#define RG_METHOD __host__ __device__ inline
#else
#define RG_METHOD inline
#endif
struct QuadIn {  // reads a list in order, i = 0, 1, 2...
    Quad e;
    RG_METHOD u32 next(const u32* q, int i) {
        if (!(i & 3)) e = *(const Quad*)(q + i);
        u32 r = e.a;
        e.a = e.b; e.b = e.c; e.c = e.d;
        return r;
    }
};
struct QuadOut {  // writes one
    u32* q;
    Quad e;
    int n;
    RG_METHOD void push(u32 x) {
        e.a = e.b; e.b = e.c; e.c = e.d; e.d = x;
        if (!(++n & 3)) *(Quad*)(q + n - 4) = e;
    }
    RG_METHOD void finish() {
        int m = n;
        if (!(m & 3)) return;
        for (; m & 3; m++) { e.a = e.b; e.b = e.c; e.c = e.d; e.d = 0; }
        *(Quad*)(q + m - 4) = e;
    }
};
INL QuadOut quad_out(u32* q) { QuadOut o; o.q = q; o.n = 0; o.e.a = o.e.b = o.e.c = o.e.d = 0; return o; }
// The first of the highest scores is taken and the last entry fills the gap.
RG_BIG u32 take_quiet(u32* q, int n) {
    int best = 0, bs = -1;
    u32 mv = 0, last = 0;
    for (int i = 0; i < n; i += 16) {  // what lies behind the list is loaded but not looked at
        const Quad e0 = *(const Quad*)(q + i), e1 = *(const Quad*)(q + i + 4), e2 = *(const Quad*)(q + i + 8), e3 = *(const Quad*)(q + i + 12);
        const u32 v[16] = {e0.a, e0.b, e0.c, e0.d, e1.a, e1.b, e1.c, e1.d, e2.a, e2.b, e2.c, e2.d, e3.a, e3.b, e3.c, e3.d};
        #pragma unroll
        for (int k = 0; k < 16; k++)
            if (i + k < n) {
                if ((int)(v[k] >> 15) > bs) { bs = (int)(v[k] >> 15); best = i + k; mv = v[k]; }
                last = v[k];
            }
    }
    if (best != n - 1) q[best] = last;
    return quiet_move(mv);
}
RG_BIG u32 take_capture(Ent* a, int dir, int n) {
    Ent best = a[0], last = best;
    int at = 0;
    for (int i = 1; i < n; i += 4) {
        const Ent e[4] = {a[dir * i], a[dir * imin(i + 1, n - 1)], a[dir * imin(i + 2, n - 1)], a[dir * imin(i + 3, n - 1)]};
        #pragma unroll
        for (int k = 0; k < 4; k++)  // the last entry again never beats itself
            if (i + k < n) { last = e[k]; if (last.sc > best.sc) { best = last; at = i + k; } }
    }
    if (at != n - 1) a[dir * at] = last;
    return best.mv;
}
INL int lmp_limit(int d) { return d == 1 ? 6 : d == 2 ? 9 : d == 3 ? 13 : 2147483647; }

// Moves the list bases past the open node's lists (the root's moves are elsewhere).
INL void open_lists(Frame& f) {
    if (f.mode == M_ROOT) return;
    f.base = (short)(f.base + room4(imax(2 * room4(f.nu), f.n)));
    f.tbase = (short)(f.tbase + f.nt);
}
// The open frame lives in registers; a call writes it back and turns the copy into the child's.
INL void call_neg(Lane* L, int& fp, Frame& f, int resume, int depth, int alpha, int beta, int ply, u32 prev, bool allow, int known, bool cut) {
    f.resume = (u8)resume;
    L->F[fp++] = f;
    f.xs = resume >= RR_FIRST ? 0 : resume >= R_FIRST && resume <= R_FULL && f.ext > 0 ? (u8)imin(255, f.xs + f.ext) : f.xs;
    f.ex = resume == R_SE ? f.cur : 0;
    open_lists(f);
    f.mode = M_NEG; f.depth = (short)depth; f.alpha = alpha; f.beta = beta; f.ply = (u8)ply; f.prev = (u16)prev;
    f.allow_null = allow; f.known = (signed char)known; f.cut = cut;
    f.est = -32768; f.qd = 0;
}
INL void call_qs(Lane* L, int& fp, Frame& f, int resume, int alpha, int beta, int ply, u32 prev, bool known) {
    f.resume = (u8)resume;
    L->F[fp++] = f;
    f.ex = 0;
    open_lists(f);
    f.mode = M_QS; f.alpha = alpha; f.beta = beta; f.ply = (u8)ply; f.prev = (u16)prev; f.known = known;
    f.est = -32768; f.qd = resume == R_QS ? f.qd + 1 : 0;
}

// ---- start of a search ----
// keys: the game's positions before the root, oldest first. The lane's tables must be prepared (tables_job).
// count: how many searches the tables have seen, this one included (1 for a new game); it sets the table's age.
INL void lane_start(Lane* L, const BPos& root, const u64* keys, int nkeys, int count = 1) {
    L->age = count & 15;
    L->P[0] = root;
    int from = nkeys > RG_GAME ? nkeys - RG_GAME : 0;
    L->ngame = nkeys - from;
    for (int i = from; i < nkeys; i++) { L->K[i - from] = keys[i]; L->KT[i - from] = (u16)(keys[i] >> 48); }
    RG_KEEP_KEY(L->ngame, root.key) L->KT[L->ngame] = (u16)(root.key >> 48);
    for (int i = 0; i < RG_PLY + 2; i++) { L->se[i] = NO_EVAL; L->kill[i][0] = L->kill[i][1] = 0; }
#if (!defined(RG_HOT) || defined(GPU_EMU)) && !defined(GPU_METAL)
    for (int i = 0; i < RG_SLOTS; i++) L->akey[i] = 0;
#endif
    L->fp = 0; L->ret = 0; L->null_idx = 0; L->nodes = 0; L->D = 0; L->best_score = -INF; L->completed = 0;
    L->best_move = 0; L->overflow = 0; L->rq = 0; L->max_fp = L->max_arena = 0;
    Frame& f = L->F[0];
    f.xs = 0; f.ex = 0; f.ext = 0;
    f.mode = M_ROOT; f.ply = 0; f.base = f.tbase = 0; f.n = 0; f.nu = f.nt = 0;
    u16 buf[256];
    int n = gen(root, false, 0, buf);
    for (int i = 0; i < n; i++) { L->R[i] = buf[i]; L->RM[i] = buf[i]; L->RN[i] = 0; }
    L->stable = 0; L->before = -INF; L->root_from = 0; L->plain = 0;
    f.n = (short)n;
    f.known = in_check(root);
    L->phase = PH_ROOT;
}

// A search and its known result, in the files that carry the CPU's answers to the card.
struct RefHead { u32 nodes; int depth, tt, cont, corr, counter, capture, threat, singular, probcut, n, pad; };
struct TuneRefHead { char magic[8]; u32 nodes; int depth, sets, n; };  // then the sets (TP_COUNT ints each), then Refs
struct Ref { BPos root; Result want; int set, pad[3]; };

// Runs a search on, for at most `budget` passes over the steps. Returns 1 when it is finished (L->res), 0 or 2 otherwise;
// 2, and L->rq is 1, when the evaluation of L->P[L->rq_ply] is wanted (into the lane's evaluation cache).
// allow: the heavy or rare steps this launch may take. A lane that needs another one waits, so that a card can
// let such lanes gather and do the step for many of them at once. It never changes a result.
enum { ALLOW_GEN = 1, ALLOW_LISTS = 2, ALLOW_ROOT = 4, ALLOW_ALL = 7 };
#ifdef RG_HOT
// What every launch loads and stores: the open frame, its position and four numbers. On a card the 32 lanes of a
// warp keep these transposed, 16 bytes a lane at a time, so that one load is 4 memory transactions instead of 32.
RG_K constexpr int HOT = sizeof(Frame) / 16 + 3 + 1;
struct Hot { int4* at; };  // piece k of this lane is at[k * 32]
__device__ inline void hot_load(const Hot& h, Frame& f, BPos& p, int& fp, int& phase, int& ret, u32& nodes) {
    u32* w = (u32*)&f;
    #pragma unroll
    for (int k = 0; k < (int)sizeof(Frame) / 16; k++) { const int4 x = h.at[k * 32]; w[4 * k] = x.x; w[4 * k + 1] = x.y; w[4 * k + 2] = x.z; w[4 * k + 3] = x.w; }
    u32* q = (u32*)&p;
    #pragma unroll
    for (int k = 0; k < 3; k++) { const int4 x = h.at[(HOT - 4 + k) * 32]; q[4 * k] = x.x; q[4 * k + 1] = x.y; q[4 * k + 2] = x.z; q[4 * k + 3] = x.w; }
    const int4 x = h.at[(HOT - 1) * 32];
    fp = x.x; phase = x.y; ret = x.z; nodes = x.w;
}
__device__ inline void hot_store(const Hot& h, const Frame& f, const BPos& p, int fp, int phase, int ret, u32 nodes) {
    const u32* w = (const u32*)&f;
    #pragma unroll
    for (int k = 0; k < (int)sizeof(Frame) / 16; k++) h.at[k * 32] = make_int4(w[4 * k], w[4 * k + 1], w[4 * k + 2], w[4 * k + 3]);
    const u32* q = (const u32*)&p;
    #pragma unroll
    for (int k = 0; k < 3; k++) h.at[(HOT - 4 + k) * 32] = make_int4(q[4 * k], q[4 * k + 1], q[4 * k + 2], q[4 * k + 3]);
    h.at[(HOT - 1) * 32] = make_int4(fp, phase, ret, nodes);
}
#endif
#ifdef RG_HOT
// The threads of a warp help each other with the two longest loops, the captures' exchange values and the quiets'
// scores: few of the 32 games have such work in a pass, and one of them has much. The games put what the work needs
// here, in shared memory, and each round every thread takes the next item of the common list, whoever owns it.
struct Own {
    u64 q0, q1, q2, blk, a, b, c, d;  // scoring: threats by pawn, minor, rook, all; captures: squares lost to a minor, rook, queen
    u32 k01, rest;                    // killers; counter move, side to move (bit 16), kind of list (bit 17)
    int base, second, row;
};
// Apple's GPU runs as many groups of 32 at once as their shared memory allows, and the search is faster the more they are.
#ifdef __METAL_VERSION__
#ifndef RG_SEGS
#define RG_SEGS 9
#endif
#ifndef RG_ITEMS
#define RG_ITEMS 8
#endif
typedef u16 TeamInt;
#define RG_TEAM threadgroup
#else
#define RG_SEGS 12
#define RG_ITEMS 16
typedef int TeamInt;
#define RG_TEAM
#endif
#ifdef __METAL_VERSION__
struct Seg { u32 lo, hi, rest; };  // the same in 12 bytes
INL void seg_put(threadgroup Seg& s, u64 to, u32 code, int before) { const uint2 h = as_type<uint2>(to); s.lo = h.x; s.hi = h.y; s.rest = code | (u32)before << 16; }
INL u64 seg_to(threadgroup const Seg& s) { return as_type<u64>(uint2(s.lo, s.hi)); }
INL u32 seg_code(threadgroup const Seg& s) { return s.rest & 0x8000ffffu; }
INL int seg_before(threadgroup const Seg& s) { return (int)(s.rest >> 16 & 0x7fff); }
#else
struct Seg { u64 to; u32 code; int before; };  // quiet moves to these squares: code + to * 64, or * 65 with bit 31 set
#define seg_put(s, t, c, b) { Seg& s_ = s; s_.to = t; s_.code = c; s_.before = b; }
#define seg_to(s) s.to
#define seg_code(s) s.code
#define seg_before(s) s.before
#endif
struct Team {
    TeamInt begin[32], end[32], first[32], other[32];
    union {
        struct { Own o[32]; u32 item[32 * RG_ITEMS]; };
        Seg seg[32 * RG_SEGS];
    };
#ifdef RG_PROF
    u32 mark[RG_PROF];
#endif
#ifdef RG_TICKS
    u32 last, at, ticks[28];
#endif
};
// Takes the generated moves: captures and queen promotions to a list, quiets as sets, both without the table's move.
struct TeamSink {
    u16* tactic;
    RG_TEAM Seg* seg;
    u32* q;        // the quiets' place, for what no longer fits the sets
    u64 them;
    u32 tt;
    int n, nt, nu, ns, room;
    bool found;
    __device__ inline void take(u32 m) { if (m == tt) found = true; else tactic[nt++] = (u16)m; }
    __device__ inline void quiet(u64 t, u32 code) {
        const u32 mul = code >> 31 ? 65 : 64, add = code & 0x7fffffff;
        const int to = mto(tt);
        if (tt && bit_on(t, to) && add + to * mul == tt) { found = true; t ^= BIT(to); }
        if (!t) return;
        const int c = POPC(t);
        if (ns < RG_SEGS) { seg_put(seg[ns], t, code, nu); ns++; }
        else {
            int i = nu;
            for (; t; t &= t - 1, i++) if (i < room) q[i] = add + CTZ(t) * mul;
            late += c;
        }
        nu += c;
    }
    int late;
    __device__ inline void from(int sq, u64 t) {
        n += POPC(t);
        for (u64 c = t & them; c; c &= c - 1) take(mv_make(sq, CTZ(c), 0));
        quiet(t & ~them, 0x8000 | sq);
    }
    __device__ inline void shift(u64 t, int delta, int kind) {
        n += POPC(t);
        for (u64 c = kind ? t : t & them; c; c &= c - 1) { const int to = CTZ(c); take(mv_make(to - delta, to, kind)); }
        if (!kind) quiet(t & ~them, (u32)(0x8000 - delta) | 1u << 31);
    }
    __device__ inline void promos(u64 t, int delta) {
        for (; t; t &= t - 1) {
            const int to = CTZ(t);
            n += 4;
            for (int k = 4; k >= 1; k--) one_(to - delta, to, k, k == 4 || bit_on(them, to));
        }
    }
    __device__ inline void one_(int f, int to, int kind, bool tactical) {
        if (tactical) take(mv_make(f, to, kind));
        else quiet(BIT(to), 0x8000 | f | (kind << 12));
    }
    __device__ inline void one(int f, int to, int kind) { n++; one_(f, to, kind, kind == 5); }
};
__device__ inline int nth_bit(u64 x, int n) {  // the square of set bit n (from 0)
    u32 w = (u32)x;
    int at = 0, c = __popc(w);
    if (n >= c) { n -= c; at = 32; w = (u32)(x >> 32); }
    #pragma unroll
    for (int s = 16; s; s >>= 1) {
        c = __popc(w & ((1u << s) - 1));
        if (n >= c) { n -= c; at += s; w >>= s; }
    }
    return at;
}
struct Mate {  // this thread's place in it
    RG_TEAM Team* t;
    DEV Lane* lanes;    // the warp's first
    DEV short* tables;
    u32 words, lane;  // words from one lane's tables to the next's
#if defined(__METAL_VERSION__) && defined(RG_TICKS)
    device atomic_uint* clock;
#endif
#ifdef RG_MATCH      // two players a lane, each with tables of its own
    u32 half, side;   // words from the first player's to the second's; who searches in this lane
#endif
};
#define RG_ALL 0xffffffffu
#ifdef RG_DUEL  // the settings of the player whose item it is
#define RG_CFG_OF(o) duel_cfg[(o).rest >> 18 & 1]
#else
#define RG_CFG_OF(o) g
#endif
#ifdef RG_MATCH
#define RG_SIDE_BIT(w) ((w).side << 18)
#define RG_TABLES_OF(w, own, o) ((w).tables + (size_t)((own) / RG_GAP) * (w).words + ((o).rest >> 18 & 1) * (w).half)
#else
#define RG_SIDE_BIT(w) 0
#define RG_TABLES_OF(w, own, o) ((w).tables + (size_t)((own) / RG_GAP) * (w).words)
#endif
__device__ inline int team_open(const Mate& w, int mine) {  // lays the owners' items end to end; how many there are
    int end = mine;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(RG_ALL, end, off);
        if (w.lane >= (u32)off) end += y;
    }
    const int total = __shfl_sync(RG_ALL, end, 31);
    if (total) { w.t->begin[w.lane] = end - mine; w.t->end[w.lane] = end; }
    __syncwarp();
    return total;
}
__device__ inline int team_owner(const Mate& w, int i) {  // the first whose items end after i
    int o = 0;
    #pragma unroll
    for (int s = 16; s; s >>= 1) if (w.t->end[o + s - 1] <= i) o += s;
    return o;
}
#endif
template <class G>
#ifdef RG_HOT
__device__ inline
#else
INL
#endif
int lane_step(DEV Lane* L, const G& g, DEV Slot* tt, DEV short* w, int budget,
#ifdef RG_HOT
             int allow, Hot hot, const Mate& mate, bool idle, const Params* par
#ifdef __METAL_VERSION__
             , thread int& asked, int arrived  // the ply whose evaluation is wanted, when 2 is returned; the one that came
#endif
#else
             int allow = ALLOW_ALL
#endif
             ) {
#ifndef RG_HOT
    const Params* par = g.par;
#endif
#ifdef __CUDA_ARCH__
#define RG_LMR(i) __ldg(par->lmr + (i))
#else
#define RG_LMR(i) par->lmr[i]
#endif
#ifdef RG_HOT
    int fp, phase, ret;
    u32 nodes;
    Frame f;
    BPos cur;
    hot_load(hot, f, cur, fp, phase, ret, nodes);
    idle |= phase == PH_COUNT;
#ifdef __METAL_VERSION__
    bool asked_child = phase == PH_REDUCE;  // stopped there for the evaluation of the position after its move
#endif
#else
    int fp = L->fp, phase = L->phase, ret = L->ret;
    u32 nodes = L->nodes;
    Frame f = L->F[fp];
    BPos cur = L->P[f.ply];
#endif
    u16 buf[256];
    bool finished = false, waiting = false;
#ifdef __METAL_VERSION__  // the caller gets the ply, and the lane's memory is left alone
#define RG_ASK(at) asked = (at);
#else
#define RG_ASK(at) { L->rq = 1; L->rq_ply = (at); }
#endif
#define RG_WANT_EVAL(at, key, next, then)                                                  \
    if (eval_find(g, w, key) != NO_EVAL) phase = then;                                     \
    else { RG_ASK(at) phase = next; waiting = true; }
// Keeps the compiler from wiring steps directly to each other, which splits the warp and explodes the code.
// The groups are loops that run once, which the compiler cannot know; without them it needs over 9 GB.
#ifdef __CUDA_ARCH__
#define RG_GROUP { int once_ = 1; asm volatile("" : "+r"(once_)); while (once_ > 0) { once_--; asm volatile("" : "+r"(once_));
#define RG_GROUP_END } }
#ifdef RG_NOMEET
#define RG_MEET(p)
#elif defined(RG_MEETPH)
#define RG_MEET(p) asm volatile("" : "+r"(p));
#else
#define RG_MEET(p) asm volatile("" : "+r"(p) : : "memory");
#endif
#else
#define RG_GROUP {
#define RG_GROUP_END }
#define RG_MEET(p)
#endif
    // The steps stand in the order a search usually takes them, so that in one pass a lane runs through all that
    // follow each other, and the 32 lanes of a warp meet at each step. `waiting`: an evaluation was asked for.
#if defined(__METAL_VERSION__) && defined(RG_TICKS)  // a group of its own counts as fast as it can: the clock Metal does not offer
#define RG_MARK(k) { __syncwarp(); if (mate.lane == 0) { const uint now_ = atomic_load_explicit(mate.clock, memory_order_relaxed); mate.t->ticks[mate.t->at] += now_ - mate.t->last; mate.t->last = now_; mate.t->at = (k); } __syncwarp(); }
#elif defined(RG_PROF)
#define RG_MARK(k) if (mate.lane == 0) mate.t->mark[k] = (u32)clock();
#else
#define RG_MARK(k)
#endif
#ifdef RG_HOT  // the warp makes its passes together: a game that has stopped takes part without a step of its own
    int held = phase;
    if (idle) phase = PH_COUNT;
    for (int pass = 0; pass < budget; pass++) {
        if ((finished || waiting) && phase != PH_COUNT) { held = phase; phase = PH_COUNT; }
#else
    while (budget-- > 0 && !finished && !waiting) {
#endif
        RG_MARK(0)
        RG_GROUP
        RG_MEET(phase)
        RG_MARK(1)
        if ((allow & ALLOW_ROOT) && phase == PH_ROOTORDER) do {  // the root's evaluation has arrived
            if (!f.check) {
                if (!f.passed) f.raw = (short)RG_ARRIVED(cur.key);
                L->se[0] = refine(f.tt, corr_apply(g, w, RG_CORR, cur.stm, scale_eval(f.raw, cur.hm)), 0);
            }
            Maps mp = threat_maps(cur, cur.stm ^ 1);
            u64 own = side_of(cur, cur.stm);
            u64 threatened = own & (((knights(cur) | bishops(cur)) & mp.pawn) | (rooks(cur) & mp.minor) | (queens(cur) & mp.rook));
            int order[256];  // score, then place in the old order: sorting whole numbers keeps it stable
            QuadIn in;
            for (int i = 0; i < f.n; i++) {
                const u32 m = in.next(L->R, i);
                buf[i] = (u16)m;
                int s, pk = promo_kind(m), from = mfrom(m);
                if (f.tt_move && m == f.tt_move) s = 2000000;
                else if (is_capture(cur, m)) s = 1000000 + see(cur, m) * 12;
                else {
                    s = (pk >= 0 ? piece_value(pk) : 0) - 100 + (mkind(m) == 6 ? 10 : 0) + w[hist_at(g, cur.stm, g.threat ? mp.all : 0, m)];
                    int k = kind_at(cur, from);
                    u64 lesser = k == KNIGHT || k == BISHOP ? mp.pawn : k == ROOK ? mp.minor : k == QUEEN ? mp.rook : 0;
                    if (bit_on(threatened & lesser, from) && !bit_on(lesser, mto(m))) s += 8085;
                }
                const int key = (s + 40000) << 8 | (255 - i);
                int j = i;
                for (; j > 0 && order[j - 1] < key; j--) order[j] = order[j - 1];
                order[j] = key;
            }
            QuadOut out = quad_out(L->R);
            for (int i = 0; i < f.n; i++) out.push(buf[255 - (order[i] & 255)]);
            out.finish();
            if (!L->best_move) L->best_move = buf[255 - (order[0] & 255)];
            f.idx = 0;
            f.best = -INF;
            f.best_move = 0;
            phase = PH_ROOTNEXT;
        } while (0);
        RG_MEET(phase)
        RG_MARK(2)
        if (phase == PH_EVALWAIT) do {
            const int ply = f.ply;
            f.raw = (short)RG_ARRIVED(cur.key);
            phase = PH_EVALED;
            // fall through
        } while (0);
        RG_MEET(phase)
        RG_MARK(3)
        if (phase == PH_EVALED) do {
            const int ply = f.ply;
            int alpha = f.alpha, beta = f.beta, depth = f.depth;
            const CorrAt c = RG_CORR;
            const int corrected = corr_apply(g, w, c, cur.stm, scale_eval(f.raw, cur.hm));
            RG_CORR.eval = corrected;
            const int se = refine(f.tt, corrected, ply);
            f.se = (short)se;
            if (f.mode == M_QS) {
                if (se >= beta) {
                    u64 own = side_of(cur, cur.stm);
                    ret = se;
                    phase = own & ~(pawns(cur) | kings(cur)) ? PH_RETURN : PH_STALE;
                    break;
                }
                f.best = imax(f.best, se);
                if (se > alpha) f.alpha = se;
                if (g.qcap && f.qd >= g.qcap) { ret = f.best; phase = PH_RETURN; break; }
                f.pick = PK_QCAPS;
                phase = PH_GEN;
                break;
            }
            bool zw = beta - alpha <= 1, ex = f.ex != 0;
            L->se[ply] = se;
            f.improving = ply >= 2 && L->se[ply - 2] != NO_EVAL && se > L->se[ply - 2];
            if (!ex && zw && depth <= 2 && se + (depth == 1 ? 117 : 226) <= alpha) {
                f.mode = M_QS;  // the net's value is still in its slot or in the table
                phase = PH_BODY;
                break;
            }
            if (!ex && zw && depth <= 7 && iabs(beta) < MATE - 1000) {
                int margin = depth == 1 ? 43 : depth == 2 ? PAR(TP_RFP2) : PAR(TP_RFP3) + (depth - 3) * 91;
                if (f.improving) margin -= margin / 4;
                margin = by_fullness(margin, PAR(TP_FULLPCT), cur);
                if (se - margin >= beta) { ret = se; phase = PH_RETURN; break; }
            }
            if (!f.tt_move && depth >= 4) f.depth = (short)--depth;
            if (f.allow_null && !ex && depth >= 3 && zw && se >= beta + 7 &&
                (side_of(cur, cur.stm) & ~(pawns(cur) | kings(cur)))) {
                BPos d;
                make_null(cur, d);
                L->P[ply + 1] = d;
                RG_KEEP_KEY(L->ngame + ply + 1, d.key) L->KT[L->ngame + ply + 1] = (u16)(d.key >> 48);
                f.null_save = (short)L->null_idx;
                L->null_idx = L->ngame + ply + 1;
                call_neg(L, fp, f, R_NULL, depth - 1 - (PAR(TP_NMP) + depth * 259) / 1024, -beta, -beta + 1, ply + 1, 0, false, 0, !f.cut);
                cur = d;
                phase = PH_ENTER;
                break;
            }
            phase = PH_PROBCUT;
        } while (0);
        RG_MEET(phase)
        RG_MARK(4)
        if (phase == PH_PROBCUT) do {
            const int ply = f.ply;
            int beta = f.beta, depth = f.depth;
            f.pick = PK_MAIN;
            if (g.probcut && !f.ex && beta - f.alpha <= 1 && depth >= 5 && iabs(beta) < MATE - MAXP * 2 &&
                !(f.tt && e_depth(f.tt) >= depth - 3 && from_tt(e_score(f.tt), ply) < beta + 223))
                f.pick = PK_PROBCUT;
            phase = PH_GEN;
        } while (0);
        RG_GROUP_END
        RG_GROUP
        RG_MEET(phase)
        RG_MARK(5)
#ifdef RG_HOT
        int captures = 0, listed = 0, segs = 0;
        u64 lost[3] = {0, 0, 0};
#endif
        if ((allow & ALLOW_GEN) && (phase == PH_GEN || phase == PH_FIFTY || phase == PH_STALE)) do {
            const int ply = f.ply;
            const bool list = phase == PH_GEN;  // else only: is there any legal move?
            const bool caps = list && (f.pick == PK_QCAPS || f.pick == PK_PROBCUT);
            const int us = cur.stm;
            u64 known = 0, lost_minor = 0, lost_rook = 0, lost_queen = 0;
            u64 them = side_of(cur, us ^ 1);
            if (caps) {
                u64 guarded = pawn_att(pawns(cur) & them, us ^ 1) & them;
                lost_minor = guarded & pawns(cur);
                lost_rook = guarded & (pawns(cur) | knights(cur) | bishops(cur));
                lost_queen = lost_rook | (guarded & rooks(cur));
            } else if (list) {
                Maps m = threat_maps(cur, us ^ 1);
                f.thr_all = m.all;
                Threats t;
                t.pawn = m.pawn; t.minor = m.minor; t.rook = m.rook; t.pad = 0;
                L->T[fp] = t;
                if (f.pick == PK_MAIN) known = m.all;
            }
#ifdef RG_HOT
            TeamSink sink;
            sink.tactic = buf; sink.seg = mate.t->seg + mate.lane * RG_SEGS; sink.q = L->Q + f.base; sink.them = them; sink.tt = f.tt_move;
            sink.n = sink.nt = sink.nu = sink.ns = sink.late = 0; sink.found = false; sink.room = list ? RG_ARENA - f.base : 0;
            gen_to(cur, caps, known, sink);
            const int n = sink.n;
#else
            int n = gen(cur, caps, known, buf);
#endif
            if (!list) {  // PH_FIFTY in check: mated or a draw; PH_STALE: `ret` stands unless it is stalemate
                if (phase == PH_FIFTY) ret = n ? 0 : -MATE + ply;
                else if (!n) ret = 0;
                phase = PH_RETURN;
                break;
            }
            if (!n) {
                if (f.pick == PK_PROBCUT) { f.pick = PK_MAIN; break; }  // again, for all moves
                phase = PH_RETURN;
                if (f.check) ret = -MATE + ply;
                else if (f.pick == PK_MAIN) ret = 0;
                else {
                    ret = f.best;
                    if (!(side_of(cur, us) & ~(pawns(cur) | kings(cur)))) phase = PH_STALE;
                }
                break;
            }
            const int base = f.base, tbase = f.tbase;
            f.n = (short)n;
            const bool full = base + room4(2 * n) > RG_ARENA || tbase + n > RG_TACTICS;
            if (full) { L->overflow = 2; finished = true; break; }
#ifdef RG_HOT
            const int tactical = sink.nt, nu = sink.nu;
            const bool found = sink.found;
            listed = nu - sink.late; segs = sink.ns;
#else
            QuadOut quiet = quad_out(L->Q + base);
            int tactical = 0;
            bool found = false;
            for (int i = 0; i < n; i++) {  // quiets to the list, in order; tacticals to the front of buf
                u32 m = buf[i];
                if (m == f.tt_move) { found = true; continue; }
                int kind = mkind(m);
                if (bit_on(them, mto(m)) || kind == 4 || kind == 5) buf[tactical++] = (u16)m;
                else quiet.push(m);
            }
            quiet.finish();
            const int nu = quiet.n;
#endif
#ifdef RG_HOT
            captures = tactical;
            lost[0] = lost_minor; lost[1] = lost_rook; lost[2] = lost_queen;
            const int ng = 0, nb = 0;
#else
            Ent *good = L->A + tbase, *bad = good + tactical - 1;
            int ng = 0, nb = 0;
            for (int i = 0; i < tactical; i++) {
                u32 m = buf[i];
                int mover = kind_at(cur, mfrom(m)), to = mto(m);
                if (caps) {
                    u64 lost = mover == KNIGHT || mover == BISHOP ? lost_minor : mover == ROOK ? lost_rook : mover == QUEEN ? lost_queen : 0;
                    if (bit_on(lost, to)) continue;
                }
                int s = g.see ? (see_ge(cur, m, 0) ? 0 : -100) : see(cur, m);
                if (caps && s < 0) continue;
                int vk = mkind(m) == 5 ? PAWN : kind_at(cur, to);
                int victim = vk >= 0 ? piece_value(vk) : 0, attacker = piece_value(mover);
                Ent e;
                e.sc = s >= 0 ? (victim * 16 + s) * 1024 - imin(attacker, 1023) : s * 16 + victim - attacker;
                e.mv = m;
                if (!caps && g.capture) e.sc += w[cap_at(g, cur, m)] / 8;
                if (s >= 0) good[ng++] = e;
                else bad[-nb++] = e;
            }
#endif
            f.nt = (u8)tactical;
            if (base + room4(2 * n) > L->max_arena) L->max_arena = base + room4(2 * n);
            f.nu = f.pending = (u8)nu; f.ng = (u8)ng; f.nb = (u8)nb; f.np = f.nq = 0;
            f.tt_pending = found;
            f.idx = f.ntq = f.ntc = 0;
            f.counter = f.k0 = f.k1 = 0;
            if (f.pick == PK_MAIN) {
                f.counter = f.prev && g.counter ? (u16)w[g.o_counter + (us << 12 | mfrom(f.prev) << 6 | mto(f.prev))] : 0;
                f.k0 = L->kill[ply][0]; f.k1 = L->kill[ply][1];
                f.best = -INF;
                f.best_move = 0;
                f.futile = !f.check && f.beta - f.alpha <= 1 && f.depth <= 8 && futility_of(f, cur, par) <= f.alpha;
            }
            phase = PH_NEXT;
        } while (0);
#ifdef RG_HOT
        RG_MEET(listed)
        RG_MARK(6)
        if (const int total = team_open(mate, listed)) {  // the quiets written out
            RG_TEAM Team& t = *mate.t;
            t.first[mate.lane] = segs; t.other[mate.lane] = f.base;
            __syncwarp();
            for (int i = mate.lane; i < total; i += 32) {
                const int own = team_owner(mate, i), k = i - t.begin[own];
                const RG_TEAM Seg* g0 = t.seg + own * RG_SEGS;
                int a = 0, b = t.first[own];  // the last set that starts at or before k
                while (b - a > 1) { const int mid = (a + b) >> 1; if (seg_before(g0[mid]) <= k) a = mid; else b = mid; }
                const u32 code = seg_code(g0[a]);
                (mate.lanes + own / RG_GAP)->Q[t.other[own] + k] = (code & 0x7fffffff) + nth_bit(seg_to(g0[a]), k - seg_before(g0[a])) * (code >> 31 ? 65 : 64);
            }
            __syncwarp();
        }
        RG_MEET(captures)
        RG_MARK(7)
        for (int at = 0; __ballot_sync(RG_ALL, at < captures);) {
            const int mine = imin(captures - at, RG_ITEMS);
            const int total = team_open(mate, mine);
            RG_TEAM Team& t = *mate.t;
            const int begin = t.begin[mate.lane];
            if (mine > 0) {
                Own& o = t.o[mate.lane];
                o.q0 = cur.q0; o.q1 = cur.q1; o.q2 = cur.q2; o.blk = cur.blk;
                o.a = lost[0]; o.b = lost[1]; o.c = lost[2];
                o.rest = (u32)cur.stm << 16 | (u32)(f.pick == PK_QCAPS || f.pick == PK_PROBCUT) << 17 | RG_SIDE_BIT(mate);
                for (int i = 0; i < mine; i++) t.item[begin + i] = buf[at + i];
            }
            __syncwarp();
            for (int i = mate.lane; i < total; i += 32) {
                const u32 m = t.item[i];
                const int own = team_owner(mate, i);
                const Own& o = t.o[own];
                const auto& its = RG_CFG_OF(o);
                BPos p;
                p.q0 = o.q0; p.q1 = o.q1; p.q2 = o.q2; p.blk = o.blk; p.stm = (u8)(o.rest >> 16 & 1);
                const bool caps = o.rest >> 17 & 1;
                const int mover = kind_at(p, mfrom(m)), to = mto(m);
                int out = 0;  // score * 4 + 1 good, 2 bad, 0 left out
                const u64 gone = !caps ? 0 : mover == KNIGHT || mover == BISHOP ? o.a : mover == ROOK ? o.b : mover == QUEEN ? o.c : 0;
                if (!bit_on(gone, to)) {
                    const int v = its.see ? (see_ge(p, m, 0) ? 0 : -100) : see(p, m);
                    if (!caps || v >= 0) {
                        const int vk = mkind(m) == 5 ? PAWN : kind_at(p, to);
                        const int victim = vk >= 0 ? piece_value(vk) : 0, attacker = piece_value(mover);
                        int sc = v >= 0 ? (victim * 16 + v) * 1024 - imin(attacker, 1023) : v * 16 + victim - attacker;
                        if (!caps && its.capture) sc += RG_TABLES_OF(mate, own, o)[cap_at(its, p, m)] / 8;
                        out = sc * 4 + (v >= 0 ? 1 : 2);
                    }
                }
                t.item[i] = (u32)out;
            }
            __syncwarp();
            for (int i = 0; i < mine; i++) {
                const int v = (int)t.item[begin + i];
                if (!(v & 3)) continue;
                Ent e;
                e.sc = v >> 2; e.mv = buf[at + i];
                if (v & 1) L->A[f.tbase + f.ng++] = e;
                else { f.nb++; L->A[f.tbase + f.nt - f.nb] = e; }
            }
            if (mine > 0) at += mine;
            __syncwarp();
        }
#endif
        RG_GROUP_END
        RG_GROUP
        RG_MEET(phase)
        RG_MARK(8)
        if (phase == PH_RETURN) do {
            const int ply = f.ply;
            if (f.floor0) ret = imax(ret, 0);
            const int back = ply - (f.ex == 0);  // the parent's ply: a singular verification stays at its own
            --fp;
            if (RG_OPT & 4) { const BPos q = L->P[back]; f = L->F[fp]; cur = q; }  // both on their way at once
            else { f = L->F[fp]; cur = L->P[f.ply]; }
            phase = PH_RET;
        } while (0);
        RG_MEET(phase)
        RG_MARK(9)
        if (phase == PH_RET) do {
            const int ply = f.ply;
            int score = -ret;
            const u32 mv = f.cur;
            const int alpha = f.alpha, beta = f.beta, depth = f.depth;
            switch (f.resume) {
            case R_NULL:
                L->null_idx = f.null_save;
                if (score >= beta) { ret = score >= MATE - MAXP ? beta : score; phase = PH_RETURN; }
                else phase = PH_PROBCUT;
                break;
            case R_PCQ:
                phase = PH_NEXT;
                if (score >= beta + 223) {
                    call_neg(L, fp, f, R_PCN, depth - 4, -(beta + 223), -(beta + 223) + 1, ply + 1, mv, true, f.gives, !f.cut);
                    cur = L->P[ply + 1];
                    phase = PH_ENTER;
                }
                break;
            case R_PCN:
                phase = PH_NEXT;
                if (score >= beta + 223) {
                    tt_store(g, tt, L->age, cur.key, depth - 3, to_tt(score, ply), true, f.raw, LOWER, mv, f.tt_pv);
                    ret = score;
                    phase = PH_RETURN;
                }
                break;
            case R_SE: {
                int s_tt = from_tt(e_score(f.tt), ply), sb = s_tt - PAR(TP_SEM) * depth / 16;
                phase = PH_MOVE;
                // singular; by two plies off the PV when all other moves stay far below
                if (ret < sb) f.ext = beta - f.alpha0 <= 1 && sb - ret > PAR(TP_SEDBL) ? 2 : 1;
                else if (sb >= beta && beta - alpha <= 1) { ret = sb; phase = PH_RETURN; }
                else if (s_tt >= beta) f.ext = -1;
                break;
            }
            case R_RED:
                if (score > alpha) {
                    call_neg(L, fp, f, R_ZW, depth - 1, -alpha - 1, -alpha, ply + 1, mv, true, f.gives, !f.cut);
                    cur = L->P[ply + 1];
                    phase = PH_ENTER;
                    break;
                }
                ret = score;
                phase = PH_AFTER;
                break;
            case R_ZW:
                if (score > alpha && score < beta) {
                    call_neg(L, fp, f, R_FULL, depth - 1, -beta, -alpha, ply + 1, mv, true, f.gives, false);
                    cur = L->P[ply + 1];
                    phase = PH_ENTER;
                    break;
                }
                // fall through
            case R_FIRST:
            case R_FULL:
                ret = score;
                phase = PH_AFTER;
                break;
            case R_QS:
                phase = PH_NEXT;
                if (score >= beta) {
                    tt_store(g, tt, L->age, cur.key, 0, to_tt(score, ply), !f.check, f.raw, LOWER, mv, false);
                    ret = score;
                    phase = PH_RETURN;
                    break;
                }
                f.best = imax(f.best, score);
                if (score > alpha) { f.alpha = score; f.best_move = (u16)mv; }
                break;
            case RR_RED:
                if (score > alpha) {
                    call_neg(L, fp, f, RR_ZW, depth - 1, -alpha - 1, -alpha, 1, mv, true, f.gives, true);
                    cur = L->P[1];
                    phase = PH_ENTER;
                    break;
                }
                ret = score;
                phase = PH_ROOTAFTER;
                break;
            case RR_ZW:
                if (score > alpha && score < beta) {
                    call_neg(L, fp, f, RR_FULL, depth - 1, -beta, -alpha, 1, mv, true, f.gives, false);
                    cur = L->P[1];
                    phase = PH_ENTER;
                    break;
                }
                // fall through
            default:
                ret = score;
                phase = PH_ROOTAFTER;
            }
        } while (0);
        RG_MEET(phase)
        RG_MARK(10)
        if (phase == PH_AFTER) do {  // a move of the main list has its score
            const int ply = f.ply;
            const u32 mv = f.cur;
            const int score = ret, us = cur.stm, depth = f.depth;
            const bool quiet = f.quiet;
            u16* tried = L->tried + f.base;
            if (score > f.best) { f.best = score; f.best_move = (u16)mv; }
            if (score > f.alpha) f.alpha = score;
            if (f.alpha < f.beta) {
                if (quiet) tried[f.ntq++] = (u16)mv;
                else if (is_capture(cur, mv)) tried[f.n - 1 - f.ntc++] = (u16)mv;
                f.idx++;
                phase = PH_NEXT;
                break;
            }
            int bonus = imin(154 * depth, 1132);
            if (g.capture) {
                if (!quiet && is_capture(cur, mv)) gravity(w[cap_at(g, cur, mv)], bonus);
                for (int i = 0; i < f.ntc; i++) gravity(w[cap_at(g, cur, tried[f.n - 1 - i])], -bonus);
            }
            if (quiet) {
                if (f.prev && g.counter) w[g.o_counter + (us << 12 | mfrom(f.prev) << 6 | mto(f.prev))] = (short)mv;
                if (L->kill[ply][0] != mv) { L->kill[ply][1] = L->kill[ply][0]; L->kill[ply][0] = (u16)mv; }
                u64 threats = g.threat ? f.thr_all : 0;
                int row = g.cont_bits ? cont_row(cur, f.prev) : -1;
                for (int i = -1; i < f.ntq; i++) {
                    u32 m = i < 0 ? mv : tried[i];
                    int d = i < 0 ? bonus : -bonus;
                    gravity(w[hist_at(g, us, threats, m)], d);
                    if (row >= 0) gravity(w[cont_at(g, row, kind_at(cur, mfrom(m)), mto(m))], d);
                }
            }
            ret = f.alpha;
            if (!f.ex) {
                if (!f.check) corr_update(g, w, RG_CORR, cur, depth, f.best, f.best_move, LOWER);
                tt_store(g, tt, L->age, cur.key, depth, to_tt(ret, ply), !f.check, f.raw, LOWER, f.best_move, f.tt_pv);
            }
            phase = PH_RETURN;
        } while (0);
        RG_GROUP_END
        RG_GROUP
        RG_MEET(phase)
        RG_MARK(11)
        if (phase == PH_ROOTAFTER) do {
            if (RG_LIMIT(rule, soft_rule)) L->RN[root_slot(L, f.n, f.cur)] += nodes - L->root_from;
            if (ret > f.best) { f.best = ret; f.best_move = f.cur; }
            if (ret > f.alpha) f.alpha = ret;
            f.idx++;
            phase = f.alpha >= f.beta || f.idx >= f.n ? PH_ROOTEND : PH_ROOTNEXT;
        } while (0);
        RG_MEET(phase)
        RG_MARK(12)
        if (phase == PH_ROOTEND) do {
            int s = f.best, bound = s <= f.alpha0 ? UPPER : s >= f.beta ? LOWER : EXACT;
            tt_store(g, tt, L->age, cur.key, f.depth, to_tt(s, 0), false, 0, bound, bound == UPPER ? 0 : f.best_move, true);
            phase = PH_ROOT;
            if (L->D >= 4 && s <= L->wa) { L->wa = imax(L->wa - 2 * PAR(TP_ASP), -INF); break; }
            if (L->D >= 4 && s >= L->wb) { L->wb = imin(L->wb + 2 * PAR(TP_ASP), INF); break; }
            L->before = L->best_score;
            L->best_score = s;
            L->stable = f.best_move && f.best_move != L->best_move ? 0 : L->stable + 1;
            if (f.best_move) {
                L->best_move = f.best_move;
                for (int i = 0; i < f.n; i++)
                    if (L->R[i] == f.best_move) { L->R[i] = L->R[0]; L->R[0] = f.best_move; break; }
            }
            L->completed = L->D;
        } while (0);
        RG_MEET(phase)
        RG_MARK(13)
        if (phase == PH_ROOT) do {  // the next iteration, or the same one with a wider window; L->D is the last depth done
            if (!f.n) {
                L->completed = 0;
                L->best_score = 0;
                L->res.score = f.known ? -MATE : 0;
                L->overflow = 4;  // no legal move: the score above stands
                finished = true;
                break;
            }
            if (L->D == L->completed) {
                if (L->D >= g.max_depth || (L->D && !L->plain && over_soft(L, RG_LIMIT(soft, soft_limit), RG_LIMIT(rule, soft_rule), f.n, nodes))) { finished = true; break; }
                L->D++;
                L->wa = -INF; L->wb = INF;
                if (L->D >= 4 && L->best_score > -INF) { L->wa = L->best_score - PAR(TP_ASP); L->wb = L->best_score + PAR(TP_ASP); }
            }
            f.alpha = f.alpha0 = L->wa; f.beta = L->wb; f.depth = (short)L->D;
            f.tt = tt_probe(g, tt, cur.key);
            f.tt_move = (u16)f.tt;
            phase = PH_ROOTORDER;
            f.check = f.known;
            if (f.check) { L->se[0] = NO_EVAL; break; }
            {
                CorrAt c;
                corr_index(g, cur, 0, c);
                c.eval = c.pad = 0;
                RG_CORR = c;
            }
            if (f.tt && e_eval(f.tt) != -32768) { f.raw = (short)e_eval(f.tt); f.passed = 1; }
#ifdef __METAL_VERSION__
            else {  // `passed` says that the value is here; else it is the next to arrive
                const int had = eval_find(g, w, cur.key);
                f.passed = had != NO_EVAL;
                if (f.passed) f.raw = (short)had;
                else { RG_ASK(0) waiting = true; }
            }
#else
            else { f.passed = 0; RG_WANT_EVAL(0, cur.key, PH_ROOTORDER, PH_ROOTORDER) }
#endif
        } while (0);
        RG_MEET(phase)
        RG_MARK(14)
        if (phase == PH_ROOTNEXT) do {
            f.cur = (u16)L->R[f.idx];
            L->root_from = nodes;
            f.test = 0;
            phase = PH_GO;
        } while (0);
        RG_GROUP_END
        RG_GROUP
        // the quiets are scored when the good captures are used up
        RG_MEET(phase)
        RG_MARK(15)
        if (phase == PH_NEXT && f.pending && !f.tt_pending && !f.ng) phase = PH_SCORE;
        RG_MEET(phase)
        RG_MARK(16)
#ifdef RG_HOT
        int quiets = 0;
#endif
        if ((allow & ALLOW_LISTS) && phase == PH_SCORE) do {  // the quiets: all pointless, or scored
            const int ply = f.ply;
            u32* list = L->Q + f.base;
            const int us = cur.stm;
            const bool main = f.pick == PK_MAIN;
            u64 threats = g.threat ? f.thr_all : 0;
            if (main && f.futile && f.idx > 0) {
                CheckInfo ci = check_info(cur);
                u32 ex = f.ex;
                bool special = false;
                QuadIn in;
                for (int i = 0; i < f.pending && !special; i++) {
                    const u32 m = in.next(list, i);
                    special = m == f.k0 || m == f.k1 || m == f.counter || m == ex || gives_check(cur, ci, m);
                }
                if (!special) {
                    f.pending = 0;
                    phase = PH_NEXT;
                    if (f.best <= -(MATE - 1000) || f.idx < lmp_limit(f.depth)) f.best = imax(f.best, futility_of(f, cur, par));
                    break;
                }
            }
#ifdef RG_HOT
            const Threats t = L->T[fp];
            Own& o = mate.t->o[mate.lane];
            o.q0 = cur.q0; o.q1 = cur.q1; o.q2 = cur.q2; o.blk = cur.blk;
            o.a = t.pawn; o.b = t.minor; o.c = t.rook; o.d = threats;
            o.k01 = (u32)f.k0 | (u32)f.k1 << 16; o.rest = (u32)f.counter | (u32)us << 16 | RG_SIDE_BIT(mate);
            o.base = f.base; o.second = f.base + room4(f.nu);
            o.row = main && g.cont_bits ? cont_row(cur, f.prev) : -1;
            quiets = f.pending;
            f.pending = 0;
            phase = PH_NEXT;
        } while (0);
        RG_MEET(quiets)
        RG_MARK(17)
        if (const int total = team_open(mate, quiets)) {
            RG_TEAM Team& t = *mate.t;
            t.first[mate.lane] = t.other[mate.lane] = 0;
            __syncwarp();
            for (int r = 0; r < total; r += 32) {
                const int i = r + (int)mate.lane;
                const bool on = i < total;
                bool good = false;
                int own = 0;
                u32 out = 0;
                if (on) {
                    own = team_owner(mate, i);
                    const Own& o = t.o[own];
                    const auto& its = RG_CFG_OF(o);
                    BPos p;
                    p.q0 = o.q0; p.q1 = o.q1; p.q2 = o.q2; p.blk = o.blk;
                    const u32 m = (mate.lanes + own / RG_GAP)->Q[o.base + i - t.begin[own]];
                    const short* tab = RG_TABLES_OF(mate, own, o);
                    const int us = o.rest >> 16 & 1, from = mfrom(m), to = mto(m), kind = kind_at(p, from), special = mkind(m);
                    const int h = tab[hist_at(its, us, o.d, m)], ch = !its.cont_bits || o.row < 0 ? 0 : tab[cont_at(its, o.row, kind, to)];
                    const bool k0 = m == (o.k01 & 0xffff), k1 = m == o.k01 >> 16, ctr = m == (o.rest & 0xffff);
                    int score = h + ch - 100 + (k0 ? 30000 : ctr ? 20000 : k1 ? 10000 : 0);
                    if (special == 6) score += 10;
                    else if (special >= 1 && special <= 4) score += piece_value(special);
                    const u64 lesser = kind == KNIGHT || kind == BISHOP ? o.a : kind == ROOK ? o.b : kind == QUEEN ? o.c : 0;
                    const int esc = bit_on(lesser, from) & ~bit_on(lesser, to) ? 8085 : 0;
                    good = k0 || k1 || ctr || h > 0 || ch > 0;
                    out = pack_quiet((good ? score : imax(score, h)) + esc, m);
                }
                const u32 goods = __ballot_sync(RG_ALL, good);
                u32 owned = 0;
                int at = 0;
                if (on) {  // both lists keep the order of generation
                    const int lo = imax(t.begin[own], r) - r, hi = imin(t.end[own], r + 32) - r;
                    owned = (hi == 32 ? RG_ALL : (1u << hi) - 1) & ~((1u << lo) - 1);
                    const u32 before = owned & ((1u << mate.lane) - 1);
                    at = good ? t.o[own].base + t.first[own] + __popc(before & goods) : t.o[own].second + t.other[own] + __popc(before & ~goods);
                    (mate.lanes + own / RG_GAP)->Q[at] = out;
                }
                __syncwarp();
                if (on && !(owned >> mate.lane >> 1)) { t.first[own] += __popc(owned & goods); t.other[own] += __popc(owned & ~goods); }
                __syncwarp();
            }
            if (quiets) { f.np = (u8)t.first[mate.lane]; f.nq = (u8)t.other[mate.lane]; }
            __syncwarp();
        }
#else
            const int count = f.pending;
            QuadIn in;
            QuadOut first = quad_out(list), rest = quad_out(list + room4(f.nu));
            int row = main && g.cont_bits ? cont_row(cur, f.prev) : -1;
            u64 own = side_of(cur, us);
            const Threats t = L->T[fp];
            u64 threatened = own & (((knights(cur) | bishops(cur)) & t.pawn) | (rooks(cur) & t.minor) | (queens(cur) & t.rook));
            for (int i = 0; i < count; i++) {
                const u32 m = in.next(list, i);
                int from = mfrom(m), to = mto(m), kind = kind_at(cur, from), special = mkind(m);
                int h = w[hist_at(g, us, threats, m)], ch = row < 0 ? 0 : w[cont_at(g, row, kind, to)];
                bool k0 = m == f.k0, k1 = m == f.k1, ctr = m == f.counter, refutation = k0 || k1 || ctr;
                int score = h + ch - 100 + (k0 ? 30000 : ctr ? 20000 : k1 ? 10000 : 0);
                if (special == 6) score += 10;
                else if (special >= 1 && special <= 4) score += piece_value(special);
                u64 lesser = kind == KNIGHT || kind == BISHOP ? t.pawn : kind == ROOK ? t.minor : kind == QUEEN ? t.rook : 0;
                int esc = (bit_on(threatened, from) & ~bit_on(lesser, to)) ? 8085 : 0;
                if (refutation || h > 0 || ch > 0) first.push(pack_quiet(score + esc, m));
                else rest.push(pack_quiet(imax(score, h) + esc, m));
            }
            first.finish();
            rest.finish();
            f.pending = 0; f.np = (u8)first.n; f.nq = (u8)rest.n;
            phase = PH_NEXT;
        } while (0);
#endif
        RG_GROUP_END
        RG_GROUP
        RG_MEET(phase)
        RG_MARK(18)
        if (phase == PH_NEXT) do {
            const int ply = f.ply;
            const bool main = f.pick == PK_MAIN;
            u32 mv = 0;
            int stage = SG_TT;
            if (f.tt_pending) { f.tt_pending = 0; mv = f.tt_move; }
            else if (f.ng) { mv = take_capture(L->A + f.tbase, 1, f.ng); f.ng--; stage = SG_GOOD; }
            else {
                if (f.pending) { phase = PH_SCORE; break; }
                if (f.np) { mv = take_quiet(L->Q + f.base, f.np); f.np--; stage = SG_PRIORITY; }
                else if (f.nq) { mv = take_quiet(L->Q + f.base + room4(f.nu), f.nq); f.nq--; stage = SG_QUIET; }
                else if (f.nb) { mv = take_capture(L->A + f.tbase + f.nt - 1, -1, f.nb); f.nb--; stage = SG_BAD; }
            }
            f.cur = (u16)mv;
            f.stage = (u8)stage;
            if (!main) {
                if (!mv) {
                    if (f.pick == PK_PROBCUT) { f.pick = PK_MAIN; phase = PH_GEN; break; }
                    ret = f.best == -INF ? f.alpha : f.best;
                    tt_store(g, tt, L->age, cur.key, 0, to_tt(ret, ply), !f.check, f.raw, ret <= f.alpha0 ? UPPER : EXACT,
                             f.best_move ? f.best_move : f.tt_move, false);
                    phase = PH_RETURN;
                    break;
                }
                f.test = f.pick == PK_PROBCUT || (f.pick == PK_QCAPS && stage == SG_TT);
                f.thr = f.pick == PK_PROBCUT ? f.beta + 223 - f.se : 0;
                phase = PH_GO;
                break;
            }
            if (!mv) {  // all moves done
                int best = f.best;
                phase = PH_RETURN;
                if (f.ex) { ret = best == -INF ? f.alpha : best; break; }
                int bound = best <= f.alpha0 ? UPPER : EXACT;
                if (!f.check) corr_update(g, w, RG_CORR, cur, f.depth, best, f.best_move, bound);
                tt_store(g, tt, L->age, cur.key, f.depth, to_tt(best, ply), !f.check, f.raw, bound, bound == UPPER ? 0 : f.best_move, f.tt_pv);
                ret = best;
                break;
            }
            u32 ex = f.ex;
            if (mv == ex) break;
            f.ext = 0;
            f.passed = 0;
            phase = PH_MOVE;
            u64 e = f.tt;
            if (g.singular && stage == SG_TT && !ex && (int)f.xs * 8 < 4 * ply && f.depth >= 7 && e_bound(e) != UPPER &&
                e_depth(e) >= f.depth - 3) {
                int s = from_tt(e_score(e), ply);
                if (iabs(s) < MATE - MAXP) {
                    int sb = s - PAR(TP_SEM) * f.depth / 16;
                    call_neg(L, fp, f, R_SE, (f.depth - 1) / 2 - f.check, sb - 1, sb, ply, f.prev, false, f.check, f.cut);
                    phase = PH_ENTER;
                }
            }
        } while (0);
        RG_MEET(phase)
        RG_MARK(19)
        if (phase == PH_MOVE) do {
            const u32 mv = f.cur;
            const int stage = f.stage, depth = f.depth, idx = f.idx;
            bool quiet = stage == SG_TT ? !(mkind(mv) == 4 || is_capture(cur, mv)) : stage == SG_PRIORITY || stage == SG_QUIET;
            bool exempt = quiet && (mv == f.k0 || mv == f.k1 || mv == f.counter);
            bool prunable = !f.check && f.beta - f.alpha <= 1;
            f.quiet = quiet; f.exempt = exempt;
            f.test = 0;
            phase = PH_NEXT;  // when the move is left out
            if (quiet && !exempt && prunable) {
                if (depth <= 3 && f.best > -(MATE - 1000) && idx >= lmp_limit(depth)) { f.nq = 0; break; }
                if (depth <= 8 && idx > 0 && !f.passed && futility_of(f, cur, par) <= f.alpha) { phase = PH_FUTILE; break; }
                if (idx > 0 && depth <= 8 && f.best > -(MATE - 1000)) {
                    bool safe = !(f.thr_all & (BIT(mfrom(mv)) | BIT(mto(mv))));
                    if (!safe) { f.test = 1; f.thr = -(PAR(TP_SEEQ) * depth * depth); }
                }
            }
            if (stage == SG_BAD && prunable && depth <= 6 && idx > 0 && f.best > -(MATE - 1000)) {
                int victim = kind_at(cur, mto(mv));
                bool trade = depth == 1 && kind_at(cur, mfrom(mv)) == ROOK && (victim == KNIGHT || victim == BISHOP);
                if (!trade) { f.test = 1; f.thr = -96 * depth - (g.capture ? w[cap_at(g, cur, mv)] : 0) / 64; }
            }
            phase = PH_GO;
        } while (0);
        RG_MEET(phase)
        RG_MARK(20)
        if ((allow & ALLOW_LISTS) && phase == PH_FUTILE) do {  // a quiet move too far below alpha: only a check can still matter
            const u32 mv = f.cur;
            phase = PH_NEXT;
                CheckInfo ci = check_info(cur);
                if (!gives_check(cur, ci, mv)) {
                    f.best = imax(f.best, futility_of(f, cur, par));
                    if (f.futile) {  // of the quiets left, only refutations and checks can still matter
                        f.futile = 0;
                        for (int list = 0; list < 2; list++) {
                            u32* q = L->Q + f.base + (list ? room4(f.nu) : 0);
                            const int n = list ? f.nq : f.np;
                            u64 keep[4] = {0, 0, 0, 0};
                            bool tie = false;
                            QuadIn in, again;
                            for (int i = 0; i < n; i++) {
                                const u32 v = in.next(q, i), m = quiet_move(v);
                                if (!(m == f.k0 || m == f.k1 || m == f.counter || gives_check(cur, ci, m))) continue;
                                for (int j = 0; j < i && !tie; j++) tie = ((keep[j >> 6] >> (j & 63)) & 1) && q[j] >> 15 == v >> 15;
                                keep[i >> 6] |= 1ul << (i & 63);
                            }
                            if (tie) continue;  // the list stays as it was
                            QuadOut out = quad_out(q);
                            for (int i = 0; i < n; i++) {
                                const u32 v = again.next(q, i);
                                if ((keep[i >> 6] >> (i & 63)) & 1) out.push(v);
                            }
                            out.finish();
                            const int kept = out.n;
                            if (list) f.nq = (u8)kept;
                            else f.np = (u8)kept;
                        }
                    }
                    break;
                }
            f.passed = 1;
            phase = PH_MOVE;
        } while (0);
        RG_GROUP_END
        RG_GROUP
        RG_MEET(phase)
        RG_MARK(21)
        if (phase == PH_GO) do {  // plays f.cur
            const int ply = f.ply;
            const u32 mv = f.cur;
            if (f.test && !see_ge(cur, mv, f.thr)) { phase = PH_NEXT; break; }
            BPos d;
            make(cur, mv, d);
            L->P[ply + 1] = d;
                    RG_KEEP_KEY(L->ngame + ply + 1, d.key) L->KT[L->ngame + ply + 1] = (u16)(d.key >> 48);
            if (RG_OPT & 16) {  // on their way while the steps up to PH_BODY run; nobody waits for these loads
                RG_TOUCH((const char*)(tt + (g.tt8 ? e8_set(d.key, g.tt8) * 4 : (u32)(d.key & ((1ul << g.tt_bits) - 1)) << 2)));
                RG_TOUCH((const char*)((const EvalPair*)(w + g.o_eval) + ((u32)d.key & g.eval_mask)));
            }
            const bool gives = in_check(d);
            f.gives = gives;
            phase = PH_ENTER;
            const int alpha = f.alpha, beta = f.beta, depth = f.depth, idx = f.idx;
            int est = -32768;
            if (g.lazy && f.mode != M_ROOT && !f.check) {
                const int won = mkind(mv) == 5 ? PAWN : kind_at(cur, mto(mv)), pk = promo_kind(mv);
                est = -(f.se + (won >= 0 ? piece_value(won) : 0) + (pk >= 0 ? piece_value(pk) - 100 : 0));
            }
            if (f.mode == M_ROOT) {
                const int red = idx >= 4 && depth >= 5;
                if (!idx) call_neg(L, fp, f, RR_FIRST, depth - 1, -beta, -alpha, 1, mv, true, gives, false);
                else call_neg(L, fp, f, red ? RR_RED : RR_ZW, depth - 1 - red, -alpha - 1, -alpha, 1, mv, true, gives, true);
            } else if (f.pick == PK_PROBCUT) call_qs(L, fp, f, R_PCQ, -(beta + 223), -(beta + 223) + 1, ply + 1, mv, gives);
            else if (f.pick != PK_MAIN) call_qs(L, fp, f, R_QS, -beta, -alpha, ply + 1, mv, gives);
            else if (!idx) call_neg(L, fp, f, R_FIRST, depth - 1 + f.ext, -beta, -alpha, ply + 1, mv, true, gives, beta - f.alpha0 <= 1 && !f.cut);
            else {
                phase = PH_REDUCE;
                if (f.quiet && !f.check && depth >= 3 && idx >= 3 && !gives) { RG_WANT_EVAL(ply + 1, d.key, PH_REDUCE, PH_REDUCE) }
                break;
            }
            f.est = (short)iclamp(est, -32768, 32767);
            cur = d;
        } while (0);
        RG_MEET(phase)
        RG_MARK(22)
        if (phase == PH_REDUCE && !waiting) do {
            const int ply = f.ply;
            const u32 mv = f.cur;
            const int depth = f.depth, idx = f.idx, us = cur.stm;
            const bool gives = f.gives, pv = f.beta - f.alpha0 > 1;
            int red = 0;
            if (f.quiet && !f.check && depth >= 3 && idx >= 3) {
#ifdef __METAL_VERSION__
                const int child = gives ? 0 : asked_child ? RG_ARRIVED(L->P[ply + 1].key) : eval_find(g, w, L->P[ply + 1].key);
                asked_child = false;
#else
                const int child = gives ? 0 : eval_find(g, w, L->P[ply + 1].key);
#endif
                int r = RG_LMR(imin(depth, 63) * 64 + imin(idx, 63));
                if (PAR(TP_FULL)) r += PAR(TP_FULL) * fullness(cur) / 22;
                if (depth >= 5 && idx >= 7) r += PAR(TP_EXTRA);
                if (gives) r -= 963;
                bool good = f.exempt;
                if (!good) {
                    good = w[hist_at(g, us, g.threat ? f.thr_all : 0, mv)] > 0;
                    if (!good && g.cont_bits) {
                        int row = cont_row(cur, f.prev);
                        good = row >= 0 && w[cont_at(g, row, kind_at(cur, mfrom(mv)), mto(mv))] > 0;
                    }
                }
                if (good) r -= PAR(TP_PRIO);
                if (f.cut) r += PAR(TP_CUT);
                if (f.tt_pv && !pv) r -= PAR(TP_TTPV);
                if (!f.improving) r += 304;
                if (!gives && -child > f.alpha - 13) r -= PAR(TP_CHILD);
                r += 512;
                r = r >= 0 ? r / 1024 : -((-r + 1023) / 1024);
                red = iclamp(r, 0, imax(depth - 2, 0));
            }
            call_neg(L, fp, f, red ? R_RED : R_ZW, imax(depth - 1 - red, 0), -f.alpha - 1, -f.alpha, ply + 1, mv, true, gives, red || !f.cut);
            cur = L->P[ply + 1];
            phase = PH_ENTER;
        } while (0);
        RG_GROUP_END
        RG_GROUP
        RG_MEET(phase)
        RG_MARK(23)
        if (phase == PH_ENTER) do {
            const int ply = f.ply;
            nodes++;
            if (nodes >= RG_LIMIT(limit, node_limit)) { finished = true; break; }
            if (ply >= RG_PLY || fp >= RG_FRAMES - 1) { L->overflow = 1; finished = true; break; }
            if (fp > L->max_fp) L->max_fp = fp;
            f.floor0 = f.qfloor0 = 0;
            f.n = 0; f.nu = f.nt = 0;
            phase = PH_RETURN;
            ret = 0;
            const int past = !(RG_OPT & 1) || cur.hm >= 100 ? 0 : past_scan(g, L, cur, ply, f.ex, f.alpha < 0);
            if (cur.hm >= 100) phase = f.known ? PH_FIFTY : PH_RETURN;  // mate outranks the claim
            else if (RG_OPT & 1 ? past & 1 : repeats(L, cur, ply)) {}
            else if (insufficient(cur)) { if (POPC(knights(cur)) == 2) phase = PH_KNIGHTS; }
            else if (RG_OPT & 1 ? past != 0 : f.alpha < 0 && upcoming(g, L, cur, ply, f.ex)) {
                ret = 0;
                if (f.beta > 0) {
                    f.alpha = 0;
                    if (f.mode == M_NEG) f.floor0 = 1;
                    else f.qfloor0 = 1;
                    phase = PH_BODY;
                }
            } else phase = PH_BODY;
        } while (0);
        RG_MEET(phase)
        RG_MARK(24)
        if (phase == PH_BODY) do {  // to the static evaluation; also a node handed on to quiescence
            const int ply = f.ply;
            int depth = f.depth, alpha = f.alpha, beta = f.beta;
            bool check = f.known != 0;  // whoever played the move has looked
            u32 ex = f.ex;
            f.check = check;
            if (f.mode == M_NEG) {
                depth += check;
                alpha = imax(alpha, -MATE + ply);
                beta = imin(beta, MATE - ply - 1);
                f.alpha = alpha; f.beta = beta;
                if (alpha >= beta) { ret = alpha; phase = PH_RETURN; break; }
                if (depth <= 0) {
                    if (!ex) f.mode = M_QS;
                    else depth = 1;
                }
                f.depth = (short)depth;
            }
            f.alpha0 = alpha;
#ifdef RG_TRACE  // the same lines as rd::Search::trace
            if (f.mode == M_NEG) fprintf(stderr, "n %d %d %d %d %llu %llu\n", ply, depth, alpha, beta, (unsigned long long)cur.key, (unsigned long long)nodes);
            else fprintf(stderr, "q %d %d %d %llu %llu\n", ply, alpha, beta, (unsigned long long)cur.key, (unsigned long long)nodes);
#endif
            u64 e = tt_probe(g, tt, cur.key);
            if (g.tt8 && !e && RG_FAR_SETS && f.mode == M_NEG && depth >= g.far_depth) e = tt8_probe(g.far, g.far_sets, cur.key);
            f.tt = e;
            f.tt_move = (u16)e;
            bool pv = beta - alpha > 1, cut = false;
            f.tt_pv = pv || (e >> 63);
            if (e) {
                bool usable = f.mode == M_QS || (!ex && !pv && e_depth(e) >= (!f.tt_move && depth >= 4 ? depth - 1 : depth));
                int s = from_tt(e_score(e), ply), b = e_bound(e);
                if (usable && (b == EXACT || (b == LOWER && s >= beta) || (b == UPPER && s <= alpha)) && e_fits(e, cur.hm)) {
                    ret = f.mode == M_QS && f.qfloor0 ? imax(s, 0) : s;
                    cut = true;
                }
            }
            if (cut) { phase = PH_RETURN; break; }
            f.best = f.qfloor0 ? 0 : -INF;
            f.best_move = 0;
            f.improving = 0;
            if (check) {
                if (f.mode == M_NEG) {
                    L->se[ply] = NO_EVAL;
                    if (!f.tt_move && depth >= 4) f.depth = (short)(depth - 1);
                    f.pick = PK_MAIN;
                } else f.pick = PK_QEVADE;
                phase = PH_GEN;
                break;
            }
            {
                CorrAt c;
                corr_index(g, cur, f.prev, c);
                c.eval = c.pad = 0;
                RG_CORR = c;
            }
            if (e && e_eval(e) != -32768) { f.raw = (short)e_eval(e); phase = PH_EVALED; }
            else if (g.lazy && f.est != -32768 && !pv && !ex && (f.mode == M_QS || depth <= 3) && f.est - g.lazy -
                     (f.mode == M_QS ? 0 : depth == 1 ? 43 : depth == 2 ? 82 : 257) >= beta && beta > -MATE + 1000) {
                ret = f.est;  // far above the window: taken as it is
                phase = PH_RETURN;
            } else if (g.lazy && f.est != -32768 && !pv && !ex && (f.mode == M_QS || depth <= 2) && f.est + g.lazy +
                       (f.mode == M_QS ? 0 : depth == 1 ? 117 : 226) <= alpha) {
                f.mode = M_QS;  // far below it: only captures can help, the guess stands in for the evaluation
                f.raw = -32768;
                f.se = f.est;
                f.best = imax(f.best, f.est);
                f.pick = PK_QCAPS;
                phase = PH_GEN;
            } else {
                const int had = eval_find(g, w, cur.key);
                if (had != NO_EVAL) { f.raw = (short)had; phase = PH_EVALED; }
                else { RG_ASK(ply) phase = PH_EVALWAIT; waiting = true; }
            }
        } while (0);
        RG_MEET(phase)
        RG_MARK(25)
        if ((allow & ALLOW_ROOT) && phase == PH_KNIGHTS) do {
            const int ply = f.ply;
            ret = two_knights(cur, f.ply, buf);
            phase = PH_RETURN;
        } while (0);
        RG_GROUP_END
    }
    RG_MARK(26)
#undef RG_MARK
#undef RG_WANT_EVAL
#undef RG_ASK
#undef RG_MEET
#undef RG_GROUP
#undef RG_GROUP_END
#ifdef RG_HOT
    if (idle) return 0;
    if (phase == PH_COUNT) phase = held;
    if (finished) hot.at[(HOT - 1) * 32] = make_int4(0, PH_COUNT, 0, 0);
    else hot_store(hot, f, cur, fp, phase, ret, nodes);
#else
    L->F[fp] = f;
    L->fp = fp; L->phase = phase; L->ret = ret; L->nodes = nodes;
#endif
    if (finished) {
        L->res.move = L->best_move;
        if (L->overflow != 4) L->res.score = L->completed > 0 ? L->best_score : 0;
        L->res.nodes = nodes;
        L->res.depth = L->completed;
    }
    return finished ? 1 : waiting ? 2 : 0;
}
}  // namespace rg
