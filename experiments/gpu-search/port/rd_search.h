// Rustduck's one-thread search (engine e9f66702) in C++, for fixed nodes or depth with every table empty at
// the start of each search. A translation of src/search.rs, tt.rs and the picker; board, move generation,
// SEE and the net are Rustduck's own through bridge_prim.rs. Time management, tablebases, threads and UCI
// are left out. Pawn history is off in the engine's defaults and is not translated.
#pragma once
#include <dlfcn.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace rd {
typedef uint16_t Move;  // from | to<<6 | kind<<12 | 0x8000; kind 1-4 promotion N-Q, 5 en passant, 6 castle; 0 none
typedef uint64_t u64;
struct State {
    u64 pieces[2][6], occ[2];
    uint8_t squares[64];  // 0 empty, else 1 + colour * 6 + kind
    uint32_t stm, halfmove;
};
struct Prim {
    void* ctx;
#define RD_FN(ret, name, ...) ret (*name)(__VA_ARGS__);
    RD_FN(void*, p_new)
    RD_FN(u64, p_set, void*, const char*)
    RD_FN(void, p_state, const void*, State*)
    RD_FN(uint32_t, p_gen, void*, uint32_t, u64, Move*)
    RD_FN(u64, p_make, void*, Move, u64)
    RD_FN(void, p_undo, void*)
    RD_FN(u64, p_null, void*, u64)
    RD_FN(void, p_unnull, void*)
    RD_FN(uint32_t, p_in_check, const void*)
    RD_FN(int, p_see, const void*, Move)
    RD_FN(uint32_t, p_see_ge, const void*, Move, int)
    RD_FN(int, p_eval, const void*)
    RD_FN(int, p_eval_for_side, const void*)
    RD_FN(void, p_threats, const void*, u64*)
    RD_FN(uint32_t, p_gives_check, const void*, Move)
    RD_FN(uint32_t, p_upcoming, const void*, const u64*, size_t, u64, size_t, Move)
    RD_FN(uint32_t, p_insufficient, const void*)
    RD_FN(uint32_t, p_stalemated, void*)
#undef RD_FN
    explicit Prim(const char* path) {
        void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!h) throw std::runtime_error(dlerror());
#define RD_SYM(name)                                                  \
    name = reinterpret_cast<decltype(name)>(dlsym(h, "rd_" #name));   \
    if (!name) throw std::runtime_error("bridge lacks rd_" #name);
        RD_SYM(p_new) RD_SYM(p_set) RD_SYM(p_state) RD_SYM(p_gen) RD_SYM(p_make) RD_SYM(p_undo) RD_SYM(p_null)
        RD_SYM(p_unnull) RD_SYM(p_in_check) RD_SYM(p_see) RD_SYM(p_see_ge) RD_SYM(p_eval) RD_SYM(p_eval_for_side)
        RD_SYM(p_threats) RD_SYM(p_gives_check) RD_SYM(p_upcoming) RD_SYM(p_insufficient) RD_SYM(p_stalemated)
#undef RD_SYM
        ctx = p_new();
    }
};

// ---- constants (search.rs, tunables.rs, SearchParams defaults) ----
constexpr int MATE = 30000, INF = 1000000, MAX_PLY = 128, NO_EVAL = INT32_MIN;
constexpr int TB_WIN_BOUND = MATE - 1000;
constexpr int HISTORY_MAX = 16384, RD_CORR_SIZE = 1 << 14, CORR_EVAL_BOUND = MATE - 2 * MAX_PLY - 1;
constexpr int RFP_MAX_DEPTH = 7, PROBCUT_REDUCTION = 3, LMR_ONE = 1024;
constexpr int futility_margin_d1 = 78, rfp_d1 = 43, rfp_d2 = 82, rfp_d3 = 257, rfp_deep_step = 91;
constexpr int null_base = 4, null_div = 4, escape_bonus = 8085, lmp_d1 = 6, lmp_d2 = 9, lmp_d3 = 13;
constexpr int lmr_cut_node = 2, se_negative_extension = 1, lmr_min_depth = 3, lmr_min_index = 3;
constexpr int lmr_extra_depth = 5, lmr_extra_index = 7, rule50_div = 180;
constexpr int se_min_depth = 7, se_margin_16 = 32, se_slack = 3, se_verify_offset = 1, se_path_x4 = 8;
constexpr int probcut_margin = 223, see_quiet_margin = 19, see_capture_margin = 96, aspiration_window = 30;
constexpr int history_mul = 160, history_max_bonus = 1132, lmr_table_div = 1882, lmr_table_base = 500;
constexpr int lmr_extra = 1143, lmr_check = 963, lmr_priority = 1205, lmr_child_eval = 1056, lmr_child_margin = 13;
constexpr int lmr_round = 512, razor_d1 = 117, razor_d2 = 226, nmp_margin = 7, lmr_not_improving = 295;
constexpr int tt_pv_lmr = 1024, futility_max_depth = 8, see_quiet_max_depth = 8, see_capture_max_depth = 6;
constexpr int probcut_min_depth = 5, iir_min_depth = 4, widen_mul = 2, corr_limit = 1107, corr_div = 5;
constexpr int capture_history_div = 8, capture_see_div = 64;
constexpr int PIECE_VALUE[6] = {100, 320, 330, 500, 900, 20000};

inline int mfrom(Move m) { return m & 63; }
inline int mto(Move m) { return (m >> 6) & 63; }
inline int mkind(Move m) { return (m >> 12) & 7; }
inline int promo_kind(Move m) { int k = mkind(m); return k >= 1 && k <= 4 ? k : -1; }

// ---- transposition table (tt.rs): 16 MB, buckets of four ----
enum Bound { EXACT = 0, LOWER = 1, UPPER = 2 };
struct TTEntry {
    int depth, score, static_eval, bound;
    Move best;
    bool pv;
    bool mate_fits_clock(uint32_t clock) const {
        int s = std::abs(score);
        return s < MATE - 1000 || MATE - s <= 100 - (int)clock;
    }
};
struct TT {
    struct Slot { u64 key, data; };
    std::vector<Slot> slots;
    size_t mask = 0;
    int age = 0;
    std::vector<uint32_t> used;  // buckets written since the last clear
    explicit TT(int bits) {
        size_t n = (size_t)1 << bits;  // 16 MB is 18 bits
        slots.assign(n * 4, {0, 0});
        mask = n - 1;
    }
    void clear() {
        for (uint32_t b : used)
            for (int i = 0; i < 4; ++i) slots[b * 4 + i] = {0, 0};
        used.clear();
        age = 0;
    }
    static int depth_of(u64 d) { return (int)((d >> 49) & 0xff) - 1; }
    bool probe(u64 key, TTEntry& e) const {
        const Slot* b = &slots[(key & mask) * 4];
        for (int i = 0; i < 4; ++i) {
            u64 d = b[i].data;
            if ((b[i].key ^ d) == key && depth_of(d) >= 0) {
                e.depth = depth_of(d);
                e.score = (int16_t)((d >> 17) & 0xffff);
                e.static_eval = (int16_t)((d >> 33) & 0xffff);
                e.bound = (int)((d >> 57) & 3);
                if (e.bound == 3) e.bound = EXACT;
                e.best = (d & 0x1ffff & 0xffff) ? (Move)d : 0;
                e.pv = d >> 63;
                return true;
            }
        }
        return false;
    }
    void store(u64 key, int depth, int score, bool has_eval, int static_eval, int bound, Move best, bool pv) {
        uint32_t bi = (uint32_t)(key & mask);
        Slot* b = &slots[bi * 4];
        int victim = 0, victim_value = INT32_MAX;
        u64 victim_data = 0;
        bool same = false;
        for (int i = 0; i < 4; ++i) {
            u64 d = b[i].data;
            int di = depth_of(d);
            if (di < 0) {
                if (victim_value > INT32_MIN) { victim = i; victim_data = d; victim_value = INT32_MIN; }
                continue;
            }
            if ((b[i].key ^ d) == key) { victim = i; victim_data = d; same = true; break; }
            int rel = (age - (int)((d >> 59) & 15)) & 15;
            int value = di - 10 * rel;
            if (value < victim_value) { victim = i; victim_data = d; victim_value = value; }
        }
        int cd = depth < 0 ? 0 : depth > 254 ? 254 : depth;
        if (same && bound != EXACT && (int)((victim_data >> 59) & 15) == age && cd + 4 <= depth_of(victim_data)) return;
        if (same && !best) best = (victim_data & 0xffff) ? (Move)victim_data : 0;
        pv = pv || (same && (victim_data >> 63));
        int sc = score < -32767 ? -32767 : score > 32767 ? 32767 : score;
        int se = has_eval ? (static_eval < -32768 ? -32768 : static_eval > 32767 ? 32767 : static_eval) : -32768;
        u64 data = (u64)best | ((u64)(uint16_t)sc << 17) | ((u64)(uint16_t)se << 33) | ((u64)(cd + 1) << 49) |
                   ((u64)bound << 57) | ((u64)(age & 15) << 59) | ((u64)pv << 63);
        b[victim] = {key ^ data, data};
        used.push_back(bi);
    }
};
inline int score_to_tt(int s, int ply) { return s >= MATE - 1000 ? s + ply : s <= -MATE + 1000 ? s - ply : s; }
inline int score_from_tt(int s, int ply) { return s >= MATE - 1000 ? s - ply : s <= -MATE + 1000 ? s + ply : s; }

// ---- per-search tables ----
struct Tables {
    int16_t history[2][2][2][64][64];
    Move counter[2][64][64];
    int16_t cont[768][6][64];
    int16_t capture[2][6][64][6];
    int16_t corr[2][4][RD_CORR_SIZE];
    int16_t corr_cont[2][768];
};

inline void gravity(int16_t& h, int delta) {
    delta = delta < -HISTORY_MAX ? -HISTORY_MAX : delta > HISTORY_MAX ? HISTORY_MAX : delta;
    int v = h;
    h = (int16_t)(v + delta - v * std::abs(delta) / HISTORY_MAX);
}

static const u64 CK_MUL[2][6] = {
    {0x04ABCDAB2DBC1C77ull, 0x21709310D5842321ull, 0xEB4995A65D3437A3ull, 0xE9686BEFA32F445Full, 0x753B4FAC0276969Bull, 0x83EEEB6E10D13959ull},
    {0x1854234621EBEA3Bull, 0x64374F030C657BB7ull, 0x8D6E3FF40D57462Full, 0x99A4FA061C160B2Bull, 0x07F4651D4E08B4EFull, 0xE2D49E4A4CAE7BE7ull},
};

struct CorrIdx {
    bool valid = false;
    int stm = 0, slot[4] = {0, 0, 0, 0}, cont = -1;
};

struct Maps { u64 pawn = 0, minor = 0, rook = 0, all = 0, pawn_attacks = 0; };

enum Stage { STAGE_TT, GOOD_CAPTURE, PRIORITY_QUIET, QUIET, BAD_CAPTURE };
struct Scored { Move mv; int score; };

// The first of the highest scores is taken and the last entry fills the gap.
inline Move take_best(std::vector<Scored>& list) {
    size_t best = 0;
    for (size_t i = 1; i < list.size(); ++i)
        if (list[i].score > list[best].score) best = i;
    Move m = list[best].mv;
    list[best] = list.back();
    list.pop_back();
    return m;
}

struct Picker {
    Move tt_move = 0;
    bool tt_yielded = false;
    std::vector<Scored> good, bad, priority, quiets;
    std::vector<Move> unscored;
    u64 threats = 0, threatened = 0;
    Maps maps;
    Move killers[2] = {0, 0}, counter = 0, prev = 0;
};

// Reductions of Rustduck's state, for measuring what each is worth. The defaults are the engine's.
struct Options {
    int tt_bits = 18;    // buckets of four 16-byte entries
    int cont_bits = -1;  // continuation history: -1 full (768x6x64), 0 none, else hashed into 2^bits
    int corr_bits = 14;  // correction tables: 2^bits entries each, 0 none
    bool counter = true, capture = true, threat = true, singular = true, probcut = true;
};

struct Search {
    Prim& api;
    Options opt;
    std::vector<int16_t> small_cont;
    State st;
    TT tt;
    Tables* t;
    u64 nodes = 0, node_limit = ~0ull;
    bool stop = false;
    size_t null_idx = 0;
    Move killers[MAX_PLY][2];
    uint8_t se_ext[MAX_PLY];
    Move excluded[MAX_PLY];
    int static_evals[MAX_PLY];
    int lmr_table[64][64];
    std::vector<u64> rep;
    bool trace = false;

    explicit Search(Prim& api, const Options& o = {}) : api(api), opt(o), tt(o.tt_bits), t((Tables*)calloc(1, sizeof(Tables))) {
        small_cont.assign(o.cont_bits > 0 ? (size_t)1 << o.cont_bits : 1, 0);
        for (int d = 0; d < 64; ++d)
            for (int m = 0; m < 64; ++m) {
                lmr_table[d][m] = 0;
                if (d && m) {
                    double div = lmr_table_div / 1000.0, base = lmr_table_base / 1000.0;
                    lmr_table[d][m] = (int)(ln(d) * ln(m) / div + base);
                }
            }
    }
    ~Search() { free(t); }
    static double ln(int n) {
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

    // ---- board ----
    void sync() { api.p_state(api.ctx, &st); }
    u64 make(Move m, u64 key) { u64 k = api.p_make(api.ctx, m, key); sync(); return k; }
    void undo() { api.p_undo(api.ctx); sync(); }
    bool in_check() const { return api.p_in_check(api.ctx); }
    int piece_on(int sq) const { return st.squares[sq] ? st.squares[sq] - 1 : -1; }  // colour * 6 + kind
    int kind_on(int sq) const { return st.squares[sq] ? (st.squares[sq] - 1) % 6 : -1; }
    void generate(bool captures, u64 threats, std::vector<Move>& out) {
        out.resize(256);
        out.resize(api.p_gen(api.ctx, captures, threats, out.data()));
    }
    bool is_capture(Move m) const { return mkind(m) == 5 || st.squares[mto(m)]; }
    bool is_tactical(Move m) const { return mkind(m) == 4 || is_capture(m); }
    int see(Move m) const { return api.p_see(api.ctx, m); }
    bool see_ge(Move m, int thr) const { return api.p_see_ge(api.ctx, m, thr); }

    bool should_stop() {
        if (stop) return true;
        if (nodes >= node_limit) { stop = true; return true; }
        return false;
    }

    // ---- correction history ----
    CorrIdx corr_index(Move prev) const {
        CorrIdx c;
        c.valid = true;
        u64 h[2][6];
        for (int col = 0; col < 2; ++col)
            for (int k = 0; k < 6; ++k) {
                u64 b = st.pieces[col][k];
                h[col][k] = (b ^ (b >> 29)) * CK_MUL[col][k];
            }
        u64 wminor = h[0][1] ^ h[0][2], bminor = h[1][1] ^ h[1][2];
        u64 wmajor = h[0][3] ^ h[0][4], bmajor = h[1][3] ^ h[1][4];
        u64 keys[4] = {h[0][0] ^ h[1][0], wminor ^ wmajor ^ h[0][5], bminor ^ bmajor ^ h[1][5],
                       wminor ^ bminor ^ h[0][5] ^ h[1][5]};
        c.stm = st.stm;
        for (int k = 0; k < 4; ++k) c.slot[k] = opt.corr_bits ? (int)(keys[k] >> (64 - opt.corr_bits)) : 0;
        if (prev && st.squares[mto(prev)]) c.cont = piece_on(mto(prev)) * 64 + mto(prev);
        return c;
    }
    int corr_apply(const CorrIdx& c, int raw) const {
        static const int weights[4] = {59, 50, 50, 47};
        if (!opt.corr_bits) return std::clamp(raw, -CORR_EVAL_BOUND, CORR_EVAL_BOUND);
        int sum = 0;
        for (int k = 0; k < 4; ++k) sum += weights[k] * t->corr[c.stm][k][c.slot[k]];
        if (c.cont >= 0) sum += 42 * t->corr_cont[c.stm][c.cont];
        return std::clamp(raw + (sum >> 10), -CORR_EVAL_BOUND, CORR_EVAL_BOUND);
    }
    void update_correction(const CorrIdx& c, int depth, int best, Move best_move, int corr_eval, int bound) {
        if (std::abs(best) >= 25000 - MAX_PLY) return;  // tablebase win range
        if (best_move && (promo_kind(best_move) >= 0 || is_capture(best_move))) return;
        if (bound == LOWER && best <= corr_eval) return;
        if (bound == UPPER && best >= corr_eval) return;
        int bonus = std::clamp((best - corr_eval) * depth / corr_div, -corr_limit / 4, corr_limit / 4);
        auto grav = [&](int16_t& e) {
            int v = e;
            e = (int16_t)std::clamp(v + bonus - v * std::abs(bonus) / corr_limit, -corr_limit, corr_limit);
        };
        for (int k = 0; k < 4; ++k) grav(t->corr[c.stm][k][c.slot[k]]);
        if (c.cont >= 0) grav(t->corr_cont[c.stm][c.cont]);
    }

    int scale_eval(int raw) const {
        int clock = std::min((int)st.halfmove, 100);
        return raw * (rule50_div - clock) / rule50_div;
    }
    static int tt_refine(bool hit, const TTEntry& e, int se, int ply) {
        if (!hit) return se;
        int s = score_from_tt(e.score, ply);
        if (std::abs(s) < MATE - 1000) {
            if (e.bound == LOWER) se = std::max(se, s);
            else if (e.bound == UPPER) se = std::min(se, s);
            else se = s;
        }
        return se;
    }

    // ---- histories ----
    static int threat_from(u64 threats, Move m) { return (threats >> mfrom(m)) & 1; }
    static int threat_to(u64 threats, Move m) { return (threats >> mto(m)) & 1; }
    int16_t& hist_ref(int side, u64 threats, Move m) {
        return t->history[side][threat_from(threats, m)][threat_to(threats, m)][mfrom(m)][mto(m)];
    }
    int cont_row(Move prev) const {
        if (!prev || !st.squares[mto(prev)]) return -1;
        return piece_on(mto(prev)) * 64 + mto(prev);
    }
    int16_t& cont_ref(int row, int kind, int to) {
        if (opt.cont_bits < 0) return t->cont[row][kind][to];
        uint32_t i = (uint32_t)(row * 384 + kind * 64 + to) * 0x9E3779B1u >> (32 - opt.cont_bits);
        return small_cont[i];
    }
    int mover_kind(Move m) const { return std::max(kind_on(mfrom(m)), 0); }
    int cont_score(Move prev, Move m) {
        int row = cont_row(prev);
        return row < 0 || !opt.cont_bits ? 0 : cont_ref(row, mover_kind(m), mto(m));
    }
    void cont_delta(Move prev, Move m, int delta) {
        int row = cont_row(prev);
        if (row >= 0 && opt.cont_bits) gravity(cont_ref(row, mover_kind(m), mto(m)), delta);
    }
    int16_t& capture_ref(int side, Move m) {
        int mover = std::max(kind_on(mfrom(m)), 0);
        int victim = mkind(m) == 5 ? 0 : std::max(kind_on(mto(m)), 0);
        return t->capture[side][mover][mto(m)][victim];
    }

    Maps threat_maps() const {
        u64 v[5];
        api.p_threats(api.ctx, v);
        return {v[0], v[1], v[2], v[3], v[4]};
    }
    u64 threatened_pieces(const Maps& m) const {
        const u64* p = st.pieces[st.stm];
        return ((p[1] | p[2]) & m.pawn) | (p[3] & m.minor) | (p[4] & m.rook);
    }
    static u64 by_lesser(const Maps& m, int kind) {
        return kind == 1 || kind == 2 ? m.pawn : kind == 3 ? m.minor : kind == 4 ? m.rook : 0;
    }

    // ---- picker ----
    static int capture_stage_score(int victim, int attacker, int see_score) {
        if (see_score >= 0) return (victim * 16 + see_score) * 1024 - std::min(attacker, 1023);
        return see_score * 16 + victim - attacker;
    }
    // maps == nullptr: captures-only picking (quiescence out of check, probcut)
    void picker_new(Picker& p, Move tt_move, Move counter, Move prev, const Move killers[2], const Maps* maps,
                    const std::vector<Move>& moves) {
        bool captures_only = !maps;
        if (maps) p.maps = *maps;
        int side = st.stm;
        p.threats = opt.threat ? p.maps.all : 0;
        p.threatened = threatened_pieces(p.maps);
        p.killers[0] = killers[0];
        p.killers[1] = killers[1];
        p.counter = counter;
        p.prev = prev;
        u64 them = st.occ[side ^ 1];
        std::vector<Move> tactical;
        bool found = false;
        for (Move m : moves) {
            if (tt_move && m == tt_move) { found = true; continue; }
            bool tac = ((them >> mto(m)) & 1) || mkind(m) == 4 || mkind(m) == 5;
            (tac ? tactical : p.unscored).push_back(m);
        }
        if (found) p.tt_move = tt_move;
        u64 lost[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (captures_only) {
            u64 guarded = threat_maps().pawn_attacks;
            const u64* v = st.pieces[side ^ 1];
            lost[1] = guarded & v[0];
            lost[2] = lost[1];
            lost[3] = guarded & (v[0] | v[1] | v[2]);
            lost[4] = guarded & (v[0] | v[1] | v[2] | v[3]);
        }
        for (Move m : tactical) {
            if ((lost[mover_kind(m)] >> mto(m)) & 1) continue;
            int s = see(m);
            if (captures_only && s < 0) continue;
            int victim = mkind(m) == 5 ? PIECE_VALUE[0] : st.squares[mto(m)] ? PIECE_VALUE[kind_on(mto(m))] : 0;
            int attacker = st.squares[mfrom(m)] ? PIECE_VALUE[kind_on(mfrom(m))] : PIECE_VALUE[0];
            int score = capture_stage_score(victim, attacker, s) +
                        (captures_only || !opt.capture ? 0 : capture_ref(side, m) / capture_history_div);
            (s >= 0 ? p.good : p.bad).push_back({m, score});
        }
    }
    void score_quiets(Picker& p) {
        int side = st.stm, row = cont_row(p.prev);
        for (Move m : p.unscored) {
            int from = mfrom(m), to = mto(m), kind = mover_kind(m);
            int h = hist_ref(side, p.threats, m);
            int ch = row < 0 || !opt.cont_bits ? 0 : cont_ref(row, kind, to);
            bool k0 = m == p.killers[0], k1 = m == p.killers[1], counter = m == p.counter;
            int score = h + ch - PIECE_VALUE[0];
            bool refutation = k0 || k1 || counter;
            int pk = promo_kind(m);
            if (refutation || pk >= 0 || mkind(m) == 5 || mkind(m) == 6) {
                if (k0) score += 30000;
                else if (counter) score += 20000;
                else if (k1) score += 10000;
                if (mkind(m) == 6) score += 10;
                if (pk >= 0) score += PIECE_VALUE[pk];
            }
            u64 lesser = by_lesser(p.maps, kind);
            int esc = escape_bonus * (int)((p.threatened >> from) & ~(lesser >> to) & 1);
            bool priority = refutation || h > 0 || ch > 0;
            (priority ? p.priority : p.quiets).push_back({m, (priority ? score : std::max(score, h)) + esc});
        }
        p.unscored.clear();
    }
    bool picker_next(Picker& p, Move& mv, Stage& stage) {
        if (!p.tt_yielded) {
            p.tt_yielded = true;
            if (p.tt_move) { mv = p.tt_move; stage = STAGE_TT; return true; }
        }
        if (!p.good.empty()) { mv = take_best(p.good); stage = GOOD_CAPTURE; return true; }
        if (!p.unscored.empty()) score_quiets(p);
        if (!p.priority.empty()) { mv = take_best(p.priority); stage = PRIORITY_QUIET; return true; }
        if (!p.quiets.empty()) { mv = take_best(p.quiets); stage = QUIET; return true; }
        if (!p.bad.empty()) { mv = take_best(p.bad); stage = BAD_CAPTURE; return true; }
        return false;
    }
    template <class Keep>
    static void retain(std::vector<Scored>& list, Keep keep) {
        std::vector<Scored> kept;
        for (const auto& e : list)
            if (keep(e.mv)) kept.push_back(e);
        for (size_t n = 0; n < kept.size(); ++n)
            for (size_t b = 0; b < n; ++b)
                if (kept[n].score == kept[b].score) return;  // a tie leaves the list as it was
        list = kept;
    }

    // ---- draws ----
    static bool is_repetition(const std::vector<u64>& r, u64 key, uint32_t clock) {
        if (r.size() < 3 || clock < 4) return false;
        size_t idx = r.size() - 3, remaining = clock;
        for (;;) {
            if (r[idx] == key) return true;
            if (idx < 2 || remaining < 2) return false;
            idx -= 2;
            remaining -= 2;
        }
    }
    bool upcoming_repetition(u64 key, int ply) {
        size_t max_back = rep.size() - 1 - null_idx;
        Move ex = ply < MAX_PLY ? excluded[ply] : 0;
        return api.p_upcoming(api.ctx, rep.data(), rep.size(), key, max_back, ex);
    }
    int fifty_move_score(int ply) {
        if (in_check()) {
            std::vector<Move> moves;
            generate(false, 0, moves);
            if (moves.empty()) return -MATE + ply;
        }
        return 0;
    }
    int insufficient_score(int ply) {
        u64 knights = st.pieces[0][1] | st.pieces[1][1];
        if (__builtin_popcountll(knights) != 2) return 0;
        std::vector<Move> moves, replies;
        generate(false, 0, moves);
        if (moves.empty()) return in_check() ? -MATE + ply : 0;
        if (!st.pieces[st.stm][1]) return 0;
        for (Move m : moves) {
            make(m, 0);
            bool mate = in_check();
            if (mate) {
                generate(false, 0, replies);
                mate = replies.empty();
            }
            undo();
            if (mate) return MATE - ply - 1;
        }
        return 0;
    }

    // ---- quiescence ----
    int quiescence(int alpha, int beta, u64 key, int ply, int handoff_in_check, Move prev) {
        bool handoff = handoff_in_check >= 0;
        if (!handoff) nodes++;
        if (should_stop()) return 0;
        int floor = -INF;
        if (!handoff) {
            if (st.halfmove >= 100) return fifty_move_score(ply);
            if (is_repetition(rep, key, st.halfmove)) return 0;
            if (ply > 0 && api.p_insufficient(api.ctx)) return insufficient_score(ply);
            if (ply > 0 && alpha < 0 && upcoming_repetition(key, ply)) {
                alpha = 0;
                floor = 0;
                if (alpha >= beta) return alpha;
            }
        }
        if (trace) fprintf(stderr, "q %d %d %d %llu %llu\n", ply, alpha, beta, (unsigned long long)key, (unsigned long long)nodes);
        int alpha_orig = alpha;
        TTEntry e{};
        bool hit = tt.probe(key, e);
        Move tt_move = 0;
        if (hit) {
            tt_move = e.best;
            if (e.depth >= 0) {
                int s = score_from_tt(e.score, ply);
                if (e.bound == EXACT && e.mate_fits_clock(st.halfmove)) return std::max(s, floor);
                if (e.bound == LOWER && s >= beta && e.mate_fits_clock(st.halfmove)) return std::max(s, floor);
                if (e.bound == UPPER && s <= alpha && e.mate_fits_clock(st.halfmove)) return std::max(s, floor);
            }
        }
        bool check = handoff ? handoff_in_check != 0 : in_check();
        Move best_move = 0;
        CorrIdx corr;
        bool has_eval = !check;
        int raw = 0, static_eval = 0;
        if (has_eval) {
            corr = corr_index(prev);
            raw = hit && e.static_eval != -32768 ? e.static_eval : api.p_eval(api.ctx);
            static_eval = tt_refine(hit, e, corr_apply(corr, scale_eval(raw)), ply);
        }
        int best = floor;
        if (has_eval) {
            if (static_eval >= beta) {
                if (api.p_stalemated(api.ctx)) return 0;
                return static_eval;
            }
            best = std::max(best, static_eval);
            if (static_eval > alpha) alpha = static_eval;
        }
        std::vector<Move> moves;
        generate(!check, 0, moves);
        if (moves.empty()) {
            if (check) return -MATE + ply;
            if (api.p_stalemated(api.ctx)) return 0;
            return best;
        }
        Picker picker;
        Maps maps;
        if (check) maps = threat_maps();
        Move none[2] = {0, 0};
        picker_new(picker, tt_move, 0, 0, none, check ? &maps : nullptr, moves);
        Move mv;
        Stage stage;
        while (picker_next(picker, mv, stage)) {
            if (!check && stage == STAGE_TT && !see_ge(mv, 0)) continue;
            u64 child = make(mv, key);
            rep.push_back(child);
            int score = -quiescence(-beta, -alpha, child, ply + 1, -1, mv);
            rep.pop_back();
            undo();
            if (stop) return 0;
            if (score >= beta) {
                tt.store(key, 0, score_to_tt(score, ply), has_eval, raw, LOWER, mv, false);
                return score;
            }
            best = std::max(best, score);
            if (score > alpha) {
                alpha = score;
                best_move = mv;
            }
        }
        if (best == -INF) best = alpha;
        int bound = best <= alpha_orig ? UPPER : EXACT;
        tt.store(key, 0, score_to_tt(best, ply), has_eval, raw, bound, best_move ? best_move : tt_move, false);
        return best;
    }

    // ---- negamax ----
    int negamax(int depth, int alpha, int beta, int ply, u64 key, Move prev, bool allow_null, int known_check,
                bool cut_node) {
        nodes++;
        if (should_stop()) return 0;
        if (ply >= MAX_PLY - 1) return api.p_eval_for_side(api.ctx);
        if (st.halfmove >= 100) return fifty_move_score(ply);
        if (is_repetition(rep, key, st.halfmove)) return 0;
        if (api.p_insufficient(api.ctx)) return insufficient_score(ply);
        int floor = -INF;
        if (alpha < 0 && upcoming_repetition(key, ply)) {
            if (beta <= 0) return 0;
            alpha = 0;
            floor = 0;
        }
        return std::max(body(depth, alpha, beta, ply, key, prev, allow_null, known_check, cut_node), floor);
    }

    int body(int depth, int alpha, int beta, int ply, u64 key, Move prev, bool allow_null, int known_check,
             bool cut_node) {
        if (ply + 1 < MAX_PLY) se_ext[ply + 1] = se_ext[ply];
        bool check = known_check >= 0 ? known_check != 0 : in_check();
        if (check) depth += 1;
        int mate_low = -MATE + ply, mate_high = MATE - ply - 1;
        if (alpha < mate_low) alpha = mate_low;
        if (beta > mate_high) beta = mate_high;
        if (alpha >= beta) return alpha;
        Move ex = excluded[ply];
        if (depth <= 0) {
            if (!ex) return quiescence(alpha, beta, key, ply, check, prev);
            depth = 1;
        }
        if (trace) fprintf(stderr, "n %d %d %d %d %llu %llu\n", ply, depth, alpha, beta, (unsigned long long)key, (unsigned long long)nodes);
        int alpha_orig = alpha;
        bool pv_node = beta - alpha > 1;
        TTEntry e{};
        bool hit = tt.probe(key, e);
        Move tt_move = 0;
        bool tt_pv = pv_node || (hit && e.pv);
        if (hit) {
            tt_move = e.best;
            bool iir = !e.best && depth >= iir_min_depth;
            int needed = iir ? depth - 1 : depth;
            if (!ex && !pv_node && e.depth >= needed) {
                int s = score_from_tt(e.score, ply);
                if (e.bound == EXACT && e.mate_fits_clock(st.halfmove)) return s;
                if (e.bound == LOWER && s >= beta && e.mate_fits_clock(st.halfmove)) return s;
                if (e.bound == UPPER && s <= alpha && e.mate_fits_clock(st.halfmove)) return s;
            }
        }
        CorrIdx corr;
        bool has_eval = !check;
        int raw = 0, corr_eval = 0, static_eval = 0;
        if (has_eval) {
            corr = corr_index(prev);
            raw = hit && e.static_eval != -32768 ? e.static_eval : api.p_eval(api.ctx);
            corr_eval = corr_apply(corr, scale_eval(raw));
            static_eval = tt_refine(hit, e, corr_eval, ply);
        }
        static_evals[ply] = has_eval ? static_eval : NO_EVAL;
        bool improving = has_eval && ply >= 2 && static_evals[ply - 2] != NO_EVAL && static_eval > static_evals[ply - 2];
        if (has_eval) {
            if (!ex && beta - alpha <= 1 && depth <= 2) {
                int margin = depth == 1 ? razor_d1 : razor_d2;
                if (static_eval + margin <= alpha) return quiescence(alpha, beta, key, ply, check, prev);
            }
            if (!ex && beta - alpha <= 1 && depth <= RFP_MAX_DEPTH && std::abs(beta) < MATE - 1000) {
                int margin = depth == 1 ? rfp_d1 : depth == 2 ? rfp_d2 : rfp_d3 + (depth - 3) * rfp_deep_step;
                if (improving) margin -= margin / 4;
                if (static_eval - margin >= beta) return static_eval;
            }
        }
        if (!tt_move && depth >= iir_min_depth) depth -= 1;
        if (allow_null && !ex && depth >= 3 && !check && beta - alpha <= 1) {
            const u64* mine = st.pieces[st.stm];
            if ((mine[1] | mine[2] | mine[3] | mine[4]) && has_eval && static_eval >= beta + nmp_margin) {
                u64 child = api.p_null(api.ctx, key);
                sync();
                rep.push_back(child);
                size_t before = null_idx;
                null_idx = rep.size() - 1;
                int reduction = null_base + depth / null_div;
                int score = -negamax(depth - 1 - reduction, -beta, -beta + 1, ply + 1, child, 0, false, -1, !cut_node);
                rep.pop_back();
                null_idx = before;
                api.p_unnull(api.ctx);
                sync();
                if (stop) return 0;
                if (score >= beta) return score >= MATE - MAX_PLY ? beta : score;
            }
        }
        if (opt.probcut && !check && !ex && beta - alpha <= 1 && depth >= probcut_min_depth && std::abs(beta) < MATE - MAX_PLY * 2) {
            int probcut_beta = beta + probcut_margin;
            bool tt_says_no = hit && e.depth >= depth - 3 && score_from_tt(e.score, ply) < probcut_beta;
            if (!tt_says_no && has_eval) {
                int threshold = probcut_beta - static_eval;
                std::vector<Move> moves;
                generate(true, 0, moves);
                Picker picker;
                Move none[2] = {0, 0};
                picker_new(picker, tt_move, 0, 0, none, nullptr, moves);
                Move mv;
                Stage stage;
                while (picker_next(picker, mv, stage)) {
                    if (!see_ge(mv, threshold)) continue;
                    u64 child = make(mv, key);
                    rep.push_back(child);
                    int score = -quiescence(-probcut_beta, -probcut_beta + 1, child, ply + 1, -1, mv);
                    if (score >= probcut_beta && !stop)
                        score = -negamax(depth - 1 - PROBCUT_REDUCTION, -probcut_beta, -probcut_beta + 1, ply + 1, child, mv, true, -1, !cut_node);
                    rep.pop_back();
                    undo();
                    if (stop) return 0;
                    if (score >= probcut_beta) {
                        tt.store(key, depth - 3, score_to_tt(score, ply), has_eval, raw, LOWER, mv, tt_pv);
                        return score;
                    }
                }
            }
        }

        int side = st.stm;
        Move counter = prev && opt.counter ? t->counter[side][mfrom(prev)][mto(prev)] : 0;
        Move killer[2] = {killers[ply][0], killers[ply][1]};
        Maps maps = threat_maps();
        std::vector<Move> moves;
        generate(false, maps.all, moves);
        if (moves.empty()) return check ? -MATE + ply : 0;
        Picker picker;
        picker_new(picker, tt_move, counter, prev, killer, &maps, moves);
        u64 threats = picker.threats;
        int best = -INF;
        Move best_move = 0;
        std::vector<Move> quiets_tried, captures_tried;
        int idx = 0;
        bool futile_node = !check && beta - alpha <= 1 && depth <= futility_max_depth;
        int node_futility = has_eval ? static_eval + futility_margin_d1 * depth / 2 : INT32_MAX;
        futile_node = futile_node && node_futility <= alpha;
        auto lmp_limit = [](int d) { return d == 1 ? lmp_d1 : d == 2 ? lmp_d2 : d == 3 ? lmp_d3 : INT32_MAX; };

        for (;;) {
            if (futile_node && idx > 0 && picker.tt_yielded && picker.good.empty() && !picker.unscored.empty()) {
                bool special = false;
                for (Move m : picker.unscored)
                    if (m == killer[0] || m == killer[1] || m == counter || m == ex || api.p_gives_check(api.ctx, m)) {
                        special = true;
                        break;
                    }
                if (!special) {
                    picker.unscored.clear();
                    if (best <= -(MATE - 1000) || idx < std::max(lmp_limit(depth), 1)) best = std::max(best, node_futility);
                }
            }
            Move mv;
            Stage stage;
            if (!picker_next(picker, mv, stage)) break;
            if (mv == ex) continue;
            int extension = 0;
            bool se_budget = (int)se_ext[ply] * se_path_x4 < 4 * ply;
            if (opt.singular && stage == STAGE_TT && !ex && se_budget && depth >= se_min_depth && hit) {
                int s_tt = score_from_tt(e.score, ply);
                if (e.best == mv && (e.bound == LOWER || e.bound == EXACT) && e.depth >= depth - se_slack &&
                    std::abs(s_tt) < MATE - MAX_PLY) {
                    int singular_beta = s_tt - se_margin_16 * depth / 16;
                    excluded[ply] = mv;
                    int s = negamax((depth - se_verify_offset) / 2 - (int)check, singular_beta - 1, singular_beta, ply, key, prev, false, check, cut_node);
                    excluded[ply] = 0;
                    if (stop) return 0;
                    if (s < singular_beta) extension = 1;
                    else if (singular_beta >= beta && beta - alpha <= 1) return singular_beta;
                    else if (s_tt >= beta) extension = -se_negative_extension;
                }
            }
            if (ply + 1 < MAX_PLY) se_ext[ply + 1] = (uint8_t)std::min(255, se_ext[ply] + (extension > 0));
            bool quiet = stage == STAGE_TT ? !is_tactical(mv) : stage == PRIORITY_QUIET || stage == QUIET;
            int quiet_history = quiet ? hist_ref(side, threats, mv) : 0;
            int quiet_cont = quiet ? cont_score(prev, mv) : 0;
            bool exempt = quiet && (mv == killer[0] || mv == killer[1] || mv == counter);
            if (quiet && !exempt && !check && beta - alpha <= 1 && depth <= 3 && best > -(MATE - 1000)) {
                if (idx >= std::max(lmp_limit(depth), 1)) {
                    picker.quiets.clear();
                    continue;
                }
            }
            if (quiet && !exempt && !check && beta - alpha <= 1 && depth <= futility_max_depth && idx > 0) {
                int futility = has_eval ? static_eval + futility_margin_d1 * depth / 2 : INT32_MAX;
                if (futility <= alpha && !api.p_gives_check(api.ctx, mv)) {
                    best = std::max(best, futility);
                    if (futile_node) {
                        futile_node = false;
                        auto keep = [&](Move m) {
                            return m == killer[0] || m == killer[1] || m == counter || api.p_gives_check(api.ctx, m);
                        };
                        retain(picker.priority, keep);
                        retain(picker.quiets, keep);
                    }
                    continue;
                }
            }
            if (quiet && !exempt && !check && beta - alpha <= 1 && idx > 0 && depth <= see_quiet_max_depth && best > -(MATE - 1000)) {
                int threshold = -(see_quiet_margin * depth * depth);
                u64 attacked = picker.maps.all;
                bool safe = threshold <= 0 && attacked && !(attacked & ((1ull << mfrom(mv)) | (1ull << mto(mv))));
                if (!safe && !see_ge(mv, threshold)) continue;
            }
            if (stage == BAD_CAPTURE && !check &&
                !(depth == 1 && kind_on(mfrom(mv)) == 3 && (kind_on(mto(mv)) == 1 || kind_on(mto(mv)) == 2)) &&
                beta - alpha <= 1 && depth <= see_capture_max_depth && idx > 0 && best > -(MATE - 1000) &&
                !see_ge(mv, -see_capture_margin * depth - (opt.capture ? capture_ref(side, mv) : 0) / capture_see_div))
                continue;

            u64 child = make(mv, key);
            rep.push_back(child);
            bool gives_check = in_check();
            int score;
            if (idx == 0) {
                score = -negamax(depth - 1 + extension, -beta, -alpha, ply + 1, child, mv, true, gives_check, !pv_node && !cut_node);
            } else {
                int reduction = 0;
                if (quiet && !check && depth >= lmr_min_depth && idx >= lmr_min_index) {
                    int r = lmr_table[std::min(depth, 63)][std::min(idx, 63)] * LMR_ONE;
                    if (depth >= lmr_extra_depth && idx >= lmr_extra_index) r += lmr_extra;
                    if (gives_check) r -= lmr_check;
                    if (exempt) r -= lmr_priority;
                    else if (quiet_history > 0 || quiet_cont > 0) r -= lmr_priority;
                    if (cut_node) r += lmr_cut_node * LMR_ONE;
                    if (tt_pv && !pv_node) r -= tt_pv_lmr;
                    if (!improving) r += lmr_not_improving;
                    if (!gives_check && -api.p_eval(api.ctx) > alpha - lmr_child_margin) r -= lmr_child_eval;
                    r += lmr_round;
                    r = r >= 0 ? r / LMR_ONE : -((-r + LMR_ONE - 1) / LMR_ONE);
                    reduction = std::clamp(r, 0, std::max(depth - 2, 0));
                }
                bool reduced = reduction > 0;
                score = -negamax(std::max(depth - 1 - reduction, 0), -alpha - 1, -alpha, ply + 1, child, mv, true, gives_check, reduced || !cut_node);
                if (reduced && score > alpha && !stop)
                    score = -negamax(depth - 1, -alpha - 1, -alpha, ply + 1, child, mv, true, gives_check, !cut_node);
                if (score > alpha && score < beta && !stop)
                    score = -negamax(depth - 1, -beta, -alpha, ply + 1, child, mv, true, gives_check, false);
            }
            rep.pop_back();
            undo();
            if (stop) return 0;
            if (score > best) {
                best = score;
                best_move = mv;
            }
            if (score > alpha) alpha = score;
            if (alpha >= beta) {
                int bonus = std::min(history_mul * depth, history_max_bonus);
                if (!quiet && is_capture(mv)) gravity(capture_ref(side, mv), bonus);
                for (Move tried : captures_tried)
                    if (tried != mv) gravity(capture_ref(side, tried), -bonus);
                if (quiet) {
                    if (prev) t->counter[side][mfrom(prev)][mto(prev)] = mv;
                    if (killers[ply][0] != mv) {
                        killers[ply][1] = killers[ply][0];
                        killers[ply][0] = mv;
                    }
                    gravity(hist_ref(side, threats, mv), bonus);
                    cont_delta(prev, mv, bonus);
                    for (Move tried : quiets_tried)
                        if (tried != mv) {
                            gravity(hist_ref(side, threats, tried), -bonus);
                            cont_delta(prev, tried, -bonus);
                        }
                }
                if (!ex) {
                    if (has_eval) update_correction(corr, depth, best, best_move, corr_eval, LOWER);
                    tt.store(key, depth, score_to_tt(alpha, ply), has_eval, raw, LOWER, best_move, tt_pv);
                }
                return alpha;
            }
            if (quiet) quiets_tried.push_back(mv);
            else if (is_capture(mv)) captures_tried.push_back(mv);
            idx += 1;
        }
        if (ex) return best == -INF ? alpha : best;
        int bound = best <= alpha_orig ? UPPER : EXACT;
        if (has_eval) update_correction(corr, depth, best, best_move, corr_eval, bound);
        Move tt_best = bound == UPPER ? 0 : best_move;
        tt.store(key, depth, score_to_tt(best, ply), has_eval, raw, bound, tt_best, tt_pv);
        return best;
    }

    // ---- root ----
    void order_root(std::vector<Move>& moves, Move tt_move) {
        Maps maps = threat_maps();
        std::vector<std::pair<int, Move>> keyed;
        Move none_counter = 0;
        for (Move m : moves) {
            int s;
            if (tt_move && m == tt_move) s = 2000000;
            else if (is_capture(m)) s = 1000000 + see(m) * 12;
            else if (m == killers[0][0]) s = 900000;
            else if (none_counter && m == none_counter) s = 850000;
            else if (m == killers[0][1]) s = 800000;
            else {
                int pk = promo_kind(m);
                int promo = (pk >= 0 ? PIECE_VALUE[pk] : 0) - PIECE_VALUE[0];
                int castle = mkind(m) == 6 ? 10 : 0;
                u64 threatened = threatened_pieces(maps);
                int escape = 0;
                if ((threatened >> mfrom(m)) & 1) {
                    u64 lesser = by_lesser(maps, kind_on(mfrom(m)));
                    if (((lesser >> mfrom(m)) & 1) && !((lesser >> mto(m)) & 1)) escape = escape_bonus;
                }
                s = hist_ref(st.stm, opt.threat ? maps.all : 0, m) + 0 / 2 + promo + castle + escape;
            }
            keyed.push_back({s, m});
        }
        std::stable_sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < moves.size(); ++i) moves[i] = keyed[i].second;
    }

    bool search_root(int depth, int alpha, int beta, u64 key, std::vector<Move>& root, int& best_score, Move& best_move) {
        int alpha_orig = alpha;
        TTEntry e{};
        bool hit = tt.probe(key, e);
        Move tt_move = hit ? e.best : 0;
        if (in_check()) static_evals[0] = NO_EVAL;
        else {
            int raw = hit && e.static_eval != -32768 ? e.static_eval : api.p_eval(api.ctx);
            static_evals[0] = tt_refine(hit, e, corr_apply(corr_index(0), scale_eval(raw)), 0);
        }
        order_root(root, tt_move);
        best_move = 0;
        best_score = -INF;
        for (size_t idx = 0; idx < root.size(); ++idx) {
            Move mv = root[idx];
            if (should_stop()) return false;
            u64 child = make(mv, key);
            rep.push_back(child);
            int score;
            if (idx == 0) {
                score = -negamax(depth - 1, -beta, -alpha, 1, child, mv, true, -1, false);
            } else {
                int reduction = idx >= 4 && depth >= 5 ? 1 : 0;
                score = -negamax(depth - 1 - reduction, -alpha - 1, -alpha, 1, child, mv, true, -1, true);
                if (reduction > 0 && score > alpha && !stop) score = -negamax(depth - 1, -alpha - 1, -alpha, 1, child, mv, true, -1, true);
                if (score > alpha && score < beta && !stop) score = -negamax(depth - 1, -beta, -alpha, 1, child, mv, true, -1, false);
            }
            rep.pop_back();
            undo();
            if (stop) return false;
            if (score > best_score) {
                best_score = score;
                best_move = mv;
            }
            if (score > alpha) alpha = score;
            if (alpha >= beta) break;
        }
        int bound = best_score <= alpha_orig ? UPPER : best_score >= beta ? LOWER : EXACT;
        tt.store(key, depth, score_to_tt(best_score, 0), false, 0, bound, bound == UPPER ? 0 : best_move, true);
        return true;
    }

    struct Result { Move move; int score; u64 nodes; int depth; };

    // `go nodes N depth D` on a cold engine after the moves `played` from the position `fen`.
    Result go(const char* fen, u64 limit, int max_depth, const std::vector<Move>& played = {},
              const std::vector<u64>& before = {}, int count = 1, int keep = 0) {
        u64 key = api.p_set(api.ctx, fen);
        sync();
        std::vector<u64> history = before;  // keys of the game's earlier positions, oldest first
        history.push_back(key);
        for (Move m : played) history.push_back(key = make(m, key));
        // the count-th search of a game, keeping some state (1 table, 2 histories, 4 corrections); 1 starts cold
        if (count == 1 || !(keep & 1)) tt.clear();
        tt.age = count & 15;
        if (count == 1 || !(keep & 2)) {
            memset(t->history, 0, sizeof t->history);
            memset(t->counter, 0, sizeof t->counter);
            memset(t->cont, 0, sizeof t->cont);
            memset(t->capture, 0, sizeof t->capture);
            std::fill(small_cont.begin(), small_cont.end(), 0);
        } else if (count % 4 == 0) {
            auto halve = [](int16_t* v, size_t bytes) { for (size_t i = 0; i < bytes / 2; ++i) v[i] /= 2; };
            halve(&t->history[0][0][0][0][0], sizeof t->history);
            halve(&t->cont[0][0][0], sizeof t->cont);
            halve(&t->capture[0][0][0][0], sizeof t->capture);
            halve(small_cont.data(), small_cont.size() * 2);
        }
        if (count == 1 || !(keep & 4)) {
            memset(t->corr, 0, sizeof t->corr);
            memset(t->corr_cont, 0, sizeof t->corr_cont);
        }
        memset(killers, 0, sizeof killers);
        memset(se_ext, 0, sizeof se_ext);
        memset(excluded, 0, sizeof excluded);
        for (int& v : static_evals) v = NO_EVAL;
        nodes = 0;
        node_limit = limit;
        stop = false;
        null_idx = 0;
        rep = history;
        std::vector<Move> root;
        generate(false, 0, root);
        Result result = {0, 0, 0, 0};
        if (root.empty()) {
            result.score = in_check() ? -MATE : 0;
            return result;
        }
        order_root(root, 0);
        Move best_move = root[0];
        int best_score = -INF, completed = 0;
        for (int d = 1; d <= std::max(max_depth, 1); ++d) {
            if (should_stop()) break;
            int alpha = -INF, beta = INF, score = 0;
            Move mv = 0;
            if (d >= 4 && best_score > -INF) {
                alpha = best_score - aspiration_window;
                beta = best_score + aspiration_window;
            }
            int widen = aspiration_window * widen_mul;
            bool done;
            for (;;) {
                done = search_root(d, alpha, beta, key, root, score, mv);
                if (!done || d < 4) break;
                if (score <= alpha) { alpha = std::max(alpha - widen, -INF); continue; }
                if (score >= beta) { beta = std::min(beta + widen, INF); continue; }
                break;
            }
            if (!done) break;
            best_score = score;
            if (mv) {
                best_move = mv;
                auto at = std::find(root.begin(), root.end(), mv);
                std::swap(root[0], *at);
            }
            completed = d;
        }
        result.move = best_move;
        result.depth = completed;
        result.score = completed > 0 ? best_score : 0;
        result.nodes = nodes;
        return result;
    }
};
}  // namespace rd
