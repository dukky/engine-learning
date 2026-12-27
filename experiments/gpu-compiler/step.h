// The state machine at work: one launch of a game's search (the place of lane_step in rd_lane.h). Include GEN_RULES (rules_sm.h) before.
#pragma once
namespace rg {
constexpr int GEN_HOT = sizeof(Regs) / 16 + 3 + 1;
static_assert(sizeof(GenFrame) <= sizeof(Frame), "the lane's room for frames");
#ifdef RG_HOT
__device__ inline void gen_load(const Hot& h, Regs& f, BPos& p, int& fp, int& phase, int& ret, u32& nodes) {
    u32 *w = (u32*)&f, *q = (u32*)&p;
    #pragma unroll
    for (int k = 0; k < GEN_HOT - 4; k++) { const int4 x = h.at[k * 32]; w[4 * k] = x.x; w[4 * k + 1] = x.y; w[4 * k + 2] = x.z; w[4 * k + 3] = x.w; }
    #pragma unroll
    for (int k = 0; k < 3; k++) { const int4 x = h.at[(GEN_HOT - 4 + k) * 32]; q[4 * k] = x.x; q[4 * k + 1] = x.y; q[4 * k + 2] = x.z; q[4 * k + 3] = x.w; }
    const int4 x = h.at[(GEN_HOT - 1) * 32];
    fp = x.x; phase = x.y; ret = x.z; nodes = x.w;
}
__device__ inline void gen_save(const Hot& h, const Regs& f, const BPos& p, int fp, int phase, int ret, u32 nodes) {
    const u32 *w = (const u32*)&f, *q = (const u32*)&p;
    #pragma unroll
    for (int k = 0; k < GEN_HOT - 4; k++) h.at[k * 32] = make_int4(w[4 * k], w[4 * k + 1], w[4 * k + 2], w[4 * k + 3]);
    #pragma unroll
    for (int k = 0; k < 3; k++) h.at[(GEN_HOT - 4 + k) * 32] = make_int4(q[4 * k], q[4 * k + 1], q[4 * k + 2], q[4 * k + 3]);
    h.at[(GEN_HOT - 1) * 32] = make_int4(fp, phase, ret, nodes);
}
// After lane_start, which leaves the root's number of moves and whether it is in check in the first frame.
__device__ inline void gen_begin(const Hot& h, Lane* L) { Regs v; const int phase = begin(v, L->F[0].n, L->F[0].known); gen_save(h, v, L->P[0], 0, phase, 0, L->nodes); }
__device__ inline void gen_idle(const Hot& h, const Lane* L) { Regs v; memset(&v, 0, sizeof v); gen_save(h, v, L->P[0], 0, S_IDLE, 0, 0); }
#else
struct Kept { Regs v; BPos cur; int fp, phase, ret; u32 nodes; };
#endif
#ifndef GEN_COUNT
#define GEN_COUNT
#endif

#ifdef RG_PROF
#undef GEN_MARK
#define GEN_MARK(k) if (mate.lane == 0) mate.t->mark[k] = (u32)clock();
#else
#define GEN_MARK(k)
#endif
#ifndef GEN_MARKS
#define GEN_MARKS 0
#endif
template <class G>
#ifdef RG_HOT
__device__ inline int gen_step(Lane* L, const G& g, Slot* tt, short* w, int budget, int allow, Hot hot, const Mate& mate, bool idle, const Params* par) {
    Regs v;
    BPos cur;
    int fp, phase, ret;
    u32 nodes;
    gen_load(hot, v, cur, fp, phase, ret, nodes);
    idle |= phase == S_IDLE;
    u16 buf[256];
#else
INL int gen_step(Lane* L, Kept& kept, const G& g, Slot* tt, short* w, int budget) {
    const int allow = ALLOW_ALL;
    const Params* par = g.par;
    Regs v = kept.v;
    BPos cur = kept.cur;
    int fp = kept.fp, phase = kept.phase, ret = kept.ret;
    u32 nodes = kept.nodes;
#endif
    bool stop = false, waiting = false;
    u64 ret64 = v.ret64;
    int a0 = 0, a1 = 0, next = v.next, at = v.at;
    GEN_ARGS_IN
    Rt<G> X = {L, g, tt, w, par, cur, v.ply, v.base, v.tbase, fp, nodes, stop};
#ifdef RG_HOT
    int held = phase;
    if (idle) phase = S_IDLE;
    if (mate.lane == 0) mate.t->start = RG_NOW();
    for (int pass = 0; pass < budget; pass++) {
        if (pass && g.late && __shfl_sync(0xffffffffu, RG_NOW() - mate.t->start, 0) > g.late) break;
        if ((stop || waiting) && phase != S_IDLE) { held = phase; phase = S_IDLE; }
#else
    while (budget-- > 0 && !stop && !waiting) {
#endif
#define GEN_STEPS
#include GEN_RULES
        GEN_MARK(GEN_MARKS)
    }
    v.ret64 = ret64; v.next = (u8)next; v.at = (u8)at;
    GEN_ARGS_OUT
#ifdef RG_HOT
    if (idle) return 0;
    if (phase == S_IDLE) phase = held;
    if (stop) hot.at[(GEN_HOT - 1) * 32] = make_int4(0, S_IDLE, 0, 0);
    else gen_save(hot, v, cur, fp, phase, ret, nodes);
#else
    kept.v = v; kept.cur = cur; kept.fp = fp; kept.phase = phase; kept.ret = ret; kept.nodes = nodes;
#endif
    if (stop) X.finish();
    return stop ? 1 : waiting ? 2 : 0;
}
}  // namespace rg
