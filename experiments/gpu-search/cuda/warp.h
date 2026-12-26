// A warp a game (-DRG_WARPGAME): one kernel in which the 32 threads of a warp search one game together, evaluations included
// (port/rd_warp.h). It stands in the place of step_k and net_k of rdsearch.cu; jobs, results and games stay as they are.
// `--slots` warps run at once for `--slice` thousand cycles. Games wait in rings for the kind of work they need next, and there are more games than
// slots, so that nobody waits for the host. `--parts N:M`: N processors for the net, M for the moves, the rest walk the trees; without it every one does all.
#pragma once
#ifdef RG_WPROF  // clock cycles and visits of each phase, added up by thread 0
#define W_PROF_PARAM , unsigned long long* prof
#define W_PROF_PASS , prof
#else
#define W_PROF_PARAM
#define W_PROF_PASS
#endif
#include "../port/rd_warp.h"

// After start_k: the new jobs' games join the ring of the walkers.
__global__ void ring_k(const Job* jobs, int njobs, Rings* rings, u32* ids, u32 count, Room* rooms) {
    const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (u32)njobs) return;
    rooms[jobs[j].lane].live = 0;
    ids[(rings->of[W_WALK].tail + j) % w_ring(count)] = (u32)jobs[j].lane + 1;
}
__global__ void ring_end_k(int njobs, Rings* rings) {
    if (blockIdx.x * blockDim.x + threadIdx.x == 0) rings->of[W_WALK].tail += (u32)njobs;
}
// After a launch: the games that wait in a ring, wherever they stand, in a row from its start.
__global__ void ring_rest_k(const u32* ids, u32* row, Rings* rings, u32 count) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w_ring(count) * W_PARTS || !ids[i]) return;
    const u32 part = i / w_ring(count);
    row[part * w_ring(count) + atomicAdd(&rings->of[part].pad[0], 1u)] = ids[i];
}
__global__ void ring_ends_k(Rings* rings) {
    const u32 p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < W_PARTS) { rings->of[p].head = 0; rings->of[p].tail = rings->of[p].pad[0]; rings->of[p].pad[0] = 0; }
}
__global__ void ring_clear_k(u32* ids, u32 count) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w_ring(count) * W_PARTS) ids[i] = 0;
}
__device__ inline u32 w_processor() {
#ifdef GPU_EMU
    return blockIdx.x / 2 % 4;
#else
    u32 p;
    asm("mov.u32 %0, %%smid;" : "=r"(p));
    return p;
#endif
}

#ifndef W_WARPS
#define W_WARPS 16  // games on a processor at once; the compiler keeps the registers low enough for so many
#endif
#ifndef GPU_EMU
__global__ __launch_bounds__(32, W_WARPS)
#endif
void warp_k(Lane* lanes, u32 count, short* tables, StepCfg STEP_CFG, u32* ctr, Done* done, u32 budget, Rings* rings, u32* ids, Room* rooms, u32 slots, u32 for_net, u32 for_moves WHO_PARAM,
                       NETS_PARAM, int4* acc, NetHead* heads, EvalPair* evals, u32 stride, u32 mask W_PROF_PARAM) {
    __shared__ Desk desk;
#ifdef GPU_EMU  // the compiler must not think that only this thread knows of it
    asm volatile("" : : "r"(&desk) : "memory");
#endif
    const u32 lane = threadIdx.x;
    if (blockIdx.x >= slots) return;
    const u32 begun = W_NOW(), at = w_processor();
    const int home = at < for_net ? W_NET : at < for_net + for_moves ? W_MOVES : W_WALK;
    const u32 parts = 1u << W_WALK | (for_net ? 1u << W_NET : 0) | (for_moves ? 1u << W_MOVES : 0);
    u32 number = w_draw(rings, home, lane);
    for (;;) {
        const u32 used = w_from(W_NOW() - begun, 0);
        if (used >= budget) break;
        const int id = w_take(ids, count, home, number, lane);
        if (id < 0) {
#ifdef GPU_EMU
            break;  // blocks run one after another: nobody will bring any
#else
            const u32 pause = (u32)clock();
            while (w_from((u32)clock() - pause, 0) < 200u) {}
#ifdef RG_WPROF
            if (lane == 0) atomicAdd(prof + 2 * PH_COUNT + 32 + home + 1, (unsigned long long)((u32)clock() - begun - used));
#endif
            continue;
#endif
        }
#ifdef RG_MATCH
        const u32 mine = who[id], side = mine & 1;
#else
        const u32 side = 0;
#endif
#ifdef RG_SHARE
        StepCfg g = g_all;
        g.o_eval += (1 - side) * g_all.o_eval;
        short* w = tables + (size_t)id * words_of_lane(g_all) + side * g_all.o_eval;
        EvalPair* const cache = evals + (size_t)id * stride;
#elif defined(RG_MATCH)
        short* w = tables + ((size_t)id * 2 + side) * g.words;
        EvalPair* const cache = evals + ((size_t)id * 2 + side) * stride;
#else
        short* w = tables + (size_t)id * g.words;
        EvalPair* const cache = evals + (size_t)id * stride;
#endif
#if defined(RG_TUNE) && defined(RG_MATCH)
        const Params* par = g.par + (mine >> 16);
#else
        const Params* par = g.par;
#endif
#ifdef RG_MATCH
        const nf::Net& net = nets.n[mine >> 1 & (MAX_NETS - 1)];
#endif
        Lane* L = lanes + id;
        int part = 0;
        const int end = warp_run(L, rooms + id, g, (Slot*)w, w, par, &desk, net, acc + (size_t)id * RG_STRIDE, heads + id, cache, mask, budget - used, &ctr[C_SPLIT], home, parts, part, rings, number, lane W_PROF_PASS);
        if (end != 1) { w_give(rings, ids, count, part, id, lane); continue; }
        if (lane == 0) {
            L->state = 0;
            Done d;
            d.r = L->res; d.lane = id; d.overflow = L->overflow; d.max_fp = L->max_fp; d.max_arena = L->max_arena; d.spent = L->spent;
            done[atomicAdd(&ctr[C_DONE], 1u) % (2 * count)] = d;
        }
        w_sync();
    }
}
