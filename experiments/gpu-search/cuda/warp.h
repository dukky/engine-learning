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
#define W_WARPS 16  // on a processor at once; the compiler keeps the registers low enough for so many
#endif
#ifndef GPU_EMU
__global__ __launch_bounds__(32, W_WARPS)
#endif
void warp_k(Lane* lanes, u32 count, short* tables, StepCfg STEP_CFG, u32* ctr, Done* done, u32 budget, Rings* rings, u32* ids, Room* rooms, u32 slots, u32 for_net, u32 for_moves WHO_PARAM,
            NETS_PARAM, int4* accs, NetHead* heads, EvalPair* cache, u32 stride, u32 mask W_PROF_PARAM) {
    __shared__ Desk desk;
#ifdef GPU_EMU  // the compiler must not think that only this thread knows of it
    asm volatile("" : : "r"(&desk) : "memory");
#endif
    if (blockIdx.x >= slots) return;
    const u32 begun = W_NOW(), at = w_processor(), lane = threadIdx.x;
#define W_ALL_OF_IT begun, rings, ids, rooms WHO_PASS, NETS_PASS, accs, heads, cache, stride, mask, &desk
#if W_GROUPS == 1
    if (!for_net) { warp_play<-1, 32>(lanes, count, tables, STEP_CFG, ctr, done, budget, W_ALL_OF_IT, 0, lane W_PROF_PASS); return; }
#endif
    if (at < for_net) warp_net(count, STEP_CFG, ctr, budget, W_ALL_OF_IT, lane W_PROF_PASS);
    else if (at < for_net + for_moves) warp_play<W_MOVES, 32 / W_MGROUPS>(lanes, count, tables, STEP_CFG, ctr, done, budget, W_ALL_OF_IT, lane / (32 / W_MGROUPS), lane % (32 / W_MGROUPS) W_PROF_PASS);
    else warp_play<W_WALK, 32 / W_GROUPS>(lanes, count, tables, STEP_CFG, ctr, done, budget, W_ALL_OF_IT, lane / (32 / W_GROUPS), lane % (32 / W_GROUPS) W_PROF_PASS);
#undef W_ALL_OF_IT
}
