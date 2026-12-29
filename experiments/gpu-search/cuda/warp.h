// A warp a game (-DRG_WARPGAME): one kernel in which the 32 threads of a warp search one game together, evaluations included
// (port/rd_warp.h). It stands in the place of step_k and net_k of rdsearch.cu; jobs, results and games stay as they are.
// `--slots` warps run at once for `--slice` thousand cycles. Games wait in rings for the kind of work they need next, and there are more games than
// slots, so that nobody waits for the host. `--parts N:M`: N processors for the net, M for the moves, the rest walk the trees; without it every one does all.
// N and M may end in .5: half of one processor's warps.
#pragma once
#ifdef RG_WPROF  // clock cycles and visits of each phase, added up by thread 0
#define W_PROF_PARAM , unsigned long long* prof
#define W_PROF_PASS , prof
#else
#define W_PROF_PARAM
#define W_PROF_PASS
#endif
#include "../port/rd_warp.h"

// After start_k: the new jobs' games join the ring of the part that has a search's first step (W_MOVES, or W_WALK if every processor does all).
__global__ void ring_k(const Job* jobs, int njobs, Rings* rings, u32* ids, u32 count, Room* rooms, int part) {
    const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (u32)njobs) return;
    rooms[jobs[j].lane].live = 0;
    ids[part * w_ring(count) + (rings->of[part].tail + j) % w_ring(count)] = (u32)jobs[j].lane + 1;
}
__global__ void ring_end_k(int njobs, Rings* rings, int part) {
    if (blockIdx.x * blockDim.x + threadIdx.x == 0) rings->of[part].tail += (u32)njobs;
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

// The upper half of a processor's warps may have another part than the lower: 1 for those (4 to 7 and 12 to 15, so that every scheduler gets some of both).
__device__ inline u32 w_half() {
#ifdef GPU_EMU
    return 0;
#else
    u32 w;
    asm("mov.u32 %0, %%warpid;" : "=r"(w));
    return w >> 2 & 1;
#endif
}

constexpr u8 PART_ALL = 255;
constexpr int MOST_PROCESSORS = 1024;
// Which processors are there: their numbers may have gaps.
__global__ void processors_k(u32* seen) {
    const u32 t = (u32)clock();
    while ((u32)clock() - t < 2000000u) {}
    if (threadIdx.x == 0) atomicAdd(seen + w_processor() % MOST_PROCESSORS, 1u);
}
#ifndef W_WARPS
#define W_WARPS 16  // on a processor at once; the compiler keeps the registers low enough for so many
#endif
#ifndef GPU_EMU
__global__ __launch_bounds__(32, W_WARPS)
#endif
void warp_k(Lane* lanes, u32 count, short* tables, StepCfg STEP_CFG, u32* ctr, Done* done, u32 budget, Rings* rings, u32* ids, Room* rooms, u32 slots, const u8* parts WHO_PARAM,  // parts: by processor, then once more for the other half of its warps; PART_ALL for all of it
           
            NETS_PARAM, int4* accs, NetHead* heads, EvalPair* cache, u32 stride, u32 mask W_PROF_PARAM) {
    __shared__ Desk desk;
#ifdef GPU_EMU  // the compiler must not think that only this thread knows of it
    asm volatile("" : : "r"(&desk) : "memory");
#endif
    if (blockIdx.x >= slots) return;
    const u32 begun = W_NOW(), lane = threadIdx.x, part = parts[w_processor() + MOST_PROCESSORS * w_half()];
#define W_ALL_OF_IT begun, rings, ids, rooms WHO_PASS, NETS_PASS, accs, heads, cache, stride, mask, &desk
#if W_GROUPS == 1
    if (part == PART_ALL) { warp_play<-1, 32>(lanes, count, tables, STEP_CFG, ctr, done, budget, W_ALL_OF_IT, 0, lane W_PROF_PASS); return; }
#endif
    if (part == W_NET) warp_net(count, STEP_CFG, ctr, budget, W_ALL_OF_IT, lane W_PROF_PASS);
    else if (part == W_MOVES) warp_play<W_MOVES, 32 / W_MGROUPS>(lanes, count, tables, STEP_CFG, ctr, done, budget, W_ALL_OF_IT, lane / (32 / W_MGROUPS), lane % (32 / W_MGROUPS) W_PROF_PASS);
    else warp_play<W_WALK, 32 / W_GROUPS>(lanes, count, tables, STEP_CFG, ctr, done, budget, W_ALL_OF_IT, lane / (32 / W_GROUPS), lane % (32 / W_GROUPS) W_PROF_PASS);
#undef W_ALL_OF_IT
}
