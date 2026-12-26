// A warp a game (-DRG_WARPGAME): one kernel in which the 32 threads of a warp search one game together, evaluations included
// (port/rd_warp.h). It stands in the place of step_k and net_k of rdsearch.cu; jobs, results and games stay as they are.
// `--slots` warps run at once, each with a game in hand from launch to launch. There are more games than slots: when a search
// ends, its warp takes the next game that has a job from a ring, so that nobody waits for the host. A launch lasts `--slice` thousand cycles.
#pragma once
#ifdef RG_WPROF  // clock cycles and visits of each phase, added up by thread 0
#define W_PROF_PARAM , unsigned long long* prof
#define W_PROF_PASS , prof
#else
#define W_PROF_PARAM
#define W_PROF_PASS
#endif
#include "../port/rd_warp.h"

struct Ring { u32 head, tail, pad[2]; };  // games with a job: ids at [head, tail) modulo the number of games

// After start_k: the new jobs' games join the ring.
__global__ void ring_k(const Job* jobs, int njobs, Ring* ring, u32* ids, u32 count) {
    const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < (u32)njobs) ids[(ring->tail + j) % count] = (u32)jobs[j].lane;
}
__global__ void ring_end_k(int njobs, Ring* ring) {
    if (blockIdx.x * blockDim.x + threadIdx.x == 0) ring->tail += (u32)njobs;
}

__global__ void warp_k(Lane* lanes, u32 count, short* tables, StepCfg STEP_CFG, u32* ctr, Done* done, u32 budget, Ring* ring, u32* ids, int* hand, u32 slots WHO_PARAM,
                       NETS_PARAM, int4* acc, nf::Head* heads, EvalPair* evals, u32 stride, u32 mask W_PROF_PARAM) {
    __shared__ Desk desks[W_TEAM];
    Desk& desk = desks[threadIdx.x / 32];
    int turn = 0;
#ifdef GPU_EMU  // the compiler must not think that only this thread knows of it
    asm volatile("" : : "r"(desks) : "memory");
#endif
    const u32 slot = blockIdx.x * W_TEAM + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (blockIdx.x * W_TEAM >= slots) return;  // whole blocks
    const u32 begun = W_NOW();
    int id = hand[slot];
    for (;;) {
        if (id < 0) {  // the next game with a job
            w_sync();
            if (lane == 0) {
                for (u32 h = ring->head; h != ring->tail;) {
                    const u32 was = atomicCAS(&ring->head, h, h + 1);
                    if (was == h) { id = (int)ids[h % count]; break; }
                    h = was;
                }
            }
            id = (int)w_from((u32)id, 0);
            if (id < 0) break;
        }
        const u32 used = w_from(W_NOW() - begun, 0);
        if (used >= budget) break;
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
        if (!warp_run(L, g, (Slot*)w, w, par, &desk, net, acc + (size_t)id * NF_STRIDE, heads + id, cache, mask, budget - used, &ctr[C_SPLIT], lane, turn W_PROF_PASS)) break;
        if (lane == 0) {
            L->state = 0;
            Done d;
            d.r = L->res; d.lane = id; d.overflow = L->overflow; d.max_fp = L->max_fp; d.max_arena = L->max_arena; d.spent = L->spent;
            done[atomicAdd(&ctr[C_DONE], 1u) % (2 * count)] = d;
        }
        w_sync();
        id = -1;
    }
    if (lane == 0) hand[slot] = id;
}
