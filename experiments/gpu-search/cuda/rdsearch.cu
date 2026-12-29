// Rustduck's whole search (port/rd_lane.h) with its shipped net on an NVIDIA card, one search a lane.
//   nvcc: cuda/build.sh cuda rds      CPU stand-in without a card: cuda/build.sh emu rds
//   rdsearch --net FILE --ref FILE [--lanes K]              compare with the CPU's results (lanecheck --dump)
//   rdsearch --net FILE --starts FILE --nodes L --lanes K --seconds S [tt=9 cont=0 ...]   games, a lane each
#define GPU_CUDA 1
#ifdef GPU_EMU
#include "shim.h"
#else
#include <cuda_runtime.h>
static cudaStream_t now_stream = 0;  // where kernels go: 0, or a Device's own (--halves 1)
#define LAUNCH(kernel, threads, ...) kernel<<<((threads) + 255) / 256, 256, 0, now_stream>>>(__VA_ARGS__)
#endif
#ifndef STEP_BLOCK
#define STEP_BLOCK 64
#endif
#ifdef GPU_WARP
#define LAUNCH_BY(block, kernel, threads, ...) LAUNCH_WARPS(block, kernel, threads, __VA_ARGS__)
#elif defined(GPU_EMU)
#define LAUNCH_BY(block, kernel, threads, ...) LAUNCH(kernel, threads, __VA_ARGS__)
#else
#define LAUNCH_BY(block, kernel, threads, ...) kernel<<<((threads) + (block) - 1) / (block), (block), 0, now_stream>>>(__VA_ARGS__)
#endif
#include <algorithm>
#include <map>
#include <unistd.h>
#include <chrono>
#include <time.h>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#ifdef RG_DUEL  // two players with one net but other tables or node limits, each game in one lane
#define RG_MATCH
#endif
#include <sstream>
#ifdef RG_MATCH
#include <fstream>
#include <future>
#include <sstream>
#endif
#include "../chess.h"
#include "../search.h"
#include "../selfplay.h"
#ifdef RG_PROFILE  // clock cycles of a warp in each part of the step
#define RG_PROF 27
#define PROF_PARAM , unsigned long long* cycles
#define PROF_PASS , cycles
#else
#define PROF_PARAM
#define PROF_PASS
#endif
#ifndef W_OPT
#define W_OPT 0  // TIMING: a bit for each change to the warp a game that is being tried
#endif
#include "../port/rd_board.h"
#include "../port/rd_lane.h"
#include "../port/rd_net.h"
#include "gpu_mem.h"
#if !defined(GPU_EMU) || defined(RG_WARPGAME)  // the stand-in runs the card's net kernel too when a warp has a game
#define RG_FASTNET
#if defined(RG_WARPGAME) && !defined(NF_WARPNET)  // net_warp.h; on its own it goes into net_k as well
#define NF_WARPNET
#endif
#ifdef RG_WSUB  // cycles within a step: thread 0 adds what has passed since the last mark
#define W_SUB_PARAM , u32* marks
#define W_SUB(k) if (lane == 0) { const u32 t_ = (u32)clock(); marks[k] += t_ - marks[31]; marks[31] = t_; }
#else
#define W_SUB_PARAM
#define W_SUB(k)
#endif
#include "net_fast.h"
#endif

using namespace rg;
constexpr int NW = rn::H, SLOT_WORDS = 2 * NW, ACC_WORDS = RG_SLOTS * SLOT_WORDS;
#ifndef RG_FASTNET
constexpr size_t ACC_BYTES = ACC_WORDS * 2;
#else
#ifdef NF_WARPNET  // net_warp.h
typedef nf::Kept NetHead;
#define RG_STRIDE NW_STRIDE
#define RG_HEAD_SLOTS NW_SLOTS
#else
typedef nf::Head NetHead;
#define RG_STRIDE NF_STRIDE
#define RG_HEAD_SLOTS NF_SLOTS
#endif
constexpr size_t ACC_BYTES = RG_STRIDE * 16 + sizeof(NetHead);
#endif
enum { C_REQ, C_SERVE, C_DONE, C_SPLIT, C_IDLE, C_COUNT = C_IDLE + 4 };  // counters; C_IDLE on: 256 cycles of a warp without work, by part (cuda/warp.h)

#ifdef RG_MATCH  // net against net: a game has one lane, and in it tables for each player and the number of each net
constexpr u32 PLAYERS = 2, MAX_NETS = 8;
#if defined(GPU_EMU) && !defined(RG_WARPGAME) && defined(RG_TUNE) && !defined(RG_SHARE) && !defined(RG_FAR) && !defined(RG_HOST)
#error "build the stand-in for tunes with -DRG_SHARE: without it both players read the first one's constants and limits"
#endif
#ifndef RG_FASTNET  // the stand-in has one net and finds accumulators by the position's key: both players of a tune, which share a net, can play
struct Nets { rn::Net n[MAX_NETS]; };
namespace nf { struct Head { u32 ctx[2][1]; }; }
#define NF_SLOTS 1
#else
struct Nets { nf::Net n[MAX_NETS]; };
#endif
#else
constexpr u32 PLAYERS = 1;
#endif
// Words of a lane's tables: first the player's, or both players' one after the other, each with an evaluation cache at its
// end. Built with -DRG_SHARE both players of a game use one cache after both blocks: they must have the same net, as in a tune.
#if defined(RG_SHARE) && (!defined(RG_MATCH) || defined(RG_DUEL))
#error "RG_SHARE is for RG_MATCH without RG_DUEL"
#endif
// Where the hash table (RG_HOST) or its second level (RG_FAR) of a lane's player begins.
template <class G>
__host__ __device__ inline Slot* far_of(const G& g, u32 lane, u32 side) {
    const bool near = lane < g.near_lanes;
    return (near ? g.near_tt : g.far) + ((size_t)(near ? lane : lane - g.near_lanes) * PLAYERS + side) * g.far_sets * 4;
}
template <class G>
__host__ __device__ inline u32 words_of_player(const G& g) {
#ifdef RG_SHARE
    return g.o_eval;
#else
    return g.words;
#endif
}
template <class G>
__host__ __device__ inline u32 words_of_lane(const G& g) {
#ifdef RG_SHARE
    return g.o_eval + g.words;
#else
    return PLAYERS * g.words;
#endif
}
// who: which player searches, and above bit 0 its net (matches only)
struct Job { BPos root; u64 keys[RG_GAME]; int nkeys, lane, count, who = 0; u32 spent = 0, soft = 0; };  // spent: nodes of the limit used up before the start; with `soft`, a clock's limits (Lane::plain 2)  // count: searches of this player in the game, with this one
struct Done { Result r; int lane; u32 overflow; int max_fp, max_arena; u32 spent; };  // spent: as in the job; r.nodes counts them too

#ifndef RG_HOT
#undef RG_GAP
#define RG_GAP 1
#endif
constexpr u32 A_WARP = 32 / RG_GAP;  // games a warp
// Prepares the tables of the lanes that start a search: a warp a job, 16 bytes a thread at a time.
__global__ void tables_k(const Job* jobs, int njobs, short* tables, Cfg g, int keep) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x, j = t / 32;
    if (j >= (u32)njobs) return;
    #ifdef RG_DUEL
    int4* p = (int4*)(tables + (size_t)jobs[j].lane * (duel_cfg[0].words + duel_cfg[1].words) + (jobs[j].who & 1 ? duel_cfg[0].words : 0));
    g = duel_cfg[jobs[j].who & 1];
#else
    int4* p = (int4*)(tables + (size_t)jobs[j].lane * words_of_lane(g) + (jobs[j].who & 1) * words_of_player(g));
#endif
    const int count = jobs[j].count;
    if (count == 1 || !(keep & 1)) {  // the second level, in the host's memory, starts empty
        int4* far = (int4*)far_of(g, (u32)jobs[j].lane, (u32)jobs[j].who & 1);
        int4 zero;
        zero.x = zero.y = zero.z = zero.w = 0;
        for (u32 i = t % 32; i < (u32)g.far_sets * 4; i += 32) far[i] = zero;
    }
#ifdef RG_SHARE
    const u32 end = g.o_eval / 8;  // the cache is both players', and evaluations stay true from game to game
#else
    const u32 end = g.words / 8;
#endif
    for (u32 i = t % 32; i < end; i += 32) {
        int what = tables_job(g, i * 8, count, keep);
#if defined(RG_MATCH) && !defined(RG_DUEL)
        if (count == 1) what = T_CLEAR;  // the remembered evaluations too: they were another net's
#endif
        if (what == T_KEEP) continue;
        int4 v;
        v.x = v.y = v.z = v.w = 0;
        if (what == T_HALVE) { v = p[i]; v.x = halve2(v.x); v.y = halve2(v.y); v.z = halve2(v.z); v.w = halve2(v.w); }
        p[i] = v;
    }
}
#ifdef RG_HOT
__host__ __device__ inline u32 thread_of(u32 lane) { return lane / A_WARP * 32 + lane % A_WARP * RG_GAP; }
__device__ inline Hot hot_of(int4* all, u32 id) {  // id: a thread of the step kernel
    return Hot{all + (size_t)(id / 32) * (HOT * 32) + id % 32}; }
#define HOT_ARG , hot_of(hot_all, id)
#define HOT_PASS , hot
#define HOT_PARAM , int4* hot_all
#else
#define HOT_ARG
#define HOT_PASS
#define HOT_PARAM
#endif
#ifdef RG_MATCH
#define WHO_PARAM , u32* who
#define WHO_PASS , who
#else
#define WHO_PARAM
#define WHO_PASS
#endif
#ifdef RG_MATCH
__global__ void start_k(const Job* jobs, int njobs, Lane* lanes HOT_PARAM WHO_PARAM, NetHead* heads) {
#else
__global__ void start_k(const Job* jobs, int njobs, Lane* lanes HOT_PARAM) {
#endif
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (u32)njobs) return;
    Lane* L = lanes + jobs[j].lane;
    lane_start(L, jobs[j].root, jobs[j].keys, jobs[j].nkeys, jobs[j].count);
    L->nodes = jobs[j].spent;
    L->plain = jobs[j].soft ? 2 : jobs[j].spent != 0;
    L->spent = jobs[j].spent; L->own_soft = jobs[j].soft;
    L->state = 1;
#ifdef RG_MATCH
    who[jobs[j].lane] = (u32)jobs[j].who;
#if !defined(RG_DUEL) && !defined(RG_TUNE)
    for (int q = 0; q < 2; q++) for (int s = 0; s < RG_HEAD_SLOTS; s++) heads[jobs[j].lane].ctx[q][s] = ~0u;  // the other net's accumulators
#endif
#endif
#ifdef RG_HOT
    hot_store(hot_of(hot_all, thread_of(jobs[j].lane)), L->F[0], L->P[0], L->fp, L->phase, L->ret, L->nodes);
#endif
}
// Built with -DRG_SMALL or -DRG_TINY the program can run only that player, whose options the compiler then knows.
#if defined(RG_SMALL)
#define RG_FIXED
typedef FixedCfg<9, 0, 10, 1, 1, 1> StepCfg;
#elif defined(RG_FIX_TT)  // the small player with other table sizes: -DRG_FIX_TT=11 -DRG_FIX_CORR=10, also _CONT and _TT8
#define RG_FIXED
#ifndef RG_FIX_CONT
#define RG_FIX_CONT 0
#endif
#ifndef RG_FIX_TT8
#define RG_FIX_TT8 0
#endif
#ifndef RG_FIX_COUNTER
#define RG_FIX_COUNTER 1
#endif
#ifndef RG_FIX_THREAT
#define RG_FIX_THREAT 1
#endif
typedef FixedCfg<RG_FIX_TT, RG_FIX_CONT, RG_FIX_CORR, RG_FIX_COUNTER, 1, RG_FIX_THREAT, RG_FIX_TT8> StepCfg;
#elif defined(RG_FULL)  // 1 MB hash table and every history at full size
#define RG_FIXED
typedef FixedCfg<14, -1, 14, 1, 1, 1> StepCfg;
#elif defined(RG_TINY)
#define RG_FIXED
typedef FixedCfg<8, 0, 10, 0, 0, 0> StepCfg;
#else
typedef Cfg StepCfg;
#endif
#if defined(RG_DUEL)
#define STEP_CFG unused
#elif defined(RG_SHARE) || (defined(RG_FAR) || defined(RG_HOST))
#define STEP_CFG g_all
#else
#define STEP_CFG g
#endif
#ifdef RG_HOST
#define RG_TABLE_OF(g, w) (g).far
#else
#define RG_TABLE_OF(g, w) (Slot*)(w)
#endif
#ifndef RG_WARPGAME
__global__ void step_k(Lane* lanes, u32 count, short* tables, StepCfg STEP_CFG, u32* ctr, u32* list, Done* done, int budget, int allow HOT_PARAM WHO_PARAM PROF_PARAM) {
#ifdef RG_HOT
    const u32 thread = blockIdx.x * blockDim.x + threadIdx.x, base = thread / 32 * A_WARP;
    if (base >= count) return;  // whole warps only
    // a thread between two games stands by the first of them, without one of its own
    const u32 id = base + thread % 32 / RG_GAP;
    const bool alone = thread % 32 % RG_GAP || thread % 32 / RG_GAP >= A_WARP || id >= count;
#else
    u32 id = blockIdx.x * blockDim.x + threadIdx.x;
#endif
    Lane* L = lanes + id;
#ifdef RG_MATCH
    const u32 side = id < count ? who[id] & 1 : 0;
#ifdef RG_DUEL
    const Cfg& g = duel_cfg[side];
    const u32 half = duel_cfg[0].words, both = half + duel_cfg[1].words;
#else
#if defined(RG_SHARE) || (defined(RG_FAR) || defined(RG_HOST))
    StepCfg g = g_all;
    g.far = far_of(g_all, id, side);
#if defined(RG_TUNE) && !defined(RG_HOT)
    if (id < count) g.par += who[id] >> 16;  // the stand-in's step takes its constants from here
#endif
#endif
#ifdef RG_SHARE
    g.o_eval += (1 - side) * g_all.o_eval;  // seen from this player's block
    const u32 half = g_all.o_eval, both = words_of_lane(g_all);
#else
    const u32 half = g.words, both = 2 * half;
#endif
#endif
    short* w = tables + (size_t)id * both + side * half;
#else
#if defined(RG_FAR) || defined(RG_HOST)
    StepCfg g = g_all;
    g.far = far_of(g_all, id, 0);
#endif
    short* w = tables + (size_t)id * g.words;
#endif
#ifdef RG_HOT
    __shared__ Team teams[STEP_BLOCK / 32];
#if defined(RG_TUNE) && defined(RG_MATCH)
    const Params* par = g.par + (id < count ? who[id] >> 16 : 0);
#else
    const Params* par = g.par;
#endif
    const u32 at = thread % 32;
#ifdef RG_PROFILE
    const u32 t0 = (u32)clock();
#endif
#ifdef RG_MATCH
    const Mate mate = {teams + threadIdx.x / 32, lanes + base, tables + (size_t)base * both, both, at, half, side};
#else
    const Mate mate = {teams + threadIdx.x / 32, lanes + base, tables + (size_t)base * g.words, g.words, at};
#endif
    const int end = lane_step(L, g, RG_TABLE_OF(g, w), w, budget, allow, hot_of(hot_all, thread), mate, alone, par);
#ifdef RG_PROFILE
    if (at == 0) {
        const u32* mark = mate.t->mark;
        atomicAdd(cycles, (unsigned long long)(mark[0] - t0));
        for (int k = 1; k < RG_PROF; k++) atomicAdd(cycles + k, (unsigned long long)(mark[k] - mark[k - 1]));
        atomicAdd(cycles + RG_PROF, 1ull);
        const unsigned long long whole = (u32)clock() - t0;
        atomicAdd(cycles + RG_PROF + 1, whole);
        atomicMax(cycles + RG_PROF + 2, whole);
    }
#endif
#else
    if (id >= count) return;
    if (L->state != 1) return;
    const int end = lane_step(L, g, RG_TABLE_OF(g, w), w, budget, allow);
#endif
    if (end == 1) {
        L->state = 0;
        Done d;
        d.r = L->res; d.lane = (int)id; d.overflow = L->overflow; d.max_fp = L->max_fp; d.max_arena = L->max_arena; d.spent = L->spent;
        done[atomicAdd(&ctr[C_DONE], 1u) % (2 * count)] = d;
    } else if (end == 2) list[atomicAdd(&ctr[C_REQ], 1u)] = id;
}
#endif
#ifdef RG_HOT
// Lanes without a search have nothing to do: the step goes by the phase alone, and memory full of zeros would be a phase.
__global__ void empty_k(Lane* lanes, u32 count, int4* hot_all) {
    const u32 id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < count) hot_store(hot_of(hot_all, thread_of(id)), lanes[id].F[0], lanes[id].P[0], 0, PH_COUNT, 0, 0);
}
#endif
// Nodes of the searches still going, so that a timing can count them.
__global__ void open_k(const Lane* lanes, u32 count, unsigned long long* sum HOT_PARAM) {
    u32 id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < count && lanes[id].state == 1) {
#ifdef RG_HOT
        atomicAdd(sum, (unsigned long long)(u32)hot_of(hot_all, thread_of(id)).at[(HOT - 1) * 32].w - lanes[id].spent);
#else
        atomicAdd(sum, (unsigned long long)lanes[id].nodes - lanes[id].spent);
#endif
    }
}
__global__ void prepare_k(u32* ctr PROF_PARAM) {
    if (blockIdx.x * blockDim.x + threadIdx.x) return;
#ifdef RG_PROFILE
    cycles[RG_PROF + 3] += cycles[RG_PROF + 2];  // the slowest warp of each launch
    cycles[RG_PROF + 4]++;
    cycles[RG_PROF + 2] = 0;
#endif
    ctr[C_SERVE] = ctr[C_REQ];
    ctr[C_SPLIT] += ctr[C_REQ];
    ctr[C_REQ] = 0;
}

#ifdef RG_MATCH
#define NETS_PARAM Nets nets
#define NETS_PASS nets
#else
#define NETS_PARAM nf::Net net
#define NETS_PASS net
#endif
#ifdef RG_WARPGAME
#include "warp.h"
#elif !defined(GPU_EMU)
#ifdef RG_MATCH
#define NET_PARAM Nets nets, const u32* who
#define NET_PASS nets, who
#else
#define NET_PARAM nf::Net net
#define NET_PASS net
#endif
#ifdef NF_BLOCKS  // at least so many blocks of the net on a processor at once: the compiler then uses fewer registers a thread
__global__ __launch_bounds__(NF_WARPS * 32, NF_BLOCKS)
#else
__global__
#endif
void net_k(Lane* lanes, const u32* ctr, NET_PARAM, int4* acc, NetHead* heads, const u32* list, EvalPair* evals, u32 stride, u32 mask) {
#ifdef NF_WARPNET
    __shared__ u32 share[NF_WARPS][NW_LIST];
    __shared__ NetHead near[NF_WARPS];
#else
    __shared__ u32 share[NF_WARPS][768];
#endif
    u32 t = blockIdx.x * blockDim.x + threadIdx.x, i = t / 32, lane = t % 32;
    if (i >= ctr[C_SERVE]) return;
    const u32 id = list[i];
    Lane* L = lanes + id;
    const int ply = L->rq_ply;
    const BPos* p = &L->P[ply];
    const int4 a = *(const int4*)&p->q0, b = *(const int4*)&p->q2;
    nf::Planes planes;
    planes.q0 = (u64)(u32)a.y << 32 | (u32)a.x; planes.q1 = (u64)(u32)a.w << 32 | (u32)a.z;
    planes.q2 = (u64)(u32)b.y << 32 | (u32)b.x; planes.blk = (u64)(u32)b.w << 32 | (u32)b.z;
#ifdef RG_MATCH
#ifdef RG_SHARE
    const u32 mine = who[id], block = id;
#else
    const u32 mine = who[id], block = id * 2 + (mine & 1);
#endif
    const nf::Net net = nets.n[mine >> 1 & (MAX_NETS - 1)];
#else
    const u32 block = id;
#endif
#ifdef NF_WARPNET
    u32 *const kept = (u32*)(near + threadIdx.x / 32), *const far = (u32*)(heads + id);
    for (u32 k = lane; k < sizeof(NetHead) / 4; k += 32) kept[k] = far[k];
    __syncwarp();
    const int v = nf::evaluate_warp(net, planes, p->stm, ply, acc + (size_t)id * RG_STRIDE, near + threadIdx.x / 32, share[threadIdx.x / 32], lane);
    for (u32 k = lane; k < sizeof(NetHead) / 4; k += 32) far[k] = kept[k];
#else
#ifdef NF_CHEAP
    const BPos* before = &L->P[ply ? ply - 1 : 0];
    const int4 c = *(const int4*)&before->q0, d = *(const int4*)&before->q2;
    nf::Planes parent;
    parent.q0 = (u64)(u32)c.y << 32 | (u32)c.x; parent.q1 = (u64)(u32)c.w << 32 | (u32)c.z;
    parent.q2 = (u64)(u32)d.y << 32 | (u32)d.x; parent.blk = (u64)(u32)d.w << 32 | (u32)d.z;
#define NF_BEFORE parent, (u32)before->key,
#else
#define NF_BEFORE
#endif
    int v = nf::evaluate(net, planes, p->stm, ply, NF_BEFORE acc + (size_t)id * NF_STRIDE, heads + id, share[threadIdx.x / 32], lane);
#endif
    if (lane) return;
#ifdef RG_DUEL  // here `evals` is where the lanes' tables begin
    const Cfg& g = duel_cfg[mine & 1];
    evals = (EvalPair*)((short*)evals + (size_t)id * (duel_cfg[0].words + duel_cfg[1].words) + (mine & 1 ? duel_cfg[0].words : 0) + g.o_eval);
    eval_store(evals, g.eval_mask, p->key, v);
#else
    eval_store(evals + (size_t)block * stride, mask, p->key, v);
#endif
    L->rq = 0;
}
#else  // the plain net of the CPU stand-in
__device__ inline u32 net_context(const BPos& p, int persp) {
    u64 opp = side_of(p, persp ^ 1);
    u32 faced = 3 * POPC((knights(p) | bishops(p)) & opp) + 5 * POPC(rooks(p) & opp) + 9 * POPC(queens(p) & opp);
    return rn::context(persp, king_of(p, persp), faced);
}
// The rows of the pieces of `p` that `without` does not have.
__device__ inline int net_rows(const BPos& p, const BPos* without, u32 ctx, int persp, u32* out) {
    u64 b = occ_of(p);
    if (without) b &= (p.q0 ^ without->q0) | (p.q1 ^ without->q1) | (p.q2 ^ without->q2) | (p.blk ^ without->blk);
    int n = 0;
    for (; b; b &= b - 1) {
        int s = CTZ(b);
        out[n++] = rn::feature(ctx, persp, colour_at(p, s), kind_at(p, s), s);
    }
    return n;
}
// Two launches a round: update_k writes the wanted accumulator from the nearest ancestor the lane still has (or
// from the bias), eval_k reads it. The launch boundary orders the writes before the reads.
__global__ void update_k(Lane* lanes, const u32* ctr, rn::Net net, short* acc, const u32* list) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x, i = t / 32, lane = t % 32;
    if (i >= ctr[C_SERVE]) return;
    Lane* L = lanes + list[i];
    const int ply = L->rq_ply;
    short* base = acc + (size_t)list[i] * ACC_WORDS;
    short* here = base + (ply & (RG_SLOTS - 1)) * SLOT_WORDS;
    const BPos pos = L->P[ply];
    int from = ply - 1, last = imax(ply - RG_SLOTS + 1, 0);
    while (from >= last && L->akey[from & (RG_SLOTS - 1)] != L->P[from].key) from--;
    BPos before = pos;
    if (from >= last) before = L->P[from];
    for (int persp = 0; persp < 2; persp++) {
        u32 ctx = net_context(pos, persp), add[34], sub[34];
        int na, ns = 0;
        const short* src = (const short*)net.ft_b;
        if (from >= last && net_context(before, persp) == ctx) {
            src = base + (from & (RG_SLOTS - 1)) * SLOT_WORDS + persp * NW;
            na = net_rows(pos, &before, ctx, persp, add);
            ns = net_rows(before, &pos, ctx, persp, sub);
        } else na = net_rows(pos, nullptr, ctx, persp, add);
        for (int c = lane; c < rn::ACC_CHUNKS; c += 32) rn::acc_chunk(net, here + persp * NW, src, add, na, sub, ns, c);
    }
}
__device__ inline void warp_reduce(long long& lin, int32_t* z1, u32 lane) {  // sums end up in lane 31
#ifdef GPU_EMU
    static long long total = 0;
    static int32_t sums[rn::H1];
    total += lin;
    for (int k = 0; k < rn::H1; k++) sums[k] += z1[k];
    if (lane != 31) return;
    lin = total;
    total = 0;
    for (int k = 0; k < rn::H1; k++) z1[k] = sums[k], sums[k] = 0;
#else
    for (int off = 16; off; off >>= 1) {
        lin += __shfl_xor_sync(0xffffffffu, lin, off);
        for (int k = 0; k < rn::H1; k++) z1[k] += __shfl_xor_sync(0xffffffffu, z1[k], off);
    }
#endif
}
__global__ void eval_k(Lane* lanes, const u32* ctr, rn::Net net, short* acc, const u32* list, EvalPair* evals, u32 stride, u32 mask) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x, i = t / 32, lane = t % 32;
    if (i >= ctr[C_SERVE]) return;
    Lane* L = lanes + list[i];
    const int ply = L->rq_ply, slot = ply & (RG_SLOTS - 1);
    const BPos pos = L->P[ply];
    const short* here = acc + (size_t)list[i] * ACC_WORDS + slot * SLOT_WORDS;
    int count = POPC(occ_of(pos)), bucket = imin(count < 2 ? 0 : (count - 2) * rn::OUT / 32, rn::OUT - 1);
    long long lin = 0;
    int32_t z1[rn::H1];
    for (int k = 0; k < rn::H1; k++) z1[k] = 0;
    for (int c = lane; c < rn::EVAL_CHUNKS; c += 32) {
        int p = c / (NW / 16), j = c % (NW / 16);
        int64_t part = 0;
        rn::eval_chunk(net, here + (pos.stm ^ p) * NW, bucket, p, j, &part, z1);
        lin += part;
    }
    warp_reduce(lin, z1, lane);
    if (lane != 31) return;
    eval_store(evals + (size_t)list[i] * stride, mask, pos.key, rn::finish(net, bucket, lin, z1));
    L->akey[slot] = pos.key;
    L->rq = 0;
}
#endif

// steady_clock can run fast under WSL (2% on 24 December); the raw clock was right.
struct RawClock {
    typedef std::chrono::nanoseconds duration;
    typedef duration::rep rep;
    typedef duration::period period;
    typedef std::chrono::time_point<RawClock> time_point;
    static time_point now() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return time_point(duration(t.tv_sec * 1000000000ll + t.tv_nsec)); }
};
static double seconds_since(RawClock::time_point t) {
    return std::chrono::duration<double>(RawClock::now() - t).count();
}

// Threads that share a loop over the results of a chunk. What an item does may depend on the item alone.
struct Crew {
    std::vector<std::thread> hands;
    std::mutex m;
    std::condition_variable wake, ended;
    std::function<void(int)> body;
    std::atomic<int> next{0};
    int total = 0, left = 0;
    unsigned job = 0;
    bool stop = false;
    explicit Crew(int threads) {
        for (int t = 1; t < threads; t++)
            hands.emplace_back([this] {
                for (unsigned seen = 0;;) {
                    std::unique_lock<std::mutex> l(m);
                    wake.wait(l, [&] { return stop || job != seen; });
                    if (stop) return;
                    seen = job;
                    l.unlock();
                    work();
                    l.lock();
                    if (!--left) ended.notify_one();
                }
            });
    }
    ~Crew() {
        { std::lock_guard<std::mutex> l(m); stop = true; }
        wake.notify_all();
        for (auto& h : hands) h.join();
    }
    void work() { for (int i; (i = next.fetch_add(32)) < total;) for (int k = i; k < i + 32 && k < total; k++) body(k); }
    template <class F>
    void each(int n, F&& f) {
        if (hands.empty() || n < 64) { for (int i = 0; i < n; i++) f(i); return; }
        { std::lock_guard<std::mutex> l(m); body = std::ref(f); total = n; next = 0; left = (int)hands.size(); job++; }
        wake.notify_all();
        work();
        std::unique_lock<std::mutex> l(m);
        ended.wait(l, [&] { return !left; });
    }
};

// With --profile 1 the kernels are timed one by one (the waits themselves cost speed).
#if defined(NF_GENERAL) && defined(RG_FASTNET)
// Single scores of a net, each position from nothing (--scores FILE of port/scores.cpp).
struct ScoreRef { nf::Planes p; int stm, want, pad[2]; };
__global__ void scores_k(const ScoreRef* in, u32 n, nf::Net net, int4* acc, NetHead* heads, int* out) {
#ifdef NF_WARPNET
    __shared__ u32 share[NF_WARPS][NW_LIST + 32];
    __shared__ NetHead near[NF_WARPS];
#else
    __shared__ u32 share[NF_WARPS][768];
#endif
    const u32 t = blockIdx.x * blockDim.x + threadIdx.x, i = t / 32, lane = t % 32;
    if (i >= n) return;
    const nf::Planes p = in[i].p;
#ifdef NF_WARPNET
#ifndef NW_CHAIN
#define NW_CHAIN 6  // the positions before it in the file come first, as plies of one game, so that accumulators are updated on the way (0: each from nothing)
#endif
    NetHead* const kept = near + threadIdx.x / 32;
    for (u32 k = lane; k < 2 * NW_SLOTS; k += 32) kept->ctx[k & 1][k >> 1] = ~0u;
    __syncwarp();
    int v = 0;
    for (int k = (int)i < NW_CHAIN ? (int)i : NW_CHAIN; k >= 0; k--) v = nf::evaluate_warp(net, k ? in[i - k].p : p, in[i - k].stm, NW_CHAIN - k, acc + (size_t)i * RG_STRIDE, kept, share[threadIdx.x / 32], lane
#ifdef RG_WSUB
        , share[threadIdx.x / 32] + NW_LIST  // not looked at
#endif
        );
#else
    const int v = nf::evaluate(net, p, in[i].stm, 0,
#ifdef NF_CHEAP
        p, 0,
#endif
        acc + (size_t)i * NF_STRIDE, heads + i, share[threadIdx.x / 32], lane);
#endif
    if (!lane) out[i] = v;
}
static int check_scores(const nf::Net& net, const std::string& path) {
    std::vector<ScoreRef> refs;
    ScoreRef one;
    FILE* f = fopen(path.c_str(), "rb");
    while (f && fread(&one, sizeof one, 1, f) == 1) refs.push_back(one);
    if (f) fclose(f);
    const u32 n = (u32)refs.size();
    if (!n) { fprintf(stderr, "no scores in %s\n", path.c_str()); return 1; }
    ScoreRef* in = (ScoreRef*)gpu_alloc(n * sizeof(ScoreRef));
    gpu_up(in, refs.data(), n * sizeof(ScoreRef));
    int4* acc = (int4*)gpu_alloc((size_t)n * RG_STRIDE * 16);
    NetHead* heads = (NetHead*)gpu_alloc(n * sizeof(NetHead));
    gpu_fill(heads, 0xff, n * sizeof(NetHead));
    int* out = (int*)gpu_alloc(n * 4);
    LAUNCH_BY(NF_WARPS * 32, scores_k, n * 32, in, n, net, acc, heads, out);
    gpu_sync();
    std::vector<int> got(n);
    gpu_down(got.data(), out, n * 4);
    u32 same = 0;
    long size = 0;
    for (u32 i = 0; i < n; i++) {
        size += std::abs(refs[i].want);
        if (got[i] == refs[i].want) same++;
        else if (i - same < 5) printf("DIFF score %u: cpu %d, here %d\n", i, refs[i].want, got[i]);
    }
    printf("SCORES %u of %u equal to the engine's, mean size %.0f\n", same, n, (double)size / n);
    return same != n;
}
#endif
struct Clock {
    bool on;
    RawClock::time_point t;
    explicit Clock(bool on) : on(on) { if (on) { gpu_sync(); t = RawClock::now(); } }
    void lap(double& sum) {
        if (!on) return;
        gpu_sync();
        sum += seconds_since(t);
        t = RawClock::now();
    }
};
#ifdef RG_DUEL
#define EVALS_AT 0
static Cfg other_cfg;  // player B's
#elif defined(RG_SHARE)
#define EVALS_AT 2 * (size_t)g.o_eval
#else
#define EVALS_AT g.o_eval
#endif
#ifdef RG_SHARE
#define EVALS_STRIDE words_of_lane(g) / 8
#else
#define EVALS_STRIDE g.words / 8
#endif
// The device side: lanes that take jobs as they become free.
struct Device {
    Lane* lanes; short* tables; short* acc; u32 *ctr, *list; Done* done;
#ifdef RG_MATCH
    Nets nets;
    u32* who;
#endif
    // The host works a chunk of rounds behind the card, so that the card never waits for it: AHEAD chunks are queued,
    // each with its own jobs, and leaves its counters in `snap`.
#ifndef RG_AHEAD
#define RG_AHEAD 2
#endif
    static const int AHEAD = RG_AHEAD;
    Job *jobs[AHEAD + 1], *host_jobs[AHEAD + 1];
    u32* snap;
    u32 seen = 0, split_seen = 0, queued = 0, waited = 0;  // results and requests read; chunks launched, chunks waited for
#ifndef GPU_EMU
    cudaStream_t stream = 0;
    cudaEvent_t ready[AHEAD];
    cudaEvent_t mark[AHEAD + 2][2];  // with --gaps 1: when the card began and ended each chunk
#endif
#ifdef RG_HOT
    int4* hot;
#endif
#ifdef RG_PROFILE
    unsigned long long* cycles;
    void print_cycles() {
        static const char* name[RG_PROF] = {"load", "-", "rootorder", "evalwait", "evaled", "probcut", "gen", "list quiets", "captures", "return", "ret", "after", "rootafter", "rootend", "root", "rootnext", "-", "score filter", "score", "next", "move", "futile", "go", "reduce", "enter", "body", "knights"};
        unsigned long long c[RG_PROF + 5], sum = 0;
        gpu_down(c, cycles, sizeof c);
        for (int k = 0; k < RG_PROF; k++) sum += c[k];
        printf("cycles a warp and launch: %.0f\n", (double)sum / c[RG_PROF]);
        printf("STEP a warp's whole time %.0f cycles, the slowest of a launch %.0f, warps a launch %.0f; requests a round %.0f of %d games\n", (double)c[RG_PROF + 1] / c[RG_PROF], (double)c[RG_PROF + 3] / c[RG_PROF + 4],
               (double)c[RG_PROF] / c[RG_PROF + 4], (double)served / std::max(launched, 1ull), count);
        for (int k = 0; k < RG_PROF; k++) printf("  %-12s %8.0f %5.1f%%\n", name[k], (double)c[k] / c[RG_PROF], 100.0 * c[k] / sum);
    }
#endif
    Cfg g;
#ifndef RG_FASTNET
    rn::Net net;
    typedef rn::Net NetT;
#ifdef RG_MATCH
    NetHead* heads;
#endif
#else
    nf::Net net;
    NetHead* heads;
    typedef nf::Net NetT;
#endif
    int count, budget = 12, rounds = 16, keep = 0;
#ifdef RG_WARPGAME
    int slots = 224, slice = 15000;  // warps at once; thousand cycles a launch
    int for_net = 0, for_moves = 0;  // processors of the net and of the moves; the rest walk the trees
    int half_net = 0, half_moves = 0;  // 1: and half the warps of one more
    bool balance = false;            // the split follows who waits (--parts auto)
    int processors = 0;
    std::vector<int> number_of;      // their numbers
    u8 *parts = nullptr, *host_parts = nullptr;
    u32 idle_seen[4] = {0, 0, 0, 0};
    double idle_sum[4] = {0, 0, 0, 0};
    int watched = 0, moved = 0;
    void find_processors() {
#ifdef GPU_EMU
        processors = 4;
        for (int i = 0; i < 4; i++) number_of.push_back(i);
#else
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        processors = prop.multiProcessorCount;
        u32* seen = (u32*)gpu_alloc(MOST_PROCESSORS * 4);
        processors_k<<<processors * 16, 32>>>(seen);
        std::vector<u32> got(MOST_PROCESSORS);
        gpu_sync();
        gpu_down(got.data(), seen, MOST_PROCESSORS * 4);
        cudaFree(seen);
        for (int i = 0; i < MOST_PROCESSORS; i++) if (got[i]) number_of.push_back(i);
        if ((int)number_of.size() != processors) printf("processors: %d by the driver, %zu seen\n", processors, number_of.size());
#endif
    }
    ~Device() { if (parts && for_net) printf("SPLIT net %d, moves %d, walkers %d of %d processors%s%s%s\n", for_net, for_moves, processors - for_net - for_moves, processors, balance ? ", found by itself" : "", half_net ? ", half a one more for the net" : "", half_moves ? ", half a one more for the moves" : ""); }
    void deal_parts() {  // in the kernels' own order: launches from now on have the new split
        if (number_of.empty()) find_processors();
        if (!parts) { parts = (u8*)gpu_alloc(2 * MOST_PROCESSORS); host_parts = (u8*)pinned(2 * MOST_PROCESSORS * 64); }
        u8* const h = host_parts + moved++ % 64 * 2 * MOST_PROCESSORS;
        memset(h, for_net ? (int)W_WALK : (int)PART_ALL, 2 * MOST_PROCESSORS);
        const int nets_ = 2 * for_net + half_net, both = nets_ + 2 * for_moves + half_moves;
        for (int i = 0; i < 2 * (int)number_of.size() && for_net; i++) h[number_of[i / 2] + i % 2 * MOST_PROCESSORS] = i < nets_ ? W_NET : i < both ? W_MOVES : W_WALK;
#ifdef GPU_EMU
        memcpy(parts, h, 2 * MOST_PROCESSORS);
#else
        cudaMemcpyAsync(parts, h, 2 * MOST_PROCESSORS, cudaMemcpyHostToDevice, stream);
#endif
    }
    // Every 64 launches: a processor goes from the part that waits most to the one that waits least, if about one stands idle there. The next 64 show whether that was
    // right, by the evaluations served: if there are fewer than before, it goes back, and that change is not tried again. The first launches do not count: every game is
    // at its start then.
    double work = 0, work_before = 0;
    int undo[2] = {0, 0}, trying = -1;
    u32 barred = 0, split_at = 0;
    void watch(const u32* c) {
        if (!balance) return;
        for (int k = 0; k < 3; k++) { idle_sum[k] += (double)(c[C_IDLE + k] - idle_seen[k]) * 256; idle_seen[k] = c[C_IDLE + k]; }
        if (++watched < 64) return;
        work = (double)(c[C_SPLIT] - split_at); split_at = c[C_SPLIT];
        const double a_processor = (double)slots / processors * slice * 1000.0 * watched;  // cycles of one processor's warps
        double spare[3];
        for (int k = 0; k < 3; k++) { spare[k] = idle_sum[k] / a_processor; idle_sum[k] = 0; }
        watched = 0;
        if (launched < 256) return;
        if (trying >= 0) {
            const bool worse = work < work_before * 0.998;
            if (worse) { for_net = undo[0]; for_moves = undo[1]; barred |= 1u << trying; deal_parts(); }
            trying = -1;
            if (worse) return;
        }
        int count_[3] = {processors - for_net - for_moves, for_net, for_moves}, most = 0, least = 0;
        for (int k = 1; k < 3; k++) { if (spare[k] > spare[most]) most = k; if (spare[k] / count_[k] < spare[least] / count_[least]) least = k; }
        if (most == least || spare[most] < 0.7 || count_[most] < 2 || (barred >> (most * 3 + least) & 1)) return;
        undo[0] = for_net; undo[1] = for_moves; trying = most * 3 + least; work_before = work;
        const int step = std::min(std::max(1, (int)(spare[most] / 2)), count_[most] - 1);
        count_[most] -= step; count_[least] += step;
        for_net = count_[W_NET]; for_moves = count_[W_MOVES];
        deal_parts();
    }
    Rings* rings; u32 *ids, *row; Room* rooms;
#ifdef RG_WPROF
    unsigned long long* prof;
    void print_prof() {
        static const char* name[] = {"enter", "body", "net", "evaled", "probcut", "next", "move", "reduce", "after", "return", "ret", "root", "rootnext", "rootafter", "rootend", "go", "gen", "score", "futile", "fifty", "knights", "stale", "rootorder"};
        unsigned long long c[4 * PH_COUNT + 48];
        gpu_down(c, prof, sizeof c);
        double sum = 0;
        for (int k = 0; k < PH_COUNT; k++) sum += (double)c[2 * k];
        const double nodes = (double)std::max(c[2 * PH_ENTER + 1], 1ull);
        {
            const double turns = 2.0 * PH_COUNT;
            (void)turns;
            const double all[3] = {(double)(processors - for_net - for_moves) * 16 * W_GROUPS, (double)for_net * 16, (double)for_moves * 16};  // warps, or games' places, of each part
            double busy[3] = {0, 0, 0};
            for (int k = 0; k < PH_COUNT; k++) busy[w_part_of(k)] += (double)c[2 * k];
            for (int k = 0; k < 3; k++) if (all[k] > 0) printf("WPROF %s: waiting for work %.1f%% of the time\n", k == 0 ? "walkers" : k == 1 ? "net" : "moves", 100 * c[4 * PH_COUNT + 42 + k] / std::max(1.0, busy[k] + c[4 * PH_COUNT + 42 + k]));
        }
        printf("WPROF cycles a node: %.0f over %.0f nodes\n", sum / nodes, nodes);
#ifdef RG_WSUB
        static const char* part[31] = {"net: king blocks, nearest", "net: accumulator", "net: rows", "net: list", "net: inputs", "net: sums", "net: tail", "go: exchange", "go: make", "go: store", "go: check", "go: call",
                                       "gen: reach", "gen: checks", "gen: threats", "gen: sets", "gen: emit", "gen: rest", "gen: captures", "gen: frame", "body: before", "body: corrections", "body: probe", "body: after", "net: pairs' rows named", "net: relations' rows", "net: pairs found", "net: pieces' rows named", "net: clip"};
        for (int k = 0; k < 31; k++) if (part[k]) printf("  SUB %-26s %7.0f a node\n", part[k], (double)c[2 * PH_COUNT + k] / nodes);
#endif
        for (int k = 0; k < PH_COUNT; k++) if (c[2 * k + 1]) printf("  %-10s %6.1f%%  %8.0f cycles each, %.3f a node, %3.0f%% of the threads\n", k < 23 ? name[k] : "store", 100 * c[2 * k] / sum, (double)c[2 * k] / c[2 * k + 1], c[2 * k + 1] / nodes, 100.0 * c[2 * PH_COUNT + 40 + 2 * k] / std::max(c[2 * PH_COUNT + 41 + 2 * k], 1ull));
    }
#endif
#endif
    int every_gen = 1, every_list = 1, every_root = 1;  // these steps run in every n-th round only
    unsigned turn = 0;
    bool profile = false;
    double t_step = 0, t_prep = 0, t_net = 0;
    bool gaps = false;
    double t_launch = 0, t_wait = 0, t_fetch = 0;  // of the host in run(): giving orders, waiting for the card, results
    double card_idle = 0, card_busy = 0;           // with --gaps 1, by the card's own clock
    unsigned long long served = 0, launched = 0;
    StepCfg step_cfg() const {
#ifdef RG_FIXED
        if (!StepCfg::fits(g)) { fprintf(stderr, "this program is built for another player\n"); exit(2); }
        StepCfg c;
        static_cast<CfgBase&>(c) = g;
        return c;
#else
        return g;
#endif
    }
    Device(const Cfg& cfg, const NetT& net, int count) : g(cfg), net(net), count(count) {
        lanes = (Lane*)gpu_alloc((size_t)count * sizeof(Lane));
#if defined(RG_FAR) || defined(RG_HOST)
        if (g.far_sets) {
            const size_t each = (size_t)PLAYERS * g.far_sets * 4 * sizeof(Slot), near = std::min((size_t)g.near_lanes, (size_t)count);
            g.near_lanes = (u32)near;
            if (near) g.near_tt = (Slot*)gpu_alloc(near * each);
            if (near < (size_t)count) g.far = (Slot*)pinned((count - near) * each);
            printf("hash tables: %zu MB on the card for %zu games, %zu MB of the host's memory for %zu\n", near * each >> 20, near, (count - near) * each >> 20, count - near);
        }
#else
        if (g.far_sets) { fprintf(stderr, "a second hash level needs a program built with -DRG_FAR\n"); exit(2); }
#endif
        tables = (short*)gpu_alloc((size_t)count * words_a_lane(g) * 2);
#ifndef RG_FASTNET
        acc = (short*)gpu_alloc((size_t)count * ACC_BYTES);
#ifdef RG_MATCH
        heads = (NetHead*)gpu_alloc((size_t)count * sizeof(NetHead));
#endif
#else
        acc = (short*)gpu_alloc((size_t)count * RG_STRIDE * 16);
        heads = (NetHead*)gpu_alloc((size_t)count * sizeof(NetHead));
        gpu_fill(heads, 0xff, (size_t)count * sizeof(NetHead));  // no accumulator yet
#endif
        ctr = (u32*)gpu_alloc(C_COUNT * 4);
        list = (u32*)gpu_alloc((size_t)count * 4);
#ifdef RG_WARPGAME
        rings = (Rings*)gpu_alloc(sizeof(Rings)); ids = (u32*)gpu_alloc((size_t)w_ring((u32)count) * W_PARTS * 4); row = (u32*)gpu_alloc((size_t)w_ring((u32)count) * W_PARTS * 4);
        rooms = (Room*)gpu_alloc((size_t)count * sizeof(Room));
#ifdef RG_WPROF
        prof = (unsigned long long*)gpu_alloc((4 * PH_COUNT + 48) * 8);
#endif
#endif
        // In the host's memory, where the card writes each result itself: a copy out, in whatever stream, waited for the
        // chunk after, and the card then stood still for as long as the host worked.
        done = (Done*)pinned((size_t)count * 2 * sizeof(Done));
        for (int k = 0; k <= AHEAD; k++) {
            jobs[k] = (Job*)gpu_alloc((size_t)count * sizeof(Job));
            host_jobs[k] = (Job*)pinned((size_t)count * sizeof(Job));
        }
        snap = (u32*)pinned(AHEAD * C_COUNT * 4);
#ifndef GPU_EMU
        for (auto& e : ready) cudaEventCreateWithFlags(&e, cudaEventBlockingSync | cudaEventDisableTiming);
        for (auto& e : mark) for (auto& x : e) cudaEventCreate(&x);
#endif
#ifdef RG_MATCH
        who = (u32*)gpu_alloc((size_t)count * 4);
        for (u32 i = 0; i < MAX_NETS; i++) nets.n[i] = net;
#endif
#ifdef RG_HOT
        hot = (int4*)gpu_alloc((size_t)(count + A_WARP - 1) / A_WARP * 32 * HOT * 16);
        LAUNCH(empty_k, count, lanes, (u32)count, hot);
#endif
#ifdef RG_PROFILE
        cycles = (unsigned long long*)gpu_alloc((RG_PROF + 5) * 8);
#endif
    }
    static void* pinned(size_t bytes) {
#ifdef GPU_EMU
        return calloc(bytes, 1);
#else
        void* p = nullptr;
        if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) != cudaSuccess) { fprintf(stderr, "out of host memory\n"); exit(1); }
        return p;
#endif
    }
    static size_t words_a_lane(const Cfg& g) {
#ifdef RG_DUEL
        return (size_t)g.words + other_cfg.words;
#else
        return (size_t)words_of_lane(g);
#endif
    }
    static size_t bytes_a_lane(const Cfg& g) {
        size_t n = sizeof(Lane) +
#ifdef RG_WARPGAME
            sizeof(Room) +
#endif
            words_a_lane(g) * 2 + ACC_BYTES + 4 + 2 * sizeof(Done) + (AHEAD + 1) * sizeof(Job);
#ifdef RG_HOT
        n += HOT * 16 * RG_GAP;
#endif
        return n;
    }
    unsigned long long open_nodes() {
#ifndef GPU_EMU
        now_stream = stream;
#endif
        unsigned long long sum = 0;
        void* d = gpu_alloc(8);
        gpu_up(d, &sum, 8);
        LAUNCH(open_k, count, lanes, (u32)count, (unsigned long long*)d HOT_PASS);
        gpu_sync();
        gpu_down(&sum, d, 8);
        u32 c[C_COUNT];
        gpu_down(c, ctr, sizeof c);
        for (u32 i = seen; i != c[C_DONE]; i++) {  // finished, but not returned by run() yet
            sum += done[i % (2 * (u32)count)].r.nodes - done[i % (2 * (u32)count)].spent;
        }
        return sum;
    }
    // --- a program that hangs says where: RG_STUCK=SECONDS. Of a launch that does not end only a program built with -DRG_WHERE can tell the steps.
#ifdef RG_WARPGAME
    static std::string step_name(int k) { static const char* name[] = W_STEP_NAMES; return k >= 0 && k < (int)(sizeof name / sizeof *name) ? name[k] : std::to_string(k); }
    void tell_games() {
        Rings now; u32 c[C_COUNT]; std::vector<Room> all(count);
        gpu_down(&now, rings, sizeof now); gpu_down(c, ctr, sizeof c); gpu_down(all.data(), rooms, count * sizeof(Room));
        int at[PH_COUNT + 1] = {0}, unborn = 0; unsigned long long nodes = 0;
        for (auto& r : all) { if (!r.live) unborn++; else at[std::min(std::max(r.phase, 0), (int)PH_COUNT)]++; nodes += r.nodes; }
        printf("launch %u: waiting walk %u net %u moves %u, done %u, evaluations %u, nodes %llu, not begun %d, phases", queued, now.of[0].tail - now.of[0].head, now.of[1].tail - now.of[1].head, now.of[2].tail - now.of[2].head, c[C_DONE], c[C_SPLIT], nodes, unborn);
        for (int k = 0; k <= PH_COUNT; k++) if (at[k]) printf(" %s:%d", k < PH_COUNT ? step_name(k).c_str() : "out-of-range", at[k]);
        printf("\n"); fflush(stdout);
    }
#endif
    double last_news = 0;
    u32 news[2] = {0, 0};
    u32* where = nullptr;
    void look_for_news(const u32* c) {
        static const double limit = getenv("RG_STUCK") ? atof(getenv("RG_STUCK")) : 0;
        if (!limit) return;
        const double now = std::chrono::duration<double>(RawClock::now().time_since_epoch()).count();
        if (!last_news || c[C_DONE] != news[0] || c[C_SPLIT] != news[1]) { last_news = now; news[0] = c[C_DONE]; news[1] = c[C_SPLIT]; return; }
        if (now - last_news < limit) return;
        printf("STUCK: launches go on (%u so far), but for %.1f s no search has ended and no position was evaluated: games are lost or go round without an evaluation\n", queued, now - last_news);
#ifdef RG_WARPGAME
        gpu_sync(); tell_games(); tell_games();
#endif
        fflush(stdout); exit(4);
    }
    void tell_launch(double s) {
        printf("STUCK: launch %u has not ended after %.1f s; before it %u searches had ended, %u evaluations\n", waited, s, news[0], news[1]);
#if defined(RG_WHERE) && defined(RG_WARPGAME)
        for (int look = 0; look < 2; look++) {
            std::map<int, std::pair<int, std::string>> at;
            for (int i = 0; i < slots * 16; i++) if (const u32 v = ((volatile u32*)where)[i]) { auto& a = at[v & 255]; if (a.first++ < 3) a.second += " warp " + std::to_string(i / 16) + "." + std::to_string(i % 16) + " game " + std::to_string((int)(v >> 8) - 1) + ","; }
            printf("groups of threads by step%s:\n", look ? ", half a second later" : "");
            for (auto& a : at) printf("  %-14s %6d  %s\n", a.first == 254 ? "waits for work" : a.first == 255 ? "has left" : step_name(a.first).c_str(), a.second.first, a.first < 254 ? a.second.second.c_str() : "");
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
#else
        printf("(which step: only a program built with -DRG_WHERE can tell)\n");
#endif
        fflush(stdout); _exit(4);
    }
    // Queues the jobs and some rounds, and returns searches that have finished: those of the chunk before, so an early
    // call may return none.
    void run(const std::vector<Job>& next, std::vector<Done>& out) {
        if (!next.empty()) memcpy(next_jobs(), next.data(), next.size() * sizeof(Job));
        run((int)next.size(), out);
    }
    Job* next_jobs() { return host_jobs[queued % (AHEAD + 1)]; }  // where the jobs of the next chunk may be written
    void run(int n, std::vector<Done>& out) {
        auto t = RawClock::now();
        auto lap = [&](double& sum) { const auto now = RawClock::now(); sum += std::chrono::duration<double>(now - t).count(); t = now; };
#ifndef GPU_EMU
        now_stream = stream;
        if (gaps) cudaEventRecord(mark[queued % (AHEAD + 2)][0], stream);
#endif
        if (n) {
            const int turn = queued % (AHEAD + 1);
#ifdef GPU_EMU
            gpu_up(jobs[turn], host_jobs[turn], n * sizeof(Job));
#else
            cudaMemcpyAsync(jobs[turn], host_jobs[turn], n * sizeof(Job), cudaMemcpyHostToDevice, stream);
#endif
            LAUNCH(tables_k, n * 32, jobs[turn], n, tables, g, keep);
#ifdef RG_MATCH
            LAUNCH(start_k, n, jobs[turn], n, lanes HOT_PASS WHO_PASS, heads);
#else
            LAUNCH(start_k, n, jobs[turn], n, lanes HOT_PASS);
#endif
        }
#ifdef RG_WARPGAME
        if (n) { LAUNCH(ring_k, n, jobs[queued % (AHEAD + 1)], n, rings, ids, (u32)count, rooms, for_net ? (int)W_ROOTS : (int)W_WALK); LAUNCH(ring_end_k, 1, n, rings, for_net ? (int)W_ROOTS : (int)W_WALK); }
        rounds = 1;
        if (!parts) deal_parts();
#if defined(RG_WHERE) && !defined(GPU_EMU)
        if (!where) { where = (u32*)pinned((size_t)slots * 16 * 4); memset(where, 0, (size_t)slots * 16 * 4); u32* d; cudaHostGetDevicePointer((void**)&d, where, 0); cudaMemcpyToSymbol(w_where, &d, sizeof d); }
#endif
        LAUNCH_BY(32, warp_k, slots * 32, lanes, (u32)count, tables, step_cfg(), ctr, done, (u32)slice * 1000u, rings, ids, rooms, (u32)slots, parts WHO_PASS, NETS_PASS, (int4*)acc, heads,
                  (EvalPair*)(tables + EVALS_AT), EVALS_STRIDE, g.eval_mask W_PROF_PASS);
        LAUNCH(ring_rest_k, w_ring(count) * W_PARTS, ids, row, rings, (u32)count); LAUNCH(ring_ends_k, W_PARTS, rings); LAUNCH(ring_clear_k, w_ring(count) * W_PARTS, ids, (u32)count);
        std::swap(ids, row);
        if (const char* tell = getenv("RG_TELL"); tell && queued < (u32)atoi(tell)) {  // where the games stand after each launch
            gpu_sync();
            tell_games();
        }
#else
        const StepCfg fixed = step_cfg();
        for (int r = 0; r < rounds; r++) {
            Clock c(profile);
            LAUNCH_BY(STEP_BLOCK, step_k, (count + A_WARP - 1) / A_WARP * 32, lanes, (u32)count, tables, fixed, ctr, list, done, budget,
                      (turn % every_gen ? 0 : ALLOW_GEN) | (turn % every_list ? 0 : ALLOW_LISTS) | (turn % every_root ? 0 : ALLOW_ROOT) HOT_PASS WHO_PASS PROF_PASS);
            turn++;
            c.lap(t_step);
            LAUNCH(prepare_k, 1, ctr PROF_PASS);
#ifdef GPU_EMU
            LAUNCH(update_k, count * 32, lanes, ctr, net, acc, list);
            LAUNCH(eval_k, count * 32, lanes, ctr, net, acc, list, (EvalPair*)(tables + EVALS_AT), EVALS_STRIDE, g.eval_mask);
#else
            c.lap(t_prep);
            net_k<<<(count + NF_WARPS - 1) / NF_WARPS, NF_WARPS * 32, 0, now_stream>>>(lanes, ctr, NET_PASS, (int4*)acc, heads, list, (EvalPair*)(tables + EVALS_AT), EVALS_STRIDE, g.eval_mask);
#endif
            c.lap(t_net);
        }
#endif
        out.clear();
#ifdef GPU_EMU
        memcpy(snap + queued % AHEAD * C_COUNT, ctr, C_COUNT * 4);
#else
        cudaMemcpyAsync(snap + queued % AHEAD * C_COUNT, ctr, C_COUNT * 4, cudaMemcpyDeviceToHost, stream);
        cudaEventRecord(ready[queued % AHEAD], stream);
        if (gaps) cudaEventRecord(mark[queued % (AHEAD + 2)][1], stream);
#endif
        queued++;
        lap(t_launch);
#ifndef GPU_EMU
        now_stream = 0;
#endif
        if (queued - waited < (u32)AHEAD) return;
#ifndef GPU_EMU
        // Asked now and then instead of waited for: under WSL the driver's wait keeps a whole CPU core busy, blocking or not.
        // The next chunk is queued already, so a late look costs the card nothing.
        cudaError_t e;
        static const double limit = getenv("RG_STUCK") ? atof(getenv("RG_STUCK")) : 0;
        const auto asked = RawClock::now();
        while ((e = cudaEventQuery(ready[waited % AHEAD])) == cudaErrorNotReady) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            if (limit && std::chrono::duration<double>(RawClock::now() - asked).count() > limit) tell_launch(limit);
        }
        if (e != cudaSuccess) { fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); exit(1); }
        if (gaps && waited) {
            cudaEvent_t *was = mark[(waited - 1) % (AHEAD + 2)], *is = mark[waited % (AHEAD + 2)];
            cudaEventSynchronize(is[1]);
            float idle = 0, busy = 0;
            cudaEventElapsedTime(&idle, was[1], is[0]); cudaEventElapsedTime(&busy, is[0], is[1]);
            card_idle += idle / 1e3; card_busy += busy / 1e3;
        }
#endif
        lap(t_wait);
        const u32* c = snap + waited % AHEAD * C_COUNT;
        const u32 finished = c[C_DONE];
        look_for_news(c);
        served += c[C_SPLIT] - split_seen;
        split_seen = c[C_SPLIT];
#ifdef RG_WARPGAME
        watch(c);
#endif
        waited++;
        launched += rounds;
        while (seen != finished) {
            const u32 ring = 2 * (u32)count, at = seen % ring, n = std::min(finished - seen, ring - at);
            out.insert(out.end(), done + at, done + at + n);
            seen += n;
        }
        lap(t_fetch);
    }
};

#include "rdgames.h"
#include "rddatagen.h"
#if defined(RG_TUNE) && defined(RG_MATCH)
#include "rdtune.h"
#endif
#ifdef NF_TEST
#include "nettest.h"
#endif

// A player: the search's tables and features, its nodes a move and what it keeps between moves.
#ifndef GPU_EMU
// Two devices, each with half of the games and a stream of its own, behind the face of one: while one half's games are in the
// step kernel, the other half's can be in the net's.
struct Halves {
    Device a, b;
    Cfg& g;
    int count, budget = 2, rounds = 16, keep = 0;
    std::vector<Job> part[2];
    std::vector<Done> got;
    static int first(int count) { return count / 2 / (int)(A_WARP * 2) * (int)(A_WARP * 2); }
    Halves(const Cfg& cfg, const nf::Net& net, int count) : a(cfg, net, first(count)), b(cfg, net, count - first(count)), g(a.g), count(count) {
        cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking);
    }
    void run(const std::vector<Job>& next, std::vector<Done>& out) {
        for (auto& p : part) p.clear();
        for (Job j : next) { const bool second = j.lane >= a.count; if (second) j.lane -= a.count; part[second].push_back(j); }
        b.g.par = a.g.par;
        out.clear();
        for (int k = 0; k < 2; k++) {
            Device& d = k ? b : a;
            d.budget = budget; d.rounds = rounds; d.keep = keep;
            d.run(part[k], got);
            for (Done x : got) { if (k) x.lane += a.count; out.push_back(x); }
        }
    }
    unsigned long long open_nodes() { return a.open_nodes() + b.open_nodes(); }
};
#endif
struct Player {
    Cfg g = {};
    int keep = 0;
    u32 nodes = 0;
    std::string text;
    Player() { g.far_depth = 3; g.eval_bits = 11; g.tt_bits = 9; g.cont_bits = 0; g.corr_bits = 10; g.counter = g.capture = g.threat = g.singular = g.probcut = 1; }
    bool set(const std::string& spec) {
        text += (text.empty() ? "" : " ") + spec;
        size_t at = 0;
        while (at < spec.size()) {
            size_t end = std::min(spec.find(' ', at), spec.size()), eq = spec.find('=', at);
            std::string k = spec.substr(at, end - at);
            at = end + 1;
            if (k == "full") { g.tt_bits = 18; g.cont_bits = -1; g.corr_bits = 14; continue; }
            if (eq == std::string::npos || eq > end) return false;
            int v = std::stoi(k.substr(k.find('=') + 1));
            k = k.substr(0, k.find('='));
            if (k == "tt") g.tt_bits = v; else if (k == "tt8") g.tt8 = v; else if (k == "eval") g.eval_bits = v; else if (k == "cont") g.cont_bits = v; else if (k == "corr") g.corr_bits = v;
            else if (k == "counter") g.counter = v; else if (k == "capture") g.capture = v; else if (k == "threat") g.threat = v;
            else if (k == "singular") g.singular = v; else if (k == "probcut") g.probcut = v; else if (k == "keep") keep = v;
            else if (k == "nodes") nodes = v; else if (k == "soft") g.soft_limit = v; else if (k == "rule") g.soft_rule = v; else if (k == "far") g.far_sets = v; else if (k == "fardepth") g.far_depth = v; else if (k == "near") g.near_lanes = v;
            else if (k == "lazy") g.lazy = v; else if (k == "qcap") g.qcap = v; else if (k == "see") g.see = v; else return false;
        }
        return true;
    }
};

int main(int argc, char** argv) {
    int lanes = 1024, depth = 40, budget = 12, rounds = 16;
    u32 nodes = 1000;
    double seconds = 0, nettest = 0, warm = 0;  // --warm: seconds of --seconds that do not count
    DataRun data;
    std::vector<std::string> tune;  // --tune KEY=VALUE,...: cuda/rdtune.h
    std::string matches_path, stop_path, resume_path, scores_path, net_path, net_b_path, ref_path, starts_path, games_path;
    int games = 0, threads = 1;
    bool halves = false;  // --halves 1: a tune's games in two halves with a stream each
    u32 used = 0;  // --used N: reference searches with a limit N higher that start with N nodes used up; same results expected
    size_t ballast = 0;
    bool profile = false, gaps = false, follow = false;  // --follow 1: the list of matches may grow while they are played
    int every_gen = 1, every_list = 1, every_root = 1, skip = 0, slots = 0, slice = 15000, for_net = 0, for_moves = 0, half_net = 0, half_moves = 0;
#ifndef GPU_EMU
    cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);  // wait asleep, not spinning a CPU core
#endif
    Player a_side, b_side;  // --a "tt=9 keep=7 ...", --b for a match
    Cfg& g = a_side.g;
    bool match = false;
    std::string judge_path, end_text;  // --end WIN:PLIES:DRAW:PLIES:FROM (EndRule)
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        if (eq != std::string::npos) {
            if (!a_side.set(a)) return 2;
            continue;
        }
        if (i + 1 >= argc) return 2;
        std::string v = argv[++i];
        if (a == "--a" || a == "--b") {
            match |= a == "--b";
            if (!(a == "--a" ? a_side : b_side).set(v)) { fprintf(stderr, "bad player: %s\n", v.c_str()); return 2; }
            continue;
        }
        if (a == "--judge") { judge_path = v; continue; }
        if (a == "--end") { end_text = v; if (!Game::rule().parse(v)) { fprintf(stderr, "--end WIN:PLIES:DRAW:PLIES:FROM\n"); return 2; } continue; }
        if (a == "--end-study") {  // other end rules, separated by commas, only counted: what they would have changed
            std::istringstream w(v);
            for (std::string x; std::getline(w, x, ',');) { end_study.rows.push_back({}); if (!end_study.rows.back().rule.parse(x)) { fprintf(stderr, "bad end rule: %s\n", x.c_str()); return 2; } }
            continue;
        }
        if (a == "--net") net_path = v; else if (a == "--net-b") net_b_path = v; else if (a == "--ref") ref_path = v; else if (a == "--starts") starts_path = v;
        else if (a == "--matches") matches_path = v;  // lines "A B pairs first-opening netfileA:layout netfileB:layout"
        else if (a == "--stop") stop_path = v;  // a file whose appearance ends the run
        else if (a == "--datagen") data.out = v;  // training games into this file, with --games, --seed, --first, --nodes
        else if (a == "--seed") data.seed = std::stoull(v); else if (a == "--first") data.first = std::stoul(v);
        else if (a == "--halt") data.halt = std::stod(v); else if (a == "--windows") data.windows = v;
        else if (a == "--drop") data.drop = std::stoi(v);
        else if (a == "--slots") slots = std::stoi(v); else if (a == "--slice") slice = std::stoi(v); else if (a == "--parts") { if (v == "auto") for_net = -1; else { for_net = std::stoi(v); for_moves = std::stoi(v.substr(v.find(':') + 1)); half_net = v.substr(0, v.find(':')).find(".5") != std::string::npos; half_moves = v.substr(v.find(':')).find(".5") != std::string::npos; } }  // NET:MOVES processors, or auto  // of a warp a game
        else if (a == "--halves") halves = std::stoi(v);
        else if (a == "--used") used = std::stoul(v);
        else if (a == "--scores") scores_path = v;
        else if (a == "--tune") { std::istringstream w(v); for (std::string x; std::getline(w, x, ',');) tune.push_back(x); }
        else if (a == "--warm") warm = std::stod(v); else if (a == "--resume") resume_path = v;  // timings: go on from random plies of these games
        else if (a == "--dump") games_path = v; else if (a == "--games") games = std::stoi(v);
        else if (a == "--lanes") lanes = std::stoi(v); else if (a == "--nodes") nodes = std::stoul(v);
        else if (a == "--budget") budget = std::stoi(v); else if (a == "--rounds") rounds = std::stoi(v);
        else if (a == "--skip") skip = std::stoi(v);  // a match starts at this opening of the file
        else if (a == "--gen") every_gen = std::stoi(v); else if (a == "--list") every_list = std::stoi(v);
        else if (a == "--root") every_root = std::stoi(v);
        else if (a == "--nettest") nettest = std::stod(v);  // seconds a timing
        else if (a == "--threads") threads = std::stoi(v); else if (a == "--gaps") gaps = std::stoi(v);
        else if (a == "--profile") profile = std::stoi(v); else if (a == "--follow") follow = std::stoi(v); else if (a == "--late") g.late = std::stoi(v);
        else if (a == "--ballast") ballast = std::stoul(v);  // MB of the card taken, written once and never used, to see what a full card costs
        else if (a == "--seconds") seconds = std::stod(v); else if (a == "--depth") depth = std::stoi(v);
        else return 2;
    }
    if (end_text.empty() && !tune.empty()) Game::rule().draw = 20;  // the tune program's rule from its start; matches of nets had no draws by score
#ifndef NF_GENERAL
    rn::HostNet host(net_path.c_str());
#endif
    auto upload = [](const void* data, size_t bytes) { void* d = gpu_alloc(bytes); gpu_up(d, data, bytes); return d; };
#ifndef RG_FASTNET
    rn::Net net = host.net;
#elif defined(NF_GENERAL)  // --net FILE:LAYOUT, and --net-b FILE:LAYOUT for player B
    auto load = [&](const std::string& spec) {
        size_t c = spec.rfind(':');
        if (c == std::string::npos) { fprintf(stderr, "a net is FILE:LAYOUT here\n"); exit(2); }
        ng::HostNet h(spec.substr(0, c), spec.substr(c + 1));
        return nf::make_net(h, upload);
    };
#ifdef RG_MATCH
    std::vector<MatchJob> matches;
    if (!matches_path.empty()) {
        matches = read_matches(matches_path);
        if (matches.empty()) { fprintf(stderr, "no matches in %s\n", matches_path.c_str()); return 2; }
        net_path = matches[0].net[0];
    }
#endif
    const nf::Net net = load(net_path), net_b = net_b_path.empty() ? net : load(net_b_path);
    if (!scores_path.empty()) return check_scores(net, scores_path);
#else
    nf::Net net = nf::make_net(host.net, upload);
#endif
    auto cycles = build_cycles(g.cycles.mul_a, g.cycles.mul_b);
    g.cycles.slot = (const Cycle*)upload(cycles.data(), cycles.size() * sizeof(Cycle));
    auto filter = cycle_filter(cycles);
    g.cycles.filter = (const u32*)upload(filter.data(), filter.size() * 4);
#ifdef RG_WARPGAME
    const auto small = w_table();
    g.table = (const u64*)upload(small.data(), small.size() * 8);
#endif
    std::vector<Params> sets(1);
    set_params(sets[0], TP_DEFAULT);

    std::vector<Ref> refs;
    if (!ref_path.empty()) {
        FILE* f = fopen(ref_path.c_str(), "rb");
        TuneRefHead h;  // of port/enginerefs.cpp: searches by the engine itself, each with one of several sets of constants
        if (!f || fread(&h, sizeof h, 1, f) != 1 || memcmp(h.magic, "RDREFS2", 8)) { fprintf(stderr, "no reference file of this version\n"); return 1; }
        // older files have fewer constants: without the 17th there is no double extension, the others were not yet for tuning
        fseek(f, 0, SEEK_END);
        const long ints = (ftell(f) - (long)sizeof h - (long)h.n * (long)sizeof(Ref)) / 4 / h.sets;
        fseek(f, sizeof h, SEEK_SET);
        if (ints > TP_COUNT || ints < TP_SEDBL) { fprintf(stderr, "the reference file has %ld constants a set, not %d\n", ints, (int)TP_COUNT); return 1; }
        std::vector<int> values;
        for (int k = 0; k < h.sets; k++) { values.insert(values.end(), TP_DEFAULT, TP_DEFAULT + TP_COUNT); if (ints <= TP_SEDBL) values[values.size() - TP_COUNT + TP_SEDBL] = SEDBL_OFF; }
        for (int k = 0; k < h.sets; k++) if (fread(&values[(size_t)k * TP_COUNT], sizeof(int), ints, f) != (size_t)ints) return 1;
        sets.resize(h.sets);
        for (int k = 0; k < h.sets; k++) set_params(sets[k], &values[(size_t)k * TP_COUNT]);
#if defined(RG_WARPGAME) && defined(RG_TUNE) && !defined(RG_MATCH)
        if (h.sets != 1) { fprintf(stderr, "without -DRG_MATCH every game has the first set of constants\n"); return 1; }
#endif
#ifndef RG_TUNE
        if (h.sets != 1 || memcmp(values.data(), TP_DEFAULT, sizeof TP_DEFAULT)) { fprintf(stderr, "this program knows only the default constants\n"); return 1; }
#endif
        refs.resize(h.n);
        if (fread(refs.data(), sizeof(Ref), h.n, f) != (size_t)h.n) return 1;
        fclose(f);
        nodes = h.nodes; depth = h.depth;
        if (a_side.text.empty())  // else the tables given, for references made with the same ones
            g.tt_bits = 14, g.cont_bits = -1, g.corr_bits = 14, g.counter = g.capture = g.threat = g.singular = g.probcut = 1;  // the engine with Hash=1
        lanes = std::min(lanes, h.n);
    }
    g.node_limit = nodes + used; g.max_depth = depth;
    if (a_side.nodes) g.node_limit = nodes = a_side.nodes;
    for (Params& p : sets) { p.limit = g.node_limit; p.soft = g.soft_limit; p.rule = g.soft_rule; }
    g.par = (const Params*)upload(sets.data(), sets.size() * sizeof(Params));
    cfg_layout(g);
#ifdef RG_DUEL
    {
        Cfg& h = other_cfg = match ? b_side.g : g;
        h.cycles = g.cycles; h.par = g.par; h.max_depth = depth; h.node_limit = b_side.nodes ? b_side.nodes : nodes;
        cfg_layout(h);
        const Cfg two[2] = {g, h};
        cudaMemcpyToSymbol(duel_cfg, two, sizeof two);
    }
#endif
    printf("bytes a lane: %zu (search %zu, tables %u, accumulators %zu)\n", Device::bytes_a_lane(g), sizeof(Lane), g.words * 2, ACC_BYTES);
#ifndef GPU_EMU
    // RG_KEEP_FREE_MB: end before (by reckoning) and after (by the driver's count) taking the card's memory if less stays free
    auto spare = [&](size_t more) {
        const char* keep = getenv("RG_KEEP_FREE_MB");
        size_t open = 0, all = 0;
        cudaMemGetInfo(&open, &all);
        printf("card memory: %zu MB of %zu free%s\n", open >> 20, all >> 20, more ? " at the start" : " with the games in place");
        if (!keep || open >= more + ((size_t)std::stoul(keep) << 20)) return;
        fprintf(stderr, "REFUSED: %d games need %zu MB and %s MB must stay free\n", lanes, more >> 20, keep);
        exit(3);
    };
    spare(lanes * Device::bytes_a_lane(g));
#endif
#ifdef NF_TEST
    net.row_mask = ~0u; net.acc_out = net.head_out = 0; net.sums = nullptr;
    if (!lanes) {  // --lanes 0: as many as leave room for the test's own copies, 65,536 at most
        size_t open = 0, all = 0;
        cudaMemGetInfo(&open, &all);
        lanes = (int)std::min((size_t)65536, (size_t)(open * 0.75) / (Device::bytes_a_lane(g) + 2 * ACC_BYTES)) / 64 * 64;
    }
#endif
    if (ballast) gpu_alloc(ballast << 20);
#if defined(RG_TUNE) && defined(RG_MATCH) && !defined(GPU_EMU)
    std::unique_ptr<Halves> both_halves;
    if (halves) { both_halves = std::make_unique<Halves>(g, net, lanes); both_halves->budget = budget; both_halves->rounds = rounds; both_halves->keep = a_side.keep; lanes = 64; }
#endif
    Device dev(g, net, lanes);
#ifndef GPU_EMU
    spare(0);
#endif
    dev.keep = a_side.keep;
#ifdef RG_WARPGAME
#ifndef GPU_EMU
    if (!slots) {  // as many warps as the registers allow
        cudaDeviceProp prop; cudaFuncAttributes attr;
        cudaGetDeviceProperties(&prop, 0); cudaFuncGetAttributes(&attr, warp_k);
        slots = prop.multiProcessorCount * std::min(32, 2048 / ((attr.numRegs + 7) / 8 * 8));
        printf("warps: %d, with %d registers\n", slots, attr.numRegs);
    }
#else
    if (!slots) slots = 4;
#endif
    if ((long)slots * std::max(W_GROUPS, W_MGROUPS) > W_PLACES && !getenv("RG_SHORT_RING")) { fprintf(stderr, "%d warps need a longer ring than W_PLACES = %d\n", slots, W_PLACES); return 1; }
    dev.slots = slots; dev.slice = slice; dev.for_net = for_net; dev.for_moves = for_moves; dev.half_net = half_net; dev.half_moves = half_moves;
    if (for_net < 0) {  // about right for 25,000 nodes a move; then the split follows who waits
        dev.find_processors();
        dev.balance = true;
        dev.for_net = std::max(1, dev.processors * 13 / 28); dev.for_moves = std::max(1, dev.processors * 5 / 28);
    }
#endif
#if defined(RG_TUNE) && defined(RG_MATCH)
#ifndef GPU_EMU
    if (!tune.empty() && halves) return play_tune(*both_halves, tune, starts_path, nodes, stop_path);
#endif
    if (!tune.empty()) {
        dev.budget = budget; dev.rounds = rounds; dev.profile = profile;
        int rc = play_tune(dev, tune, starts_path, nodes, stop_path);
#ifdef RG_PROFILE
        dev.print_cycles();
#endif
        if (profile) printf("kernel seconds: step %.2f, prepare %.2f, net %.2f; rounds %llu\n", dev.t_step, dev.t_prep, dev.t_net, dev.launched);
        return rc;
    }
#endif
#ifdef RG_DUEL
    if (match) {
        if (a_side.keep != b_side.keep) { fprintf(stderr, "both players must keep the same tables here\n"); return 2; }
        dev.budget = budget; dev.rounds = rounds;
        printf("A: %s nodes=%u | B: %s nodes=%u | openings %d to %d of %s\n", a_side.text.c_str(), g.node_limit, b_side.text.c_str(), other_cfg.node_limit, skip, skip + games - 1, starts_path.c_str());
        return play_duel(dev, starts_path, games, skip);
    }
#elif defined(RG_MATCH)
    if (match) { fprintf(stderr, "this program plays --matches FILE; two different players need the other build\n"); return 2; }
#ifndef GPU_EMU
    if (!matches.empty()) {
        dev.budget = budget; dev.rounds = rounds;
        return play_many(dev, matches, starts_path, nodes, stop_path, games_path, games, follow ? matches_path : "");
    }
#endif
#endif
    if (match) {
        Cfg& h = b_side.g;
        h.cycles = g.cycles; h.par = g.par; h.max_depth = depth; h.node_limit = b_side.nodes ? b_side.nodes : nodes;
        cfg_layout(h);
        printf("bytes a lane, B: %zu\n", Device::bytes_a_lane(h));
#ifdef NF_GENERAL
        Device other(h, net_b, lanes);
#else
        Device other(h, net, lanes);
#endif
        other.keep = b_side.keep;
        dev.budget = other.budget = budget; dev.rounds = other.rounds = rounds;
        if (!net_b_path.empty()) printf("net A %s | net B %s\n", net_path.c_str(), net_b_path.c_str());
        printf("A: %s nodes=%u | B: %s nodes=%u\n", a_side.text.c_str(), g.node_limit, b_side.text.c_str(), h.node_limit);
        return play_match(dev, other, starts_path, games, skip);
    }
    dev.budget = budget; dev.rounds = rounds; dev.profile = profile; dev.gaps = gaps;
    dev.every_gen = every_gen; dev.every_list = every_list; dev.every_root = every_root;
    if (!data.out.empty()) {
        data.net_path = net_path; data.stop_file = stop_path; data.seconds = seconds; data.nodes = nodes; data.threads = threads; data.games = games ? games : 0xffffffffu - data.first;
        dev.keep = 7;  // the generator's engine keeps its tables through a game
        return play_datagen(dev, g, data);
    }
    if (!judge_path.empty()) return judge(dev, starts_path, judge_path, games);
    if (refs.empty()) {
        int rc = play_games(dev, starts_path, games_path, games, seconds, nodes, resume_path, threads, warm);
#ifdef NF_TEST
        if (nettest) return net_test(dev, host, nettest);
#endif
#ifdef RG_PROFILE
        dev.print_cycles();
#endif
#ifdef RG_WPROF
        dev.print_prof();
#endif
        if (profile) printf("kernel seconds: step %.2f, prepare %.2f, net %.2f\n", dev.t_step, dev.t_prep, dev.t_net);
        return rc;
    }

    if (getenv("RG_SAME")) for (auto& r : refs) r = refs[std::stoul(getenv("RG_SAME"))];  // TIMING: every game the same one
    std::vector<Job> jobs;
    std::vector<int> owner(lanes, -1);
    size_t next = 0;
    int same = 0, shown = 0, over = 0;
    size_t finished = 0;
    auto give = [&](int lane) {
        if (next >= refs.size()) return;
        Job j = {};
        j.root = refs[next].root;
        j.count = 1;
        j.lane = lane;
#ifdef RG_DUEL
        j.who = next & 1;  // both places for tables are tried
#endif
        j.spent = used;
        if (refs[next].soft) { j.soft = (u32)refs[next].soft; j.spent = g.node_limit - (u32)refs[next].hard; }  // h.nodes is above every hard limit
#if defined(RG_TUNE) && defined(RG_MATCH)
        j.who = refs[next].set << 16 | (int)(next & 1);
#endif
        owner[lane] = (int)next++;
        jobs.push_back(j);
    };
    for (int l = 0; l < lanes; l++) give(l);
    auto begin = RawClock::now();
    unsigned long long total = 0;
    std::vector<Done> done;
    while (finished < refs.size()) {
        dev.run(jobs, done);
        jobs.clear();
        for (const Done& d : done) {
            const Ref& ref = refs[owner[d.lane]];
            const Result& w = ref.want;
            const u32 before = ref.soft ? g.node_limit - (u32)ref.hard : used;
            bool ok = d.r.move == w.move && d.r.score == w.score && d.r.nodes - before == w.nodes && d.r.depth == w.depth;
            same += ok;
            over += d.overflow == 1 || d.overflow == 2;
            if (!ok && shown++ < 5)
                printf("DIFF %d: cpu %04x score %d depth %d nodes %u, here %04x score %d depth %d nodes %u overflow %u\n", owner[d.lane],
                       w.move, w.score, w.depth, w.nodes, d.r.move, d.r.score, d.r.depth, d.r.nodes, d.overflow);
            total += d.r.nodes - before;
            finished++;
            give(d.lane);
        }
    }
    double took = seconds_since(begin);
#ifdef RG_WPROF
    dev.print_prof();
#endif
    printf("IDENTICAL %d of %zu searches (move, score, depth, nodes); %llu nodes in %.2fs, %d overflows\n", same, refs.size(), total, took, over);
    return same != (int)refs.size();
}
