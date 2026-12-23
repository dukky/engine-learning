// Rustduck's whole search (port/rd_lane.h) with its shipped net on an NVIDIA card, one search a lane.
//   nvcc: cuda/build.sh cuda rds      CPU stand-in without a card: cuda/build.sh emu rds
//   rdsearch --net FILE --ref FILE [--lanes K]              compare with the CPU's results (lanecheck --dump)
//   rdsearch --net FILE --starts FILE --nodes L --lanes K --seconds S [tt=9 cont=0 ...]   games, a lane each
#define GPU_CUDA 1
#ifdef GPU_EMU
#include "shim.h"
#else
#include <cuda_runtime.h>
// `line` is the stream of the caller
#define LAUNCH(kernel, threads, ...) kernel<<<((threads) + 255) / 256, 256, 0, line>>>(__VA_ARGS__)
#endif
#ifndef STEP_BLOCK
#define STEP_BLOCK 64
#endif
#ifdef GPU_EMU
#define LAUNCH_BY(block, kernel, threads, ...) LAUNCH(kernel, threads, __VA_ARGS__)
#else
#define LAUNCH_BY(block, kernel, threads, ...) kernel<<<((threads) + (block) - 1) / (block), (block), 0, line>>>(__VA_ARGS__)
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "../chess.h"
#include "../search.h"
#include "../selfplay.h"
#include "../port/rd_board.h"
#include "../port/rd_lane.h"
#include "../port/rd_net.h"
#include "gpu_mem.h"
#ifndef GPU_EMU
#include "net_fast.h"
#endif

using namespace rg;
constexpr int NW = rn::H, SLOT_WORDS = 2 * NW, ACC_WORDS = RG_SLOTS * SLOT_WORDS;
#ifdef GPU_EMU
constexpr size_t ACC_BYTES = ACC_WORDS * 2;
#else
constexpr size_t ACC_BYTES = NF_STRIDE * 16 + sizeof(nf::Head);
#endif
// Lanes wait in lists by the work they want next, so that a warp's 32 lanes all do the same. A list has two
// buffers: a kernel empties one while lanes are added to the other; turn_k swaps them between launches.
enum Want { L_EVALED, L_NEXT, L_OTHER, L_GO, L_GEN, L_SCORE, L_FUTILE, L_RARE, L_NET, LISTS };  // the first three are light work
struct Queue {
    u32 out[LISTS], in[LISTS], flip[LISTS];  // lanes added, lanes to serve, the buffer being filled
    u32 done, served;                        // results so far, evaluations so far
};
__device__ inline u32* list_at(u32* lists, u32 cap, u32 which, u32 buffer) { return lists + (size_t)(which * 2 + buffer) * cap; }
__device__ inline void add_lane(Queue* q, u32* lists, u32 cap, u32 which, u32 lane) {
    list_at(lists, cap, which, q->flip[which])[atomicAdd(&q->out[which], 1u)] = lane;
}
__device__ inline u32 want_of(const Lane* L) {
    const int p = L->phase;
    if (L->rq) return L_NET;
    switch (group_of(p)) {
        case W_GO: return L_GO;
        case W_GEN: return L_GEN;
        case W_SCORE: return L_SCORE;
        case W_FUTILE: return L_FUTILE;
        case W_RARE: return L_RARE;
    }
    return p == PH_NEXT || p == PH_ROOTNEXT || p == PH_MOVE ? L_NEXT : L_OTHER;
}
__global__ void turn_k(Queue* q, u32 which) {  // which: a bit for each list
    if (blockIdx.x * blockDim.x + threadIdx.x) return;
    for (u32 i = 0; i < LISTS; i++)
        if (which >> i & 1) { q->in[i] = q->out[i]; q->out[i] = 0; q->flip[i] ^= 1; }
    if (which >> L_NET & 1) q->served += q->in[L_NET];
}

struct Job { BPos root; u64 keys[RG_GAME]; int nkeys, lane, count, pad; };  // count: searches of this player in the game, with this one
struct Done { Result r; int lane; u32 overflow; int max_fp, max_arena; };

// Prepares the tables of the lanes that start a search: a warp a job, 16 bytes a thread at a time.
__global__ void tables_k(const Job* jobs, int njobs, short* tables, Cfg g, int keep) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x, j = t / 32;
    if (j >= (u32)njobs) return;
    int4* p = (int4*)(tables + (size_t)jobs[j].lane * g.words);
    const int count = jobs[j].count;
    for (u32 i = t % 32; i < g.words / 8; i += 32) {
        int what = tables_job(g, i * 8, count, keep);
        if (what == T_KEEP) continue;
        int4 v;
        v.x = v.y = v.z = v.w = 0;
        if (what == T_HALVE) { v = p[i]; v.x = halve2(v.x); v.y = halve2(v.y); v.z = halve2(v.z); v.w = halve2(v.w); }
        p[i] = v;
    }
}
__global__ void start_k(const Job* jobs, int njobs, Lane* lanes, Queue* q, u32* lists, u32 cap) {
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (u32)njobs) return;
    Lane* L = lanes + jobs[j].lane;
    lane_start(L, jobs[j].root, jobs[j].keys, jobs[j].nkeys, jobs[j].count);
    L->state = 1;
    add_lane(q, lists, cap, L_OTHER, jobs[j].lane);
}
// One kind of work for the lanes of the lists from..to.
template <int what, int from, int to>
__global__ void step_k(Lane* lanes, short* tables, Cfg g, Queue* q, u32* lists, u32 cap, Done* done, int budget) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x, k = from;
    while (k <= to && i >= q->in[k]) i -= q->in[k++];
    if (k > to) return;
    const u32 id = list_at(lists, cap, k, q->flip[k] ^ 1)[i];
    Lane* L = lanes + id;
    short* w = tables + (size_t)id * g.words;
    if (lane_step<what>(L, g, (Slot*)w, w, budget)) {
        L->state = 0;
        Done d;
        d.r = L->res; d.lane = (int)id; d.overflow = L->overflow; d.max_fp = L->max_fp; d.max_arena = L->max_arena;
        done[atomicAdd(&q->done, 1u) % (2 * cap)] = d;
    } else add_lane(q, lists, cap, want_of(L), id);
}
// Nodes of the searches still going, so that a timing can count them.
__global__ void open_k(const Lane* lanes, u32 count, unsigned long long* sum) {
    u32 id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < count && lanes[id].state == 1) atomicAdd(sum, (unsigned long long)lanes[id].nodes);
}
#ifndef GPU_EMU
#ifndef NO_SORT
// The requests in order of their input blocks, by counting: evaluations served at the same time then add rows from
// the same few blocks, which stay in the card's 2.75 MB cache instead of coming from its memory.
constexpr int SORT_KEYS = 1024;
struct Sorter { u32 at[SORT_KEYS]; };
__device__ inline u32 sort_key(const BPos& p) {
    u32 key = 0;
    for (int side = 0; side < 2; side++) {
        const u64 opp = side_of(p, side ^ 1);
        const u32 faced = 3 * POPC((knights(p) | bishops(p)) & opp) + 5 * POPC(rooks(p) & opp) + 9 * POPC(queens(p) & opp);
        const u32 block = rn::context(side, king_of(p, side), faced) & 63;
        key = key << 5 | (block >> 4) << 3 | min(block & 15, 7u);
    }
    return key;
}
__global__ void count_k(Lane* lanes, Queue* q, const u32* lists, u32 cap, Sorter* sorter, u16* keys) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= q->in[L_NET]) return;
    const Lane* L = lanes + list_at((u32*)lists, cap, L_NET, q->flip[L_NET] ^ 1)[i];
    const u32 key = sort_key(L->P[L->rq_ply]);
    keys[i] = (u16)key;
    atomicAdd(&sorter->at[key], 1u);
}
__global__ void offsets_k(Sorter* sorter) {  // one block of 256 threads: counts to first places
    __shared__ u32 sum[256];
    const u32 t = threadIdx.x;
    u32 v[4], mine = 0;
    if (blockIdx.x) return;
    for (int k = 0; k < 4; k++) mine += v[k] = sorter->at[t * 4 + k];
    sum[t] = mine;
    __syncthreads();
    u32 at = mine;
    for (u32 off = 1; off < 256; off <<= 1) {
        const u32 y = t >= off ? sum[t - off] : 0;
        __syncthreads();
        sum[t] = at += y;
        __syncthreads();
    }
    at -= mine;
    for (int k = 0; k < 4; k++) { sorter->at[t * 4 + k] = at; at += v[k]; }
}
__global__ void place_k(Queue* q, const u32* lists, u32 cap, Sorter* sorter, const u16* keys, u32* sorted) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= q->in[L_NET]) return;
    sorted[atomicAdd(&sorter->at[keys[i]], 1u)] = list_at((u32*)lists, cap, L_NET, q->flip[L_NET] ^ 1)[i];
}
__global__ void clear_k(Sorter* sorter) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < SORT_KEYS) sorter->at[i] = 0;
}
#endif
__global__ void net_k(Lane* lanes, nf::Net net, int4* acc, nf::Head* heads, Queue* q, u32* lists, u32 cap, const u32* sorted) {
    __shared__ u32 share[NF_WARPS][768];
    u32 t = blockIdx.x * blockDim.x + threadIdx.x, i = t / 32, lane = t % 32;
    if (i >= q->in[L_NET]) return;
    const u32 id = sorted ? sorted[i] : list_at(lists, cap, L_NET, q->flip[L_NET] ^ 1)[i];
    Lane* L = lanes + id;
    const int ply = L->rq_ply, slot = ply & (RG_SLOTS - 1);
    const BPos* p = &L->P[ply];
    const int4 a = *(const int4*)&p->q0, b = *(const int4*)&p->q2;
    nf::Planes planes;
    planes.q0 = (u64)(u32)a.y << 32 | (u32)a.x; planes.q1 = (u64)(u32)a.w << 32 | (u32)a.z;
    planes.q2 = (u64)(u32)b.y << 32 | (u32)b.x; planes.blk = (u64)(u32)b.w << 32 | (u32)b.z;
    int v = nf::evaluate(net, planes, p->stm, ply, acc + (size_t)id * NF_STRIDE, heads + id, share[threadIdx.x / 32], lane);
    if (lane) return;
    L->aval[slot] = v;
    L->akey[slot] = p->key;
    L->rq = 0;
    add_lane(q, lists, cap, L_EVALED, id);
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
__global__ void update_k(Lane* lanes, rn::Net net, short* acc, Queue* q, u32* lists, u32 cap) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x, i = t / 32, lane = t % 32;
    if (i >= q->in[L_NET]) return;
    const u32 id = list_at(lists, cap, L_NET, q->flip[L_NET] ^ 1)[i];
    Lane* L = lanes + id;
    const int ply = L->rq_ply;
    short* base = acc + (size_t)id * ACC_WORDS;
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
__global__ void eval_k(Lane* lanes, rn::Net net, short* acc, Queue* q, u32* lists, u32 cap) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x, i = t / 32, lane = t % 32;
    if (i >= q->in[L_NET]) return;
    const u32 id = list_at(lists, cap, L_NET, q->flip[L_NET] ^ 1)[i];
    Lane* L = lanes + id;
    const int ply = L->rq_ply, slot = ply & (RG_SLOTS - 1);
    const BPos pos = L->P[ply];
    const short* here = acc + (size_t)id * ACC_WORDS + slot * SLOT_WORDS;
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
    L->aval[slot] = rn::finish(net, bucket, lin, z1);
    L->akey[slot] = pos.key;
    L->rq = 0;
    add_lane(q, lists, cap, L_EVALED, id);
}
#endif

static double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// With --profile 1 the kernels are timed one by one (the waits themselves cost speed).
struct Clock {
    bool on;
    std::chrono::steady_clock::time_point t;
    explicit Clock(bool on) : on(on) { if (on) { gpu_sync(); t = std::chrono::steady_clock::now(); } }
    void lap(double& sum) {
        if (!on) return;
        gpu_sync();
        sum += seconds_since(t);
        t = std::chrono::steady_clock::now();
    }
};
// The device side: lanes that take jobs as they become free.
struct Device {
    Lane* lanes; short* tables; short* acc;
    
#ifndef DEV_PARTS
#define DEV_PARTS 2
#endif
    static const int PARTS = DEV_PARTS, AHEAD = 2;  // parts of the lanes whose kernels may overlap; chunks of rounds queued
    struct Part {
        int first, cap;
        Queue* q; u32* lists; Done* done;
        Job *jobs[AHEAD + 1], *host_jobs[AHEAD + 1];  // in turn, as earlier ones may still be read
        Queue* snap;                 // the queue after each chunk, for the host
        std::vector<Job> next;
        u32 seen = 0, launched = 0, waited = 0;
#ifndef GPU_EMU
        cudaStream_t line;
        cudaEvent_t ready[AHEAD];
#ifndef NO_SORT
        Sorter* sorter; u16* keys; u32* sorted;
#endif
#endif
    } part[PARTS];
#ifndef GPU_EMU
    cudaStream_t copies;
#endif
    Cfg g;
#ifdef GPU_EMU
    rn::Net net;
    typedef rn::Net NetT;
#else
    nf::Net net;
    nf::Head* heads;
    typedef nf::Net NetT;
#endif
    int count, cap, budget = 12, rounds = 16, keep = 0;
    bool profile = false;
    double t_step = 0, t_prep = 0, t_net = 0;
    unsigned long long served = 0, launched = 0;
    Device(const Cfg& cfg, const NetT& net, int count) : g(cfg), net(net), count(count), cap(count) {
        lanes = (Lane*)gpu_alloc((size_t)count * sizeof(Lane));
        tables = (short*)gpu_alloc((size_t)count * g.words * 2);
#ifdef GPU_EMU
        acc = (short*)gpu_alloc((size_t)count * ACC_BYTES);
#else
        acc = (short*)gpu_alloc((size_t)count * NF_STRIDE * 16);
        heads = (nf::Head*)gpu_alloc((size_t)count * sizeof(nf::Head));
        cudaMemset(heads, 0xff, (size_t)count * sizeof(nf::Head));  // no accumulator yet
#endif
        for (int i = 0; i < PARTS; i++) {
            Part& p = part[i];
            p.first = (int)((long long)count * i / PARTS);
            p.cap = std::max((int)((long long)count * (i + 1) / PARTS) - p.first, 1);
            p.q = (Queue*)gpu_alloc(sizeof(Queue));
            p.lists = (u32*)gpu_alloc((size_t)p.cap * LISTS * 2 * 4);
            p.done = (Done*)gpu_alloc((size_t)p.cap * 2 * sizeof(Done));
            for (int k = 0; k <= AHEAD; k++) {
                p.jobs[k] = (Job*)gpu_alloc((size_t)p.cap * sizeof(Job));
                p.host_jobs[k] = (Job*)pinned((size_t)p.cap * sizeof(Job));
            }
            p.snap = (Queue*)pinned(AHEAD * sizeof(Queue));
#ifndef GPU_EMU
            cudaStreamCreate(&p.line);
#ifndef NO_SORT
            p.sorter = (Sorter*)gpu_alloc(sizeof(Sorter));
            p.keys = (u16*)gpu_alloc((size_t)p.cap * 2);
            p.sorted = (u32*)gpu_alloc((size_t)p.cap * 4);
#endif
            for (auto& e : p.ready) cudaEventCreateWithFlags(&e, cudaEventBlockingSync | cudaEventDisableTiming);
#endif
        }
#ifndef GPU_EMU
        cudaStreamCreate(&copies);
        gpu_sync();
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
    static size_t bytes_a_lane(const Cfg& g) {
        return sizeof(Lane) + g.words * 2 + ACC_BYTES + LISTS * 8 + 2 * sizeof(Done) + (AHEAD + 1) * sizeof(Job);
    }
    // Waits for all kernels; the nodes of searches that run() has not returned.
    unsigned long long open_nodes() {
        unsigned long long sum = 0;
        void* d = gpu_alloc(8);
        gpu_up(d, &sum, 8);
        gpu_sync();
        {
#ifndef GPU_EMU
            cudaStream_t line = 0;
#endif
            LAUNCH(open_k, count, lanes, (u32)count, (unsigned long long*)d);
        }
        gpu_sync();
        gpu_down(&sum, d, 8);
        for (Part& p : part) {
            Queue now;
            gpu_down(&now, p.q, sizeof now);
            for (u32 i = p.seen; i != now.done; i++) {
                Done one;
                gpu_down(&one, p.done + i % (2 * (u32)p.cap), sizeof one);
                sum += one.r.nodes;
            }
        }
        return sum;
    }
    void launch(Part& p) {
        const u32 cap = (u32)p.cap;
        Lane* mine = lanes + p.first;
        short* tab = tables + (size_t)p.first * g.words;
        const int turn = p.launched % (AHEAD + 1), n = (int)p.next.size();
#ifndef GPU_EMU
        cudaStream_t line = p.line;
#endif
        if (n) {
            memcpy(p.host_jobs[turn], p.next.data(), n * sizeof(Job));
            p.next.clear();
#ifdef GPU_EMU
            gpu_up(p.jobs[turn], p.host_jobs[turn], n * sizeof(Job));
#else
            cudaMemcpyAsync(p.jobs[turn], p.host_jobs[turn], n * sizeof(Job), cudaMemcpyHostToDevice, line);
#endif
            LAUNCH(tables_k, n * 32, p.jobs[turn], n, tab, g, keep);
            LAUNCH(start_k, n, p.jobs[turn], n, mine, p.q, p.lists, cap);
        }
        for (int r = 0; r < rounds; r++) {
            Clock c(profile);
#define STEP(what, from, to) LAUNCH_BY(STEP_BLOCK, (step_k<(what), from, to>), cap, mine, tab, g, p.q, p.lists, cap, p.done, budget)
#ifndef SCHED
#define SCHED 0
#endif
            const u32 light = 1u << L_EVALED | 1u << L_NEXT | 1u << L_OTHER, heavy = 1u << L_GEN | 1u << L_SCORE | 1u << L_FUTILE | 1u << L_RARE;
#if SCHED == 0  // one kernel for everything
            LAUNCH(turn_k, 1, p.q, light | heavy | 1u << L_GO);
            STEP(W_ALL, L_EVALED, L_RARE);
#elif SCHED == 1  // light and go together, the heavy ones apart
            LAUNCH(turn_k, 1, p.q, light | 1u << L_GO);
            STEP((W_LIGHT | W_GO), L_EVALED, L_GO);
            LAUNCH(turn_k, 1, p.q, heavy);
            STEP(W_GEN, L_GEN, L_GEN);
            STEP((W_SCORE | W_FUTILE | W_RARE), L_SCORE, L_RARE);
            LAUNCH(turn_k, 1, p.q, light | 1u << L_GO);
            STEP((W_LIGHT | W_GO), L_EVALED, L_GO);
#elif SCHED == 2  // light and go together looping, all heavy in one kernel
            LAUNCH(turn_k, 1, p.q, light | 1u << L_GO);
            STEP((W_LIGHT | W_GO), L_EVALED, L_GO);
            LAUNCH(turn_k, 1, p.q, heavy);
            STEP((W_GEN | W_SCORE | W_FUTILE | W_RARE), L_GEN, L_RARE);
#elif SCHED == 3
#define LIGHT()  LAUNCH(turn_k, 1, p.q, light); STEP(W_LIGHT, L_EVALED, L_OTHER)
            LIGHT();
            LAUNCH(turn_k, 1, p.q, heavy);
            STEP(W_GEN, L_GEN, L_GEN);
            STEP(W_SCORE, L_SCORE, L_SCORE);
            STEP(W_FUTILE, L_FUTILE, L_FUTILE);
            STEP(W_RARE, L_RARE, L_RARE);
            LIGHT();
            LAUNCH(turn_k, 1, p.q, 1u << L_GO);
            STEP(W_GO, L_GO, L_GO);
            LIGHT();
#endif
            c.lap(t_step);
            LAUNCH(turn_k, 1, p.q, 1u << L_NET);
            c.lap(t_prep);
#ifdef GPU_EMU
            short* a = acc + (size_t)p.first * ACC_WORDS;
            LAUNCH(update_k, cap * 32, mine, net, a, p.q, p.lists, cap);
            LAUNCH(eval_k, cap * 32, mine, net, a, p.q, p.lists, cap);
#else
            const u32* sorted = nullptr;
#ifndef NO_SORT
            LAUNCH(clear_k, SORT_KEYS, p.sorter);
            LAUNCH(count_k, cap, mine, p.q, p.lists, cap, p.sorter, p.keys);
            LAUNCH(offsets_k, 256, p.sorter);
            LAUNCH(place_k, cap, p.q, p.lists, cap, p.sorter, p.keys, p.sorted);
            sorted = p.sorted;
#endif
            net_k<<<(cap + NF_WARPS - 1) / NF_WARPS, NF_WARPS * 32, 0, line>>>(mine, net, (int4*)acc + (size_t)p.first * NF_STRIDE,
                                                                            heads + p.first, p.q, p.lists, cap, sorted);
#endif
            c.lap(t_net);
        }
#ifdef GPU_EMU
        p.snap[p.launched % AHEAD] = *p.q;
#else
        cudaMemcpyAsync(p.snap + p.launched % AHEAD, p.q, sizeof(Queue), cudaMemcpyDeviceToHost, line);
        cudaEventRecord(p.ready[p.launched % AHEAD], line);
#endif
        p.launched++;
    }
    // Queues the jobs and some rounds, and returns searches that have finished: those of a chunk launched by an
    // earlier call, so that the card works on while the host plays their moves. Early calls may return none.
    void run(const std::vector<Job>& next, std::vector<Done>& out) {
        for (Job j : next) {
            int i = PARTS - 1;
            while (i && j.lane < part[i].first) i--;
            j.lane -= part[i].first;
            part[i].next.push_back(j);
        }
        for (Part& p : part) launch(p);
        out.clear();
        served = launched = 0;
        for (Part& p : part) {
            if (p.launched - p.waited < (u32)AHEAD) continue;
#ifndef GPU_EMU
            cudaError_t e = cudaEventSynchronize(p.ready[p.waited % AHEAD]);
            if (e != cudaSuccess) { fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); exit(1); }
#endif
            const Queue now = p.snap[p.waited % AHEAD];
            p.waited++;
            while (p.seen != now.done) {
                const u32 ring = 2 * (u32)p.cap, at = p.seen % ring, n = std::min(now.done - p.seen, ring - at);
                const size_t old = out.size();
                out.resize(old + n);
#ifdef GPU_EMU
                gpu_down(out.data() + old, p.done + at, n * sizeof(Done));
#else
                cudaMemcpyAsync(out.data() + old, p.done + at, n * sizeof(Done), cudaMemcpyDeviceToHost, copies);
                cudaStreamSynchronize(copies);
#endif
                for (size_t i = old; i < out.size(); i++) out[i].lane += p.first;
                p.seen += n;
            }
            served += now.served;
            launched = p.waited * (unsigned long long)rounds;
        }
    }
};

#include "rdgames.h"

// A player: the search's tables and features, its nodes a move and what it keeps between moves.
struct Player {
    Cfg g = {};
    int keep = 0;
    u32 nodes = 0;
    std::string text;
    Player() { g.tt_bits = 9; g.cont_bits = 0; g.corr_bits = 10; g.counter = g.capture = g.threat = g.singular = g.probcut = 1; }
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
            if (k == "tt") g.tt_bits = v; else if (k == "cont") g.cont_bits = v; else if (k == "corr") g.corr_bits = v;
            else if (k == "counter") g.counter = v; else if (k == "capture") g.capture = v; else if (k == "threat") g.threat = v;
            else if (k == "singular") g.singular = v; else if (k == "probcut") g.probcut = v; else if (k == "keep") keep = v;
            else if (k == "nodes") nodes = v; else return false;
        }
        return true;
    }
};

int main(int argc, char** argv) {
    int lanes = 1024, depth = 40, budget = 12, rounds = 16;
    u32 nodes = 1000;
    double seconds = 0;
    std::string net_path, ref_path, starts_path, games_path;
    int games = 0;
    bool profile = false;
    Player a_side, b_side;  // --a "tt=9 keep=7 ...", --b for a match
    Cfg& g = a_side.g;
    bool match = false;
    std::string judge_path;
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
        if (a == "--net") net_path = v; else if (a == "--ref") ref_path = v; else if (a == "--starts") starts_path = v;
        else if (a == "--dump") games_path = v; else if (a == "--games") games = std::stoi(v);
        else if (a == "--lanes") lanes = std::stoi(v); else if (a == "--nodes") nodes = std::stoul(v);
        else if (a == "--budget") budget = std::stoi(v); else if (a == "--rounds") rounds = std::stoi(v);
        else if (a == "--profile") profile = std::stoi(v);
        else if (a == "--seconds") seconds = std::stod(v); else if (a == "--depth") depth = std::stoi(v);
        else return 2;
    }
    rn::HostNet host(net_path.c_str());
    auto upload = [](const void* data, size_t bytes) { void* d = gpu_alloc(bytes); gpu_up(d, data, bytes); return d; };
#ifdef GPU_EMU
    rn::Net net = host.net;
#else
    nf::Net net = nf::make_net(host.net, upload);
#endif
    auto cycles = build_cycles(g.cycles.mul_a, g.cycles.mul_b);
    g.cycles.slot = (const Cycle*)upload(cycles.data(), cycles.size() * sizeof(Cycle));
    std::vector<u8> lmr(4096);
    make_reductions(lmr.data());

    std::vector<Ref> refs;
    if (!ref_path.empty()) {
        FILE* f = fopen(ref_path.c_str(), "rb");
        RefHead h;
        std::vector<u8> theirs(4096);
        if (!f || fread(&h, sizeof h, 1, f) != 1 || fread(theirs.data(), 1, 4096, f) != 4096) { fprintf(stderr, "no reference file\n"); return 1; }
        if (theirs != lmr) { fprintf(stderr, "the reduction table differs from the reference's\n"); return 1; }
        refs.resize(h.n);
        if (fread(refs.data(), sizeof(Ref), h.n, f) != (size_t)h.n) return 1;
        fclose(f);
        nodes = h.nodes; depth = h.depth;
        g.tt_bits = h.tt; g.cont_bits = h.cont; g.corr_bits = h.corr; g.counter = h.counter; g.capture = h.capture;
        g.threat = h.threat; g.singular = h.singular; g.probcut = h.probcut;
        lanes = std::min(lanes, h.n);
    }
    g.node_limit = nodes; g.max_depth = depth;
    g.lmr = (const u8*)upload(lmr.data(), 4096);
    if (a_side.nodes) g.node_limit = nodes = a_side.nodes;
    cfg_layout(g);
    printf("bytes a lane: %zu (search %zu, tables %u, accumulators %zu)\n", Device::bytes_a_lane(g), sizeof(Lane), g.words * 2, ACC_BYTES);
    Device dev(g, net, lanes);
    dev.keep = a_side.keep;
    if (match) {
        Cfg& h = b_side.g;
        h.cycles = g.cycles; h.lmr = g.lmr; h.max_depth = depth; h.node_limit = b_side.nodes ? b_side.nodes : nodes;
        cfg_layout(h);
        printf("bytes a lane, B: %zu\n", Device::bytes_a_lane(h));
        Device other(h, net, lanes);
        other.keep = b_side.keep;
        dev.budget = other.budget = budget; dev.rounds = other.rounds = rounds;
        printf("A: %s nodes=%u | B: %s nodes=%u\n", a_side.text.c_str(), g.node_limit, b_side.text.c_str(), h.node_limit);
        return play_match(dev, other, starts_path, games);
    }
    dev.budget = budget; dev.rounds = rounds; dev.profile = profile;
    if (!judge_path.empty()) return judge(dev, starts_path, judge_path, games);
    if (refs.empty()) {
        int rc = play_games(dev, starts_path, games_path, games, seconds, nodes);
        if (profile) printf("kernel seconds: search %.2f, turning %.2f, net %.2f\n", dev.t_step, dev.t_prep, dev.t_net);
        return rc;
    }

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
        owner[lane] = (int)next++;
        jobs.push_back(j);
    };
    for (int l = 0; l < lanes; l++) give(l);
    auto begin = std::chrono::steady_clock::now();
    unsigned long long total = 0;
    std::vector<Done> done;
    while (finished < refs.size()) {
        dev.run(jobs, done);
        jobs.clear();
        for (const Done& d : done) {
            const Result& w = refs[owner[d.lane]].want;
            bool ok = d.r.move == w.move && d.r.score == w.score && d.r.nodes == w.nodes && d.r.depth == w.depth;
            same += ok;
            over += d.overflow == 1 || d.overflow == 2;
            if (!ok && shown++ < 5)
                printf("DIFF %d: cpu %04x score %d depth %d nodes %u, here %04x score %d depth %d nodes %u overflow %u\n", owner[d.lane],
                       w.move, w.score, w.depth, w.nodes, d.r.move, d.r.score, d.r.depth, d.r.nodes, d.overflow);
            total += d.r.nodes;
            finished++;
            give(d.lane);
        }
    }
    double took = seconds_since(begin);
    printf("IDENTICAL %d of %zu searches (move, score, depth, nodes); %llu nodes in %.2fs, %d overflows\n", same, refs.size(), total, took, over);
    return same != (int)refs.size();
}
