// The search of ../search.h on an NVIDIA card: search lanes stop at each net request (batched mode) and a
// second kernel serves the requests, a thread each. No SIMD-group operations are needed.
//   nvcc:  cuda/build.sh cuda W        CPU check without a card:  cuda/build.sh emu W
//   usage: search [--n N] [--nodes L] [--lanes K] [--seed S] [--features BITS] [--net FILE] [--rounds R] [--show]
#define GPU_CUDA 1
#define SPLIT_NET 1
#ifdef GPU_EMU
#include "shim.h"
#else
#include <cuda_runtime.h>
#define LAUNCH(kernel, threads, ...) kernel<<<((threads) + 255) / 256, 256>>>(__VA_ARGS__)
#if defined(RD_NET) && !defined(OLD_NET)
#define FAST_NET 1   // cuda/net_fast.h; the stand-in and OLD_NET builds keep the plain kernels below
#define LAZY_ACC 1
#endif
#ifndef STEP_BLOCK
#define STEP_BLOCK 256
#endif
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
#include "../chess.h"
#include "../search.h"
#ifdef RD_NET  // Rustduck's shipped net as the evaluation (build with -DNETW=1536 -DREAL_NET -DRD_NET)
#include "../port/rd_net.h"
#endif
#ifdef FAST_NET
#include "net_fast.h"
#endif
#include "../positions.h"
#include "../selfplay.h"

// Searches are handed out through a ring: the host writes search number i to items[i % ring] and games[i % ring]
// and raises `total`; a free lane takes the next number, and leaves the result in the done ring.
struct StepParams { u32 lanes, slice, total, node_limit, max_depth, reset, feat, ring; };
struct Done { u32 item; SearchResult res; };
// ctr: 0 searches taken, 1 finished, 2 requests being collected, 3 requests to serve, 4 requests served so far


__global__ void step_k(LaneMem* all, const Pos* items, const GameKeys* games, Done* done, u32* ctr,
                       StepParams prm, const short* W, short* acc, u32* list,
                       TTEntry* games_tt, KeepState* keep) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= prm.lanes) return;
    LaneMem* L = all + gid;
    if (prm.reset) { L->state = 0; L->rq.type = 0; }
    if (L->state == 0) {
        if (*(volatile u32*)&ctr[0] >= prm.total) return;
        const u32 number = atomicAdd(&ctr[0], 1u), i = number % prm.ring;
        if (number >= prm.total) return;  // prepare_k takes the overshoot back
        Pos root = items[i];
        u32 feat = prm.feat;
        L->ttslot = prm.feat & F_KEEP ? games[i].slot & ~SLOT_FRESH : gid;
        if (prm.feat & F_KEEP) feat = keep_load(L, keep + L->ttslot, games[i].slot, feat);
        search_init(L, root, prm.node_limit, (int)prm.max_depth, feat, W, acc + (size_t)gid * NET_ACC_STRIDE,
                    games + i);
        L->item = (int)i;
        L->state = 1;
#if NETW > 0 && !defined(FAST_NET)
        // the root accumulator is a warp's work: ask for it and start searching next round
        L->rq.type = 4;
        list[atomicAdd(&ctr[2], 1u)] = gid;
        return;
#endif
    }
    if (search_step(L, prm.slice, W, acc, gid, 0u, true, games_tt)) {
        if (prm.feat & F_KEEP) keep_store(L, keep + L->ttslot, prm.feat);
        Done d = {(u32)L->item, L->res};
        done[atomicAdd(&ctr[1], 1u) % prm.ring] = d;
        L->state = 0;
    }
    if (L->rq.type != 0) list[atomicAdd(&ctr[2], 1u)] = gid;
}

__global__ void prepare_k(u32* ctr, u32 total) {
    if (blockIdx.x * blockDim.x + threadIdx.x) return;  // one thread: any other would read the cleared count
    if (ctr[0] > total) ctr[0] = total;
    ctr[3] = ctr[2];
    ctr[4] += ctr[2];
    ctr[2] = 0;
}

#if NETW > 0
// The sum of a warp's 32 values, in every thread of the warp.
__device__ inline int warp_sum(int s, u32 lane) {
#ifdef GPU_EMU
    static int total = 0;  // the stand-in runs the threads of a warp one after another, lane 31 last
    total += s;
    if (lane != 31) return 0;
    int all = total;
    total = 0;
    return all;
#else
    for (int off = 16; off; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    return s;
#endif
}
#ifdef FAST_NET
__global__ void net_k(LaneMem* all, const u32* ctr, nf::Net net, int4* acc, nf::Head* heads, const u32* list) {
    __shared__ u32 share[NF_WARPS][768];
    u32 g = blockIdx.x * blockDim.x + threadIdx.x;
    u32 i = g / 32, lane = g % 32;
    if (i >= ctr[3]) return;
    const u32 id = list[i];
    LaneMem* L = all + id;
    const Pos& p = L->cur;
    const u64 b = p.bb[BISHOP], q = p.bb[QUEEN], k = p.bb[KING];
    nf::Planes planes = {p.bb[PAWN] | b | q, p.bb[KNIGHT] | b | k, p.bb[ROOK] | q | k, p.col[1]};
    int v = nf::evaluate(net, planes, p.stm, L->ply, acc + (size_t)id * NF_STRIDE, heads + id, share[threadIdx.x / 32], lane);
    if (lane) return;
    L->evalres = v;
    L->rq.type = 0;
}
#elif defined(RD_NET)
// The warp's sums of the linear output and the first head layer's 32 values, in lane 31.
__device__ inline void warp_reduce(long long& lin, int32_t* z1, u32 lane) {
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
__device__ inline u32 rd_context(const Pos& p, int persp) {
    u64 opp = p.col[persp ^ 1];
    u32 faced = 3 * POPC((p.bb[KNIGHT] | p.bb[BISHOP]) & opp) + 5 * POPC(p.bb[ROOK] & opp) + 9 * POPC(p.bb[QUEEN] & opp);
    return rn::context(persp, CTZ(p.bb[KING] & p.col[persp]), faced);
}
__device__ inline int rd_rows(const Pos& p, const Pos* without, u32 ctx, int persp, u32* out) {
    int n = 0;
    for (int c = 0; c < 2; c++)
        for (int k = 0; k < 6; k++) {
            u64 b = p.bb[k] & p.col[c];
            if (without) b &= ~(without->bb[k] & without->col[c]);
            for (; b; b &= b - 1) out[n++] = rn::feature(ctx, persp, c, k, CTZ(b));
        }
    return n;
}
// One warp per request, in two launches: update_k writes accumulators (rows from the positions the lane
// holds: parent and child for a move, with a rebuild where the child's block differs; the root for a new
// search), then eval_k reads them. The launch boundary orders the writes before the reads.
__global__ void update_k(LaneMem* all, const u32* ctr, rn::Net net, short* acc, const u32* list) {
    u32 g = blockIdx.x * blockDim.x + threadIdx.x;
    u32 i = g / 32, lane = g % 32;
    if (i >= ctr[3]) return;
    LaneMem* L = all + list[i];
    NetReq rq = L->rq;
    if (rq.type == 2) return;
    short* base = acc + (size_t)list[i] * NET_ACC_STRIDE;
    const Pos* pos = rq.type == 4 ? &L->root : &L->cur;
    const Pos* before = rq.type == 4 ? nullptr : &L->st[rq.ply];
    short* parent = base + (rq.type == 4 ? 0 : rq.ply * 2 * NETW);
    short* here = rq.type == 4 ? parent : parent + 2 * NETW;
    for (int persp = 0; persp < 2; persp++) {
        u32 ctx = rd_context(*pos, persp);
        u32 add[34], sub[34];
        int na, ns = 0;
        const short* src = (const short*)net.ft_b;
        if (before && rd_context(*before, persp) == ctx) {
            src = parent + persp * NETW;
            na = rd_rows(*pos, before, ctx, persp, add);
            ns = rd_rows(*before, pos, ctx, persp, sub);
        } else na = rd_rows(*pos, nullptr, ctx, persp, add);
        for (int c = lane; c < rn::ACC_CHUNKS; c += 32) rn::acc_chunk(net, here + persp * NETW, src, add, na, sub, ns, c);
    }
}
__global__ void eval_k(LaneMem* all, const u32* ctr, rn::Net net, short* acc, const u32* list) {
    u32 g = blockIdx.x * blockDim.x + threadIdx.x;
    u32 i = g / 32, lane = g % 32;
    if (i >= ctr[3]) return;
    LaneMem* L = all + list[i];
    NetReq rq = L->rq;
    if (rq.type == 1 || rq.type == 4) {
        if (lane == 31) L->rq.type = 0;
        return;
    }
    const Pos* pos = &L->cur;
    short* here = acc + (size_t)list[i] * NET_ACC_STRIDE + (rq.ply + (rq.type == 3 ? 1 : 0)) * 2 * NETW;
    u32 count = POPC(pos->col[0] | pos->col[1]);
    int bucket = count < 2 ? 0 : (int)((count - 2) * rn::OUT / 32);
    if (bucket > rn::OUT - 1) bucket = rn::OUT - 1;
    long long lin = 0;
    int32_t z1[rn::H1];
    for (int k = 0; k < rn::H1; k++) z1[k] = 0;
    int stm = pos->stm;
    for (int c = lane; c < rn::EVAL_CHUNKS; c += 32) {
        int p = c / (rn::H / 16), j = c % (rn::H / 16);
        int64_t part = 0;
        rn::eval_chunk(net, here + (stm ^ p) * NETW, bucket, p, j, &part, z1);
        lin += part;
    }
    warp_reduce(lin, z1, lane);
    if (lane != 31) return;
    L->evalres = rn::finish(net, bucket, lin, z1);
    L->rq.type = 0;
}
#else
// One warp per request.
__global__ void eval_k(LaneMem* all, const u32* ctr, const short* W, short* acc, const u32* list) {
    u32 g = blockIdx.x * blockDim.x + threadIdx.x;
    u32 i = g / 32, lane = g % 32;
    if (i >= ctr[3]) return;
    LaneMem* L = all + list[i];
    NetReq rq = L->rq;
    short* par = acc + (size_t)list[i] * NET_ACC_STRIDE + rq.ply * 2 * NETW;
    int s = 0;
    if (rq.type == 4) {
        for (u32 c = lane; c < NETW / 8; c += 32) net_refresh8(acc + (size_t)list[i] * NET_ACC_STRIDE, W, L->root, c);
        warp_sum(0, lane);  // all of the warp's stores before the request is marked served
        if (lane == 31) L->rq.type = 0;
        return;
    }
    for (u32 c = lane; c < NETW / 8; c += 32)
        s += net_chunk8(par, par + 2 * NETW, W, rq.type, rq.lo, rq.hi, rq.n, (int)rq.stm, c);
    s = warp_sum(s, lane);
    if (lane != 31) return;
    if (rq.type != 1) L->evalres = net_term(s, (int)rq.stm, W);
    L->rq.type = 0;
}
#endif  // FAST_NET, RD_NET
#endif

#ifndef GPU_EMU
static void* gpu_alloc(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) { fprintf(stderr, "out of GPU memory (%zu bytes)\n", n); exit(1); }
    cudaMemset(p, 0, n);
    return p;
}
static void gpu_up(void* d, const void* s, size_t n) { cudaMemcpy(d, s, n, cudaMemcpyHostToDevice); }
static void gpu_down(void* d, const void* s, size_t n) { cudaMemcpy(d, s, n, cudaMemcpyDeviceToHost); }
static void gpu_sync() {
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); exit(1); }
}
#endif

// The device buffers, and searches handed to the card while others still run.
struct Card {
    LaneMem* lanes;
    Pos* items;
    GameKeys* games;
    Done* done;
    u32* ctr;
    short* w;
    short* acc;
    u32* list;
    TTEntry* tt;
    KeepState* keep;
    int max_lanes, rounds;
    StepParams prm;
    u32 seen = 0;  // results read by the host
#ifdef FAST_NET
    nf::Net net;
    nf::Head* heads;
#elif defined(RD_NET)
    rn::Net net;
#endif
#ifndef GPU_EMU
    cudaStream_t copies;          // moves data while kernels run
    static const int AHEAD = 2;   // chunks of rounds queued on the card
    cudaEvent_t ready[AHEAD];
    u32* snap;                    // the counters after each queued chunk
#endif
    u32 first = 0, queued = 0;    // chunks waited for, chunks launched

    // capacity: games kept at once
    Card(int capacity, int want_lanes, int rounds, u32 nodes, u32 features, const std::vector<short>& weights)
        : max_lanes(std::min(want_lanes, capacity)), rounds(rounds) {
        bool kept = features & F_KEEP;
        const u32 ring = 2 * (u32)capacity;
        // without a net a lane never stops for a request, so it may run further in one launch
        prm = {(u32)max_lanes, NETW ? 8u : 64u, 0, nodes, 40, 1, features, ring};
        lanes = (LaneMem*)gpu_alloc((size_t)max_lanes * sizeof(LaneMem));
        items = (Pos*)gpu_alloc((size_t)ring * sizeof(Pos));
        games = (GameKeys*)gpu_alloc((size_t)ring * sizeof(GameKeys));
        done = (Done*)gpu_alloc((size_t)ring * sizeof(Done));
        ctr = (u32*)gpu_alloc(8 * sizeof(u32));
        w = (short*)gpu_alloc(weights.size() * 2);
#ifdef FAST_NET
        acc = (short*)gpu_alloc((size_t)max_lanes * NF_STRIDE * 16);
        heads = (nf::Head*)gpu_alloc((size_t)max_lanes * sizeof(nf::Head));
        cudaMemset(heads, 0xff, (size_t)max_lanes * sizeof(nf::Head));  // no accumulator yet
#else
        acc = (short*)gpu_alloc((size_t)max_lanes * NET_ACC_STRIDE * 2);
#endif
        list = (u32*)gpu_alloc((size_t)max_lanes * 4);
        tt = (TTEntry*)gpu_alloc((size_t)capacity * TT_SIZE * sizeof(TTEntry));  // a game's, or a lane's without F_KEEP
        keep = (KeepState*)gpu_alloc(kept ? (size_t)capacity * sizeof(KeepState) : 16);
        gpu_up(w, weights.data(), weights.size() * 2);
#ifndef GPU_EMU
        cudaStreamCreate(&copies);
        for (auto& e : ready) cudaEventCreateWithFlags(&e, cudaEventBlockingSync | cudaEventDisableTiming);
        cudaHostAlloc((void**)&snap, AHEAD * 8 * sizeof(u32), cudaHostAllocDefault);
#endif
    }

    // Adds searches; entries of the ring are free again once their result has been read.
    void submit(const std::vector<Pos>& pos, const std::vector<GameKeys>& history) {
        for (size_t at = 0; at < pos.size();) {
            const u32 i = prm.total % prm.ring;
            const size_t n = std::min(pos.size() - at, (size_t)(prm.ring - i));
            up(items + i, pos.data() + at, n * sizeof(Pos));
            up(games + i, history.data() + at, n * sizeof(GameKeys));
            at += n;
            prm.total += (u32)n;
        }
    }
    void chunk() {
        for (int r = 0; r < rounds; ++r, prm.reset = 0) {
#ifdef GPU_EMU
            LAUNCH(step_k, max_lanes, lanes, items, games, done, ctr, prm, w, acc, list, tt, keep);
#else
            step_k<<<(max_lanes + STEP_BLOCK - 1) / STEP_BLOCK, STEP_BLOCK>>>(lanes, items, games, done, ctr, prm, w, acc, list, tt, keep);
#endif
            LAUNCH(prepare_k, 1, ctr, prm.total);
#ifdef FAST_NET
            net_k<<<(max_lanes + NF_WARPS - 1) / NF_WARPS, NF_WARPS * 32>>>(lanes, ctr, net, (int4*)acc, heads, list);
#elif defined(RD_NET)
            LAUNCH(update_k, max_lanes * 32, lanes, ctr, net, acc, list);
            LAUNCH(eval_k, max_lanes * 32, lanes, ctr, net, acc, list);
#elif NETW > 0
            LAUNCH(eval_k, max_lanes * 32, lanes, ctr, w, acc, list);
#endif
        }
#ifndef GPU_EMU
        cudaMemcpyAsync(snap + queued % AHEAD * 8, ctr, 8 * sizeof(u32), cudaMemcpyDeviceToHost, 0);
        cudaEventRecord(ready[queued % AHEAD]);
#endif
        queued++;
    }
    // Keeps the card supplied with work, waits for the oldest chunk and returns the searches it finished.
    void results(std::vector<Done>& out) {
#ifdef GPU_EMU
        chunk();
        const u32* now = ctr;
#else
        while (queued - first < (u32)AHEAD) chunk();
        cudaError_t e = cudaEventSynchronize(ready[first % AHEAD]);
        if (e != cudaSuccess) { fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); exit(1); }
        const u32* now = snap + first % AHEAD * 8;
#endif
        first++;
        served = now[4];
        out.resize(now[1] - seen);
        for (size_t at = 0; at < out.size();) {
            const u32 i = seen % prm.ring;
            const size_t n = std::min(out.size() - at, (size_t)(prm.ring - i));
            down(out.data() + at, done + i, n * sizeof(Done));
            at += n;
            seen += (u32)n;
        }
    }
    u32 served = 0;
#ifdef GPU_EMU
    void up(void* d, const void* s, size_t n) { gpu_up(d, s, n); }
    void down(void* d, const void* s, size_t n) { gpu_down(d, s, n); }
#else
    void up(void* d, const void* s, size_t n) { cudaMemcpyAsync(d, s, n, cudaMemcpyHostToDevice, copies); cudaStreamSynchronize(copies); }
    void down(void* d, const void* s, size_t n) { cudaMemcpyAsync(d, s, n, cudaMemcpyDeviceToHost, copies); cudaStreamSynchronize(copies); }
#endif
};

static double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

int main(int argc, char** argv) {
    int n = 512, nodes = 1000, lanes = 4096, rounds = 16, max_plies = 300;
    u32 features = 0;
    bool show = false, adjudicate = true;
    double seconds = 0;
    std::string net, starts_path, dump_path, check_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--show") show = true;
        else if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); return 2; }
        else if (a == "--net") net = argv[++i];
        else if (a == "--starts") starts_path = argv[++i];  // play games from these positions
        else if (a == "--dump") dump_path = argv[++i];
        else if (a == "--check") check_path = argv[++i];    // compare the games with a CPU program's dump
        else {
            unsigned long long v = std::stoull(argv[++i]);
            if (a == "--n") n = (int)v;
            else if (a == "--nodes") nodes = (int)v;
            else if (a == "--lanes") lanes = (int)v;
            else if (a == "--rounds") rounds = (int)v;
            else if (a == "--plies") max_plies = (int)v;
            else if (a == "--features") features = (u32)v;
            else if (a == "--seconds") seconds = (double)v;    // keep n games going for this long
            else if (a == "--seed") rng_s ^= (u64)v * 0x9E3779B97F4A7C15ull;
            else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        }
    }
    std::vector<short> weights(8, 0);
#ifdef RD_NET
    rn::HostNet host(net.c_str());
    auto upload = [](const void* data, size_t bytes) {
        void* d = gpu_alloc(bytes);
        gpu_up(d, data, bytes);
        return d;
    };
#ifdef FAST_NET
    nf::Net device = nf::make_net(host.net, upload);
#else
    rn::Net device = host.net;
    device.ft = (const int8_t*)upload(host.net.ft, (size_t)rn::BLOCKS * 768 * rn::H);
    device.ft_b = (const int16_t*)upload(host.net.ft_b, rn::H * 2);
    device.out_w = (const int16_t*)upload(host.net.out_w, (size_t)rn::OUT * 2 * rn::H * 2);
    device.w1 = (const int8_t*)upload(host.net.w1, (size_t)rn::OUT * rn::H1 * rn::H);
    device.tail = (const float*)upload(host.net.tail, (size_t)rn::OUT * rn::TAIL * 4);
#endif
#elif NETW > 0
    weights.assign(NET_WSIZE, 0);
    FILE* f = fopen(net.c_str(), "rb");
    if (!f || fread(weights.data(), 2, weights.size(), f) != weights.size()) {
        fprintf(stderr, "--net FILE with %zu weights is needed\n", weights.size());
        return 1;
    }
    fclose(f);
#endif
    std::vector<Pos> starts;
    if (!starts_path.empty()) {
        starts = read_starts(starts_path.c_str());
        if (starts.empty()) { fprintf(stderr, "no positions in %s\n", starts_path.c_str()); return 1; }
    } else starts = make_positions(n);
    Card card(n, lanes, rounds, (u32)nodes, features, weights);
#ifdef RD_NET
    card.net = device;
#endif
    std::vector<Done> finished_now;
    auto begin = std::chrono::steady_clock::now();
    if (starts_path.empty()) {  // independent positions
        std::vector<GameKeys> history(n, GameKeys{});
        for (int i = 0; i < n; ++i) history[i].slot = (u32)i | SLOT_FRESH;
        card.submit(starts, history);
        std::vector<SearchResult> results(n);
        for (size_t have = 0; have < (size_t)n;) {
            card.results(finished_now);
            for (const Done& d : finished_now) results[d.item] = d.res;  // the ring has not wrapped: number = position
            have += finished_now.size();
        }
        double took = seconds_since(begin);
        unsigned long long total = 0;
        for (const auto& r : results) total += r.nodes;
        printf("cuda w=%d lanes=%d: %llu nodes %.3fs %.3f Mnodes/s\n", NETW, card.max_lanes, total, took,
               total / took / 1e6);
        if (show)
            for (int i = 0; i < n; ++i) {
                const auto& r = results[i];
                u32 m = r.move;
                char s[6] = {(char)('a' + (m & 7)), (char)('1' + ((m & 63) >> 3)), (char)('a' + ((m >> 6) & 7)),
                             (char)('1' + (((m >> 6) & 63) >> 3)), 0, 0};
                if ((m >> 12) >= 8) s[4] = "nbrq"[(m >> 12) & 3];
                printf("  %d %s score %d nodes %u depth %d\n", i, m ? s : "0000", r.score, r.nodes, r.depth);
            }
        return 0;
    }
    // games: a finished search is played and its game's next one submitted while the other lanes go on;
    // with --seconds a finished game's slot takes a new one. n above lanes keeps a few searches waiting.
    std::vector<Game> games;
    size_t next = 0;
    std::vector<Pos> positions;
    std::vector<GameKeys> histories;
    std::vector<u32> game_of(card.prm.ring, 0);
    std::vector<char> busy(card.prm.ring, 0);
    std::vector<u32> waiting;  // games whose next search still needs a free ring entry
    unsigned long long total = 0, plies = 0, finished = 0, running = 0;
    auto enter = [&](u32 g) {
        games[g].prepare(max_plies);
        if (games[g].outcome != Playing && seconds) {
            ++finished;
            games[g] = Game(starts[next++ % starts.size()]);
            games[g].adjudicate = adjudicate;
            games[g].prepare(max_plies);
        }
        if (games[g].outcome == Playing) waiting.push_back(g);
    };
    for (; next < (size_t)n; ++next) {
        games.emplace_back(starts[next % starts.size()]);
        games.back().adjudicate = adjudicate;
    }
    for (u32 g = 0; g < (u32)n; ++g) enter(g);
    while (!seconds || seconds_since(begin) < seconds) {
        positions.clear();
        histories.clear();
        size_t used = 0;
        for (; used < waiting.size(); ++used) {
            const u32 g = waiting[used], entry = (card.prm.total + (u32)used) % card.prm.ring;
            if (busy[entry]) break;
            busy[entry] = 1;
            game_of[entry] = g;
            positions.push_back(games[g].pos);
            histories.push_back(games[g].past());
            histories.back().slot = g | (games[g].trace.empty() ? SLOT_FRESH : 0);
        }
        waiting.erase(waiting.begin(), waiting.begin() + used);
        running += used;
        if (used) card.submit(positions, histories);
        if (!running) break;
        card.results(finished_now);
        for (const Done& d : finished_now) {
            const u32 g = game_of[d.item];
            busy[d.item] = 0;
            games[g].play(d.res);
            total += d.res.nodes;
            enter(g);
        }
        plies += finished_now.size();
        running -= finished_now.size();
    }
    double took = seconds_since(begin);
    printf("RESULT w=%d features=%u games=%d lanes=%d seconds=%.1f plies=%llu nodes=%llu mnps=%.3f plies_s=%.1f\n",
           NETW, features, n, card.max_lanes, took, plies, total, total / took / 1e6, plies / took);
    printf("lanes asking for the net: %.1f%% a round, %.3f evaluations a node\n",
           100.0 * card.served / ((double)card.first * rounds * card.max_lanes), (double)card.served / total);
    if (!dump_path.empty()) write_games(dump_path.c_str(), games);
    if (!check_path.empty()) {
        size_t same = same_as_file(check_path.c_str(), games);
        printf("IDENTICAL %zu of %zu games\n", same, games.size());
        return same == games.size() ? 0 : 1;
    }
    return 0;
}
