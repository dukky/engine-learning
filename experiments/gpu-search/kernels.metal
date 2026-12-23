// Kernels; chess.h is prepended by the host before run-time compilation.
struct PerftParams { uint n; uint base; uint depth; uint pad; };

kernel void perft_k(device const Pos* items [[buffer(0)]], device u64* out [[buffer(1)]],
                    constant PerftParams& prm [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.n) return;
    Pos r = items[prm.base + gid];
    out[prm.base + gid] = perft_run(r, (int)prm.depth);
}

#ifdef SEARCH_H  // the search kernel; perft loads only chess.h
struct StepParams { uint slice; uint total; uint node_limit; uint max_depth; uint reset; uint feat; };
// Persistent lanes: run a slice; a finished lane stores its result and takes the next position.
kernel void step_k(device LaneMem* lanes [[buffer(0)]], device const Pos* items [[buffer(1)]],
                   device SearchResult* out [[buffer(2)]], device atomic_uint* ctr [[buffer(3)]],
                   constant StepParams& prm [[buffer(4)]], device const short* W [[buffer(5)]],
                   device short* acc [[buffer(6)]], uint gid [[thread_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]], device const GameKeys* games [[buffer(10)]],
                   device TTEntry* games_tt [[buffer(11)]], device KeepState* keep [[buffer(12)]]
#ifdef SPLIT_NET
                   , device uint* list [[buffer(7)]]
#endif
                   ) {
    // The host dispatches one thread per allocated lane, rounded to whole SIMD groups.
    device LaneMem* L = lanes + gid;
    if (prm.reset) L->state = 0;
    bool alive = L->state != 2;
    if (alive && L->state == 0) {
        uint i = atomic_fetch_add_explicit(&ctr[0], 1u, memory_order_relaxed);
        if (i >= prm.total) { L->state = 2; alive = false; }
        else {
            Pos r = items[i];
            u32 feat = prm.feat;
            L->ttslot = games[i].slot & ~SLOT_FRESH;
            if (prm.feat & F_KEEP) feat = keep_load(L, keep + L->ttslot, games[i].slot, feat);
            search_init(L, r, prm.node_limit, (int)prm.max_depth, feat, W, acc + (size_t)gid * NET_ACC_STRIDE, games + i);
            L->item = (int)i; L->state = 1;
        }
    }
    bool finished = search_step(L, prm.slice, W, acc, gid, lane, alive,
                                (prm.feat & F_KEEP) ? games_tt : (device TTEntry*)nullptr);
    if (alive && finished) {
        out[L->item] = L->res;
        if (prm.feat & F_KEEP) keep_store(L, keep + L->ttslot, prm.feat);
        atomic_fetch_add_explicit(&ctr[1], 1u, memory_order_relaxed);
        L->state = 0;
    }
#ifdef SPLIT_NET
    // L->rq is cleared by eval_k once served, so a non-zero type is a fresh request.
    if (alive && L->rq.type != 0) list[atomic_fetch_add_explicit(&ctr[2], 1u, memory_order_relaxed)] = gid;
#endif
}

#if NETW > 0
// Turns the request count into the indirect dispatch size of eval_k and resets the counter.
kernel void prepare_k(device uint* ctr [[buffer(3)]], device uint* args [[buffer(8)]],
                      constant uint& per_request [[buffer(9)]]) {
    uint n = ctr[2];
    ctr[3] = n; ctr[2] = 0;
    args[0] = per_request == 32 ? n : (n + 31) / 32; args[1] = 1; args[2] = 1;
}
// One batch of requests gathered from all lanes. EVAL_K 1: a thread per request, so every SIMD lane
// has work; EVAL_K 32: a SIMD group per request.
#ifndef EVAL_K
#define EVAL_K 1
#endif
kernel void eval_k(device LaneMem* lanes [[buffer(0)]], device const uint* ctr [[buffer(3)]],
                   device const short* W [[buffer(5)]], device short* acc [[buffer(6)]],
                   device const uint* list [[buffer(7)]], uint gid [[thread_position_in_grid]],
                   uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint i = EVAL_K == 32 ? group : gid;
    if (i >= ctr[3]) return;
    device LaneMem* L = lanes + list[i];
    NetReq rq = L->rq;
    device short* par = acc + (size_t)list[i] * NET_ACC_STRIDE + rq.ply * 2 * NETW;
    int s = net_vec_range(par, par + 2 * NETW, W, rq.type, rq.lo, rq.hi, rq.n, (int)rq.stm,
                          EVAL_K == 32 ? lane : 0u, (uint)EVAL_K);
#if EVAL_K == 32
    s = simd_sum(s);
    if (lane != 0) return;
#endif
    if (rq.type != 1) L->evalres = net_term(s, (int)rq.stm, W);
    L->rq.type = 0;
}
#endif
#endif
