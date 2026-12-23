// Kernels; chess.h is prepended by the host before run-time compilation.
struct PerftParams { uint n; uint base; uint depth; uint pad; };

kernel void perft_k(device const Pos* items [[buffer(0)]], device u64* out [[buffer(1)]],
                    constant PerftParams& prm [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.n) return;
    Pos r = items[prm.base + gid];
    out[prm.base + gid] = perft_run(r, (int)prm.depth);
}

#ifdef SEARCH_H  // the search kernel; perft loads only chess.h
struct StepParams { uint slice; uint total; uint node_limit; uint max_depth; uint reset; };
// Persistent lanes: run a slice; a finished lane stores its result and takes the next position.
kernel void step_k(device LaneMem* lanes [[buffer(0)]], device const Pos* items [[buffer(1)]],
                   device SearchResult* out [[buffer(2)]], device atomic_uint* ctr [[buffer(3)]],
                   constant StepParams& prm [[buffer(4)]], device const short* W [[buffer(5)]],
                   device short* acc [[buffer(6)]], uint gid [[thread_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    // The host dispatches one thread per allocated lane, rounded to whole SIMD groups.
    device LaneMem* L = lanes + gid;
    if (prm.reset) L->state = 0;
    bool alive = L->state != 2;
    if (alive && L->state == 0) {
        uint i = atomic_fetch_add_explicit(&ctr[0], 1u, memory_order_relaxed);
        if (i >= prm.total) { L->state = 2; alive = false; }
        else {
            Pos r = items[i];
            search_init(L, r, prm.node_limit, (int)prm.max_depth, W, acc + (size_t)gid * NET_ACC_STRIDE);
            L->item = (int)i; L->state = 1;
        }
    }
    bool finished = search_step(L, prm.slice, W, acc, gid, lane, alive);
    if (alive && finished) {
        out[L->item] = L->res;
        atomic_fetch_add_explicit(&ctr[1], 1u, memory_order_relaxed);
        L->state = 0;
    }
}
#endif
