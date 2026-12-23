// Kernels; chess.h is prepended by the host before run-time compilation.
struct PerftParams { uint n; uint base; uint depth; uint pad; };

kernel void perft_k(device const Pos* items [[buffer(0)]], device u64* out [[buffer(1)]],
                    constant PerftParams& prm [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.n) return;
    Pos r = items[prm.base + gid];
    out[prm.base + gid] = perft_run(r, (int)prm.depth);
}
