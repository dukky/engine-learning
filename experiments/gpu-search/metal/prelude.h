// Lets Metal's compiler (language 4.1, whose pointers need no address space) read the source written for CUDA:
// a warp is a SIMD group of 32.
#define __host__
#define __device__
#define make_int4(a, b, c, d) int4(a, b, c, d)
#define __syncwarp() simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)
#define __shfl_sync(all, v, from) simd_shuffle(v, (ushort)(from))
#define __shfl_up_sync(all, v, off) simd_shuffle_up(v, (ushort)(off))
#define __shfl_xor_sync(all, v, off) simd_shuffle_xor(v, (ushort)(off))
#define __ballot_sync(all, v) ((uint)(simd_vote::vote_t)simd_ballot(v))
#define __popc(v) ((int)popcount((uint)(v)))
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#pragma clang diagnostic ignored "-Wunused-variable"
