// The kernels: cuda/rdsearch.cu's for one player a program. chess.h, port/ and metal/ headers come before.
using namespace rg;
enum { C_REQ, C_SERVE, C_DONE, C_SPLIT, C_ARGS, C_COUNT = 8 };  // counters; C_ARGS: three words, how many groups the net needs
struct StepArgs { u32 count; int budget, allow, keep, jobs, snap; };
typedef FixedCfg<P_TT, P_CONT, P_CORR, P_COUNTER, P_CAPTURE, P_THREAT, P_TT8> StepCfg;

INL Hot hot_of(device int4* all, u32 id) { Hot h; h.at = all + (size_t)(id / 32) * (HOT * 32) + id % 32; return h; }

#ifndef TEST_TABLES
#define TEST_TABLES 0xffffffffu  // timing only: tables folded onto those of a few lanes
#endif
kernel void sizes_k(device u32* out [[buffer(0)]]) {
    out[0] = sizeof(Lane); out[1] = sizeof(StepCfg); out[2] = sizeof(Job); out[3] = sizeof(Done); out[4] = sizeof(Head); out[5] = sizeof(Team);
    out[6] = HOT * 16; out[7] = NF_STRIDE * 16; out[8] = sizeof(NetInfo); out[9] = sizeof(Params);
}
kernel void tables_k(device const Job* jobs [[buffer(0)]], constant StepArgs& a [[buffer(1)]], device short* tables [[buffer(2)]],
                     constant StepCfg& g [[buffer(3)]], uint j [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device int4* p = (device int4*)(tables + (size_t)jobs[j].lane * g.words);
    const int count = jobs[j].count;
    for (u32 i = lane; i < g.words / 8; i += 32) {
        const int what = tables_job(g, i * 8, count, a.keep);
        if (what == T_KEEP) continue;
        int4 v = 0;
        if (what == T_HALVE) { v = p[i]; for (int k = 0; k < 4; k++) v[k] = halve2(v[k]); }
        p[i] = v;
    }
}
kernel void start_k(device const Job* jobs [[buffer(0)]], device Lane* lanes [[buffer(1)]], device int4* hot [[buffer(2)]], uint j [[thread_position_in_grid]]) {
    device Lane* L = lanes + jobs[j].lane;
    const BPos root = jobs[j].root;
    lane_start(L, root, jobs[j].keys, jobs[j].nkeys, jobs[j].count);
    L->nodes = jobs[j].spent;
    L->plain = jobs[j].spent != 0;
    L->state = 1;
    const Frame f = L->F[0];
    hot_store(hot_of(hot, (u32)jobs[j].lane), f, root, L->fp, L->phase, L->ret, L->nodes);
}
kernel void empty_k(device int4* hot [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    hot_of(hot, id).at[(HOT - 1) * 32] = int4(0, PH_COUNT, 0, 0);
}
kernel void step_k(device Lane* lanes [[buffer(0)]], device short* tables [[buffer(1)]], constant StepCfg& g [[buffer(2)]], constant StepArgs& a [[buffer(3)]],
                   device atomic_uint* ctr [[buffer(4)]], device u32* list [[buffer(5)]], device Done* done [[buffer(6)]], device int4* hot [[buffer(7)]], device const int* values [[buffer(8)]], device atomic_uint* marks [[buffer(9)]],
                   threadgroup Team* team [[threadgroup(0)]], uint group [[threadgroup_position_in_grid]], uint at [[thread_index_in_simdgroup]]) {
    const u32 base = group * 32, id = base + at;
    device Lane* L = lanes + id;
    device short* w = tables + (size_t)(id & TEST_TABLES) * g.words;
    Mate mate;
    mate.t = team; mate.lanes = lanes + base; mate.tables = tables + (size_t)(base & TEST_TABLES) * g.words; mate.words = g.words; mate.lane = at;
#ifdef RG_TICKS  // marks: the clock, groups that have ended, then time by part of the step
    if (base >= a.count) {
        if (at == 0) while (atomic_load_explicit(marks + 1, memory_order_relaxed) < group) for (int i = 0; i < 8; i++) atomic_fetch_add_explicit(marks, 1u, memory_order_relaxed);
        if (at == 0) atomic_store_explicit(marks + 1, 0u, memory_order_relaxed);
        return;
    }
    mate.clock = marks;
    if (at == 0) { for (int k = 0; k < 28; k++) team->ticks[k] = 0; team->at = 27; team->last = atomic_load_explicit(marks, memory_order_relaxed); }
#endif
    int asked = 0;
    const int end = lane_step(L, g, (device Slot*)w, w, a.budget, a.allow, hot_of(hot, id), mate, id >= a.count, g.par, asked, values[id]);
#ifdef TEST_WORK  // timing: this much more arithmetic a launch, to see whether arithmetic is what it waits for
    { u32 x = id + 1; for (int i = 0; i < TEST_WORK; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; } if (x == 0) L->state = 7; }
#endif
#ifdef TEST_LINES  // timing: this many more loads a lane, each of a line of its own; TEST_CHAIN: one after the other
    { u32 x = id * 2654435761u + (u32)L->nodes, sum = 0;
      for (int i = 0; i < TEST_LINES; i++) { x = x * 1664525u + 1013904223u; sum += *(device const u32*)(tables + (size_t)((x >> 4) % (a.count * (g.words / 64))) * 64);
#ifdef TEST_CHAIN
        x += sum & 1;
#endif
      } if (sum == 12345) L->state = 7; }
#endif
    if (end == 1) {
        L->state = 0;
        Done d;
        d.r = L->res; d.lane = (int)id; d.overflow = L->overflow; d.max_fp = L->max_fp; d.max_arena = L->max_arena;
        done[atomic_fetch_add_explicit(ctr + C_DONE, 1u, memory_order_relaxed) % (2 * a.count)] = d;
    } else if (end == 2) list[atomic_fetch_add_explicit(ctr + C_REQ, 1u, memory_order_relaxed)] = id | (u32)asked << 24;
#ifdef RG_TICKS
    simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (at == 0) {
        team->ticks[26] += atomic_load_explicit(marks, memory_order_relaxed) - team->last;
        for (int k = 0; k < 28; k++) atomic_fetch_add_explicit(marks + 2 + k, team->ticks[k] >> 8, memory_order_relaxed);
        atomic_fetch_add_explicit(marks + 1, 1u, memory_order_relaxed);
    }
#endif
}
kernel void prepare_k(device u32* ctr [[buffer(0)]]) {
    ctr[C_SERVE] = ctr[C_REQ];
    ctr[C_SPLIT] += ctr[C_REQ];
    ctr[C_ARGS] = ctr[C_REQ]; ctr[C_ARGS + 1] = ctr[C_ARGS + 2] = 1;
    ctr[C_REQ] = 0;
}
kernel void snap_k(device const u32* ctr [[buffer(0)]], device u32* snap [[buffer(1)]], constant StepArgs& a [[buffer(2)]]) {
    for (int k = 0; k < C_COUNT; k++) snap[a.snap * C_COUNT + k] = ctr[k];
}
kernel void net_k(device Lane* lanes [[buffer(0)]], device short* tables [[buffer(1)]], constant StepCfg& g [[buffer(2)]], device const u32* list [[buffer(5)]],
                  device uint4* acc [[buffer(6)]], device Head* heads [[buffer(7)]], device const uint4* ft [[buffer(8)]], device const uint4* bias [[buffer(9)]],
                  device const uint4* out_w [[buffer(10)]], device const W1* w1 [[buffer(11)]], device const float* tail [[buffer(12)]], constant NetInfo& info [[buffer(13)]], device int* values [[buffer(16)]],
#ifdef NET_TEST
                  device uint4* acc_out [[buffer(14)]], device int* scores [[buffer(15)]],
#endif
                  threadgroup uint* share [[threadgroup(0)]], uint i [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const u32 id = list[i] & 0xffffff;
    device Lane* L = lanes + id;
    const int ply = (int)(list[i] >> 24);
    const BPos p = L->P[ply];
    const BPos b = L->P[max(ply - 1, 0)];
    const ulong4 before = ulong4(b.q0, b.q1, b.q2, b.blk);
    const uint before_key = (uint)b.key;
    const Net net = {ft, bias, out_w, w1, tail, info};
#ifdef NET_TEST
    const int v = net_evaluate(net, ulong4(p.q0, p.q1, p.q2, p.blk), p.stm, ply, acc + (size_t)(id & NT_ACC) * NF_STRIDE, acc_out + (size_t)(id & NT_ACC) * NF_STRIDE, before, before_key, heads + id, (threadgroup ushort*)(share + 192), share, lane);
    if (!lane) scores[i] = v;
#else
    const int v = net_evaluate(net, ulong4(p.q0, p.q1, p.q2, p.blk), p.stm, ply, acc + (size_t)id * NF_STRIDE, acc + (size_t)id * NF_STRIDE, before, before_key, heads + id, (threadgroup ushort*)(share + 192), share, lane);
    if (!lane) values[id] = v;
#endif
}
