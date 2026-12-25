// Search steps and net evaluations in one long kernel (--one N), instead of two kernels in turn. The same games, results equal.
//
// A processor of the card runs one block of 8 warps, all that fit beside each other with the step's 255 registers. The block has a fixed
// share of the games, in groups of a warp's games, and its warps choose what to do from the block's shared memory: step a group whose
// evaluations have all arrived; else evaluate one wanted position; else wait. So a group waits for its own evaluations only, never for the
// slowest group of the whole card, and the processor evaluates for one group while it steps another. That is meant for few games (below
// about 8 groups a processor). With many the two kernels in turn keep the card full anyway, and there the net has 12 warps a processor.
//
// Between launches everything is as after a round of the two kernels: no evaluation is outstanding. Included by rdsearch.cu.
#pragma once
#ifndef OWN_WARPS
#define OWN_WARPS 8
#endif
#ifndef OWN_TEAMS
#define OWN_TEAMS 6    // warps that may step: a step needs 6.5 KB of shared memory, and a block may have 48
#endif
#define OWN_GROUPS 32  // groups a block, at most: a bit each
#ifdef GPU_EMU
#define own_clock() stand_in_clock()
#else
#define own_clock() ((u32)clock())
#endif
#ifndef own_volatile
#define own_volatile(x) (*(volatile u32*)&(x))
#endif

struct Board {
    u32 want[OWN_GROUPS];  // games (threads of the group's step) whose evaluation nobody has taken yet
    u32 left[OWN_GROUPS];  // evaluations of the group not finished yet
    u32 ready;             // groups that can step
    u32 asked;             // groups with evaluations to take
    u32 open;              // groups between the start of a step and their last evaluation
};
enum { OWN_LEAVE, OWN_STEP, OWN_NET, OWN_WAIT };

// Thread 0 of a warp chooses for all 32: the kind of work, the group << 8, the game's thread << 16.
__device__ inline u32 own_take(Board* b, bool may_step, bool late, u32 turn) {
    if (may_step && !late) {
        const u32 r = own_volatile(b->ready);
        if (r) {
            const u32 s = turn & 31, up = r >> s << s, k = (u32)CTZ((u64)(up ? up : r)), bit = 1u << k;  // not always the lowest: no group is left behind
            atomicAdd(&b->open, 1u);  // before the group is taken, so that nobody sees all work done in between
            if (atomicAnd(&b->ready, ~bit) & bit) return OWN_STEP | k << 8;
            atomicSub(&b->open, 1u);
            return OWN_WAIT;
        }
    }
    const u32 a = own_volatile(b->asked);
    if (a) {
        const u32 k = (u32)CTZ((u64)a), m = own_volatile(b->want[k]);  // one group after the other: the first can go on sooner
        if (m) {
            const u32 bit = m & (0u - m), was = atomicAnd(&b->want[k], ~bit);
            if (was & bit) {
                if (was == bit) atomicAnd(&b->asked, ~(1u << k));  // none left; more come only after this one is finished
                return OWN_NET | k << 8 | (u32)CTZ((u64)bit) << 16;
            }
        }
        return OWN_WAIT;
    }
    // `ready` before `open`: a group is put back there before it stops being open
    const u32 r = own_volatile(b->ready);
    return (late || !r) && !own_volatile(b->open) && !own_volatile(b->asked) ? OWN_LEAVE : OWN_WAIT;
}

// Thread 0 of a warp after a step: the games in `wanted` wait for an evaluation; none: the group goes on, or ends here.
__device__ inline void own_finish(Board* b, u32 k, bool alive) {
    if (alive) atomicOr(&b->ready, 1u << k);
    atomicSub(&b->open, 1u);
}
__device__ inline void own_stepped(Board* b, u32 k, u32 wanted, u32 n, bool alive) {
    if (!wanted) { own_finish(b, k, alive); return; }
    b->left[k] = n;
    __threadfence_block();
    b->want[k] = wanted;
    __threadfence_block();
    atomicOr(&b->asked, 1u << k);
}
__device__ inline void own_evaluated(Board* b, u32 k) {
    if (atomicSub(&b->left[k], 1u) == 1) own_finish(b, k, true);
}

#ifndef OWN_QUEUE_ONLY
#ifdef OWN_COUNT  // where the warps' time goes: clock cycles of stepping, evaluating and waiting, waiting with no step left to begin, and the number of steps, evaluations
__device__ unsigned long long own_time[6];
#define OWN_ADD(i, v) atomicAdd(own_time + (i), (unsigned long long)(v))
#endif

__global__ void own_k(Lane* lanes, u32 count, short* tables, StepCfg g, u32* ctr, Done* done, int budget HOT_PARAM WHO_PARAM, NETS_PARAM,
                      int4* acc, nf::Head* heads, EvalPair* evals, u32 stride, u32 mask, u32 blocks, u32 cycles) {
    __shared__ union { Team team; u32 share[768]; } step[OWN_TEAMS];
    __shared__ u32 shares[OWN_WARPS - OWN_TEAMS][768];
    __shared__ Board board;
    const u32 warp = threadIdx.x / 32, at = threadIdx.x % 32, me = blockIdx.x;
    const u32 groups = (count + A_WARP - 1) / A_WARP;
    if (me >= groups) return;
    const u32 mine = (groups - me + blocks - 1) / blocks;  // groups me, me + blocks, ...
    const u32 start = own_clock();
    if (!threadIdx.x) {
        for (int k = 0; k < OWN_GROUPS; k++) board.want[k] = board.left[k] = 0;
        board.ready = mine >= 32 ? ~0u : (1u << mine) - 1;
        board.asked = board.open = 0;
    }
    __syncthreads();
    u32* const share = warp < OWN_TEAMS ? step[warp].share : shares[warp - OWN_TEAMS];
#ifdef OWN_COUNT
    u32 spent[4] = {0, 0, 0, 0}, begun = start;
    int was = 2;
#endif
    for (;;) {
#ifdef OWN_COUNT
        if (!at) { const u32 now = own_clock(); spent[was] += now - begun; begun = now; }
#endif
        u32 job = 0;
        if (!at) {
            const u32 now = own_clock();
            job = own_take(&board, warp < OWN_TEAMS, now - start >= cycles, now >> 8);
        }
        job = __shfl_sync(RG_ALL, job, 0);
        const u32 kind = job & 255, k = job >> 8 & 255, group = me + k * blocks;
#ifdef OWN_COUNT
        was = kind == OWN_STEP ? 0 : kind == OWN_NET ? 1 : begun - start >= cycles ? 3 : 2;
        if (!at && kind == OWN_NET) OWN_ADD(5, 1);
        if (!at && kind == OWN_STEP) OWN_ADD(4, 1);
#endif
        if (kind == OWN_LEAVE) break;
        if (kind == OWN_WAIT) continue;
        __threadfence_block();  // what other warps wrote before they gave this away
        if (kind == OWN_STEP) {
            u32 id;
            const u32 thread = group * 32 + at;
            const int end = step_games(lanes, count, tables, g, budget, ALLOW_ALL, thread, &step[warp < OWN_TEAMS ? warp : 0].team, id HOT_PASS2 WHO_PASS);
            if (end == 1) step_done(lanes + id, id, count, ctr, done);
            const u32 wanted = __ballot_sync(RG_ALL, end == 2);
            const bool alive = __ballot_sync(RG_ALL, hot_of(hot_all, thread).at[(HOT - 1) * 32].y != PH_COUNT) != 0;  // else every game of the group has ended
            __threadfence_block();
            __syncwarp();
            if (!__ballot_sync(RG_ALL, true)) break;  // never: all 32 threads' writes are out before thread 0 goes on
            if (!at) {
                own_stepped(&board, k, wanted, (u32)__popc(wanted), alive);
                if (wanted) atomicAdd(&ctr[C_SPLIT], (u32)__popc(wanted));
                atomicAdd(&ctr[C_STEPS], 1u);
            }
        } else {
            const u32 id = group * A_WARP + (job >> 16) / RG_GAP;
#ifdef RG_MATCH
            serve_one(lanes, id, nets, who, acc, heads, evals, stride, mask, share, at);
#else
            serve_one(lanes, id, net, acc, heads, evals, stride, mask, share, at);
#endif
            __threadfence_block();
            __syncwarp();
            if (!__ballot_sync(RG_ALL, true)) break;  // as above
            if (!at) own_evaluated(&board, k);
        }
    }
#ifdef OWN_COUNT
    if (!at) for (int i = 0; i < 4; i++) OWN_ADD(i, spent[i]);
#endif
}
#endif
