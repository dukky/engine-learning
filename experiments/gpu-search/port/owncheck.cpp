// The shared queue of cuda/own.h under real threads, one for each warp: every step and every evaluation done once, a group stepped only when
// its evaluations are all there, nothing left over at the end.   c++ -std=c++17 -O2 -pthread port/owncheck.cpp && ./a.out SECONDS
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
typedef uint32_t u32; typedef uint64_t u64;
#define __device__
#define CTZ(x) ((int)__builtin_ctzll(x))
#define own_volatile(x) __atomic_load_n(&(x), __ATOMIC_SEQ_CST)
#define OWN_QUEUE_ONLY
static inline u32 atomicAdd(u32* p, u32 v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
static inline u32 atomicSub(u32* p, u32 v) { return __atomic_fetch_sub(p, v, __ATOMIC_SEQ_CST); }
static inline u32 atomicAnd(u32* p, u32 v) { return __atomic_fetch_and(p, v, __ATOMIC_SEQ_CST); }
static inline u32 atomicOr(u32* p, u32 v) { return __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST); }
static inline void __threadfence_block() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
#include "../cuda/own.h"
int main(int argc, char** argv) {
    const double seconds = argc > 1 ? atof(argv[1]) : 5;
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    unsigned long long launches = 0, steps = 0, evals = 0, bad = 0;
    std::vector<std::thread> crew;
    for (unsigned seed = 1; std::chrono::steady_clock::now() < end; launches++, seed++) {
        const u32 groups = 1 + seed % 32, quota = 200;
        Board b = {};
        b.ready = groups >= 32 ? ~0u : (1u << groups) - 1;
        std::atomic<u32> done{0}, made{0}, wrong{0};
        std::atomic<u32> pending[OWN_GROUPS];  // games of the group that wait; bit by bit
        std::atomic<bool> dead[OWN_GROUPS], busy[OWN_GROUPS];
        for (int k = 0; k < OWN_GROUPS; k++) pending[k] = 0, dead[k] = busy[k] = false;
        crew.clear();
        for (u32 w = 0; w < OWN_WARPS; w++) crew.emplace_back([&, w] {
            u32 r = seed * 2654435761u + w * 40503u + 1;
            auto rnd = [&] { r ^= r << 13; r ^= r >> 17; r ^= r << 5; return r; };
            for (;;) {
                const u32 job = own_take(&b, w < OWN_TEAMS, done >= quota, rnd()), kind = job & 255, k = job >> 8 & 255;
                if (kind == OWN_LEAVE) break;
                if (kind == OWN_WAIT) { if (rnd() % 4 == 0) std::this_thread::yield(); continue; }
                if (kind == OWN_STEP) {
                    if (busy[k].exchange(true) || pending[k] || dead[k]) wrong++;
                    if (rnd() % 8 == 0) std::this_thread::yield();
                    const u32 wanted = rnd() % 3 ? rnd() & rnd() : rnd() % 2 ? 1u << rnd() % 32 : 0;
                    const bool alive = wanted || rnd() % 16;
                    if (!alive) dead[k] = true;
                    done++;
                    pending[k] = wanted;
                    busy[k] = false;
                    own_stepped(&b, k, wanted, (u32)__builtin_popcount(wanted), alive);
                } else {
                    const u32 bit = 1u << (job >> 16);
                    if (rnd() % 32 == 0) std::this_thread::yield();
                    if (!(pending[k].fetch_and(~bit) & bit) || busy[k]) wrong++;
                    made++;
                    own_evaluated(&b, k);
                }
            }
        });
        for (auto& t : crew) t.join();
        for (u32 k = 0; k < groups; k++) wrong += pending[k] != 0 || b.want[k] || b.left[k] || ((b.ready >> k & 1) == (u32)dead[k].load());
        wrong += b.open != 0 || b.asked != 0;
        bad += wrong; steps += done; evals += made;
        if (wrong && bad < 20) printf("WRONG launch %u: %u errors\n", seed, wrong.load());
    }
    printf("%llu launches, %llu steps, %llu evaluations, %llu errors\n", launches, steps, evals, bad);
    return bad != 0;
}
