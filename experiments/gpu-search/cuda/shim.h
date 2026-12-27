// Stands in for the CUDA toolkit so that search.cu can be built and run on a CPU (-DGPU_EMU): a "kernel"
// is run once per thread index, one after another. It checks the shared source under the CUDA branches;
// it says nothing about nvcc or about speed.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define __host__
#define __device__
#define __global__
struct int4 { int x, y, z, w; };
struct Dim3 { unsigned x = 0, y = 0, z = 0; };
static Dim3 blockIdx, threadIdx, blockDim;
static inline unsigned atomicAdd(unsigned* p, unsigned v) { unsigned old = *p; *p += v; return old; }
static inline unsigned atomicCAS(unsigned* p, unsigned was, unsigned v) { unsigned old = *p; if (old == was) *p = v; return old; }
static inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { unsigned long long old = *p; *p += v; return old; }
// As on the card, the thread count is rounded up to whole blocks of 256, so a kernel must bound itself.
#define LAUNCH(kernel, threads, ...)                                                  \
    for (unsigned t_ = 0; t_ < ((unsigned)(threads) + 255) / 256 * 256; ++t_) {       \
        blockDim.x = 256; blockIdx.x = t_ / 256; threadIdx.x = t_ % 256;              \
        kernel(__VA_ARGS__);                                                          \
    }
#ifdef GPU_WARP
// Real warps for the step kernel, the net and own_k: a coroutine a thread, meeting at every exchange between threads (cuda/build.sh warp
// rds). The warps of a block run side by side, each to its next exchange, in an order that a random generator changes all the time.
#ifdef __aarch64__  // the system's own switch asks the kernel each time, 100 times slower
struct Context { void* sp; };
__asm__(".text\n.p2align 2\n.globl _shim_switch\n_shim_switch:\n.globl shim_switch\nshim_switch:\n"
        "sub sp, sp, #160\nstp x19, x20, [sp]\nstp x21, x22, [sp, #16]\nstp x23, x24, [sp, #32]\nstp x25, x26, [sp, #48]\nstp x27, x28, [sp, #64]\n"
        "stp x29, x30, [sp, #80]\nstp d8, d9, [sp, #96]\nstp d10, d11, [sp, #112]\nstp d12, d13, [sp, #128]\nstp d14, d15, [sp, #144]\n"
        "mov x9, sp\nstr x9, [x0]\nldr x9, [x1]\nmov sp, x9\n"
        "ldp x19, x20, [sp]\nldp x21, x22, [sp, #16]\nldp x23, x24, [sp, #32]\nldp x25, x26, [sp, #48]\nldp x27, x28, [sp, #64]\n"
        "ldp x29, x30, [sp, #80]\nldp d8, d9, [sp, #96]\nldp d10, d11, [sp, #112]\nldp d12, d13, [sp, #128]\nldp d14, d15, [sp, #144]\n"
        "add sp, sp, #160\nret\n");
extern "C" void shim_switch(Context* from, Context* to);
static inline void context_make(Context& c, char* stack, size_t size, void (*entry)()) {
    void** at = (void**)(((size_t)(stack + size) & ~(size_t)15) - 160);
    memset(at, 0, 160);
    at[11] = (void*)entry;
    c.sp = at;
}
#elif defined(__x86_64__) && defined(__linux__)
struct Context { void* sp; };
__asm__(".text\n.p2align 4\n.globl shim_switch\nshim_switch:\npush %rbp\npush %rbx\npush %r12\npush %r13\npush %r14\npush %r15\nmov %rsp, (%rdi)\n"
        "mov (%rsi), %rsp\npop %r15\npop %r14\npop %r13\npop %r12\npop %rbx\npop %rbp\nret\n");
extern "C" void shim_switch(Context* from, Context* to);
static inline void context_make(Context& c, char* stack, size_t size, void (*entry)()) {
    void** at = (void**)(((size_t)(stack + size) & ~(size_t)15) - 64);
    memset(at, 0, 64);
    at[6] = (void*)entry;
    c.sp = at;
}
#else
#include <ucontext.h>
typedef ucontext_t Context;
static inline void shim_switch(Context* from, Context* to) { swapcontext(from, to); }
static inline void context_make(Context& c, char* stack, size_t size, void (*entry)()) {
    getcontext(&c);
    c.uc_stack.ss_sp = stack; c.uc_stack.ss_size = size; c.uc_link = nullptr;
    makecontext(&c, entry, 0);
}
#endif
#define __shared__ static
struct Block {
    enum { MOST = 256, STACK = 262144 };
    Context home, at[MOST];
    char* stack = (char*)malloc((size_t)MOST * STACK);
    bool over[MOST];
    unsigned slot[MOST / 32][2][32], met[MOST], now, size, arrived, chance = 1, ticks = 0;
    void (*body)(void*);
    void* arg;
    static Block& get() { static Block b; return b; }
    static void entry() { Block& b = get(); b.body(b.arg); b.over[b.now] = true; shim_switch(&b.at[b.now], &b.home); }
    unsigned random() { chance ^= chance << 13; chance ^= chance >> 17; chance ^= chance << 5; return chance; }
    void run(unsigned threads, void (*b)(void*), void* a) {
        if (threads > MOST) { fprintf(stderr, "block too large for the stand-in\n"); abort(); }
        body = b; arg = a; size = live = threads; arrived = 0;
        for (unsigned t = 0; t < size; t++) {
            context_make(at[t], stack + (size_t)t * STACK, STACK, entry);
            over[t] = false; met[t] = 0;
        }
        const unsigned warps = size / 32;
        for (unsigned left = warps; left;) {
            const unsigned w = random() % warps;
            { bool all = true; for (unsigned l = 0; l < 32; l++) all &= over[w * 32 + l]; if (all) continue; }
            for (unsigned times = 1 + random() % 40; times; times--) {
                unsigned ended = 0, gone = 0;
#ifdef W_APART  // whoever comes first runs ahead to the next exchange: another one each time
                const unsigned mix = random() & 31;
#else
                const unsigned mix = 0;
#endif
                for (unsigned l_ = 0; l_ < 32; l_++) {  // neighbours that share a game meet each other only, and may end before the rest
                    now = w * 32 + (l_ ^ mix);
                    if (over[now]) { gone++; continue; }
                    threadIdx.x = now;
                    shim_switch(&home, &at[now]);
                    if (over[now]) gone++;
                }
                ended = gone == 32 ? 32 : 0;
                left -= ended != 0;
                if (ended) times = 1;
                if (ended) { live -= 32; if (arrived && arrived == live) { arrived = 0; gate++; } }  // who has left is not waited for
            }
        }
    }
    void* where[MOST][6];
    __attribute__((noinline)) const unsigned* meet(unsigned v) {
        const unsigned me = now, k = met[me]++ & 1;
#ifdef SHIM_WHERE  // every thread of a warp must meet at the same place of the program
        void** fr = (void**)__builtin_frame_address(0);
        for (int d = 0; d < 6; d++) { where[me][d] = fr ? fr[1] : nullptr; if (fr) fr = (void**)fr[0]; }
        if (me % 32 == 31) for (int i = 0; i < 31; i++) if (memcmp(where[me - 31 + i], where[me], sizeof where[0])) {
            fprintf(stderr, "ENTRY %p\n", (void*)&Block::entry);
            for (int d = 0; d < 6; d++) fprintf(stderr, "thread %d %p  thread 31 %p\n", i, where[me - 31 + i][d], where[me][d]);
            abort();
        }
#endif
        slot[me / 32][k][me % 32] = v;
        shim_switch(&at[me], &home);
        return slot[me / 32][k];
    }
    unsigned gate = 0, live = 0;
    void meet_all() {  // every thread of the block
        const unsigned mine = gate;
        if (++arrived == live) { arrived = 0; gate++; }
        for (;;) { const unsigned* s = meet(gate != mine); bool all = true; for (int i = 0; i < 32; i++) all &= s[i] != 0; if (all) return; }
    }
};
template <class T> static inline unsigned to_word(T v) { static_assert(sizeof(T) == 4, ""); unsigned u; memcpy(&u, &v, 4); return u; }
template <class T> static inline T from_word(unsigned u) { T v; memcpy(&v, &u, 4); return v; }
static inline unsigned __ballot_sync(unsigned, bool v) { const unsigned* s = Block::get().meet(v); unsigned r = 0; for (int i = 0; i < 32; i++) r |= (unsigned)(s[i] != 0) << i; return r; }
template <class T> static inline T __shfl_sync(unsigned, T v, int from) { return from_word<T>(Block::get().meet(to_word(v))[from & 31]); }
template <class T> static inline T __shfl_xor_sync(unsigned, T v, int x) { const unsigned me = Block::get().now % 32; return from_word<T>(Block::get().meet(to_word(v))[me ^ x]); }
template <class T> static inline T __shfl_up_sync(unsigned, T v, int off) { const int me = Block::get().now % 32; const unsigned* s = Block::get().meet(to_word(v)); return me >= off ? from_word<T>(s[me - off]) : v; }
static inline void __syncwarp() { Block::get().meet(0); }
static inline void __syncthreads() { Block::get().meet_all(); }
static inline void __threadfence_block() {}
static inline void __threadfence() {}
static inline unsigned atomicAnd(unsigned* p, unsigned v) { unsigned old = *p; *p &= v; return old; }
static inline unsigned atomicOr(unsigned* p, unsigned v) { unsigned old = *p; *p |= v; return old; }
static inline unsigned atomicSub(unsigned* p, unsigned v) { unsigned old = *p; *p -= v; return old; }
static inline unsigned stand_in_clock() { return Block::get().ticks += 100; }  // no time, only something that grows
template <class T> static inline T __ldg(const T* p) { return *p; }
static inline int __clz(int v) { return v ? __builtin_clz(v) : 32; }
static inline int __ffs(int v) { return __builtin_ffs(v); }
static inline int __popc(unsigned v) { return __builtin_popcount(v); }
static inline int4 make_int4(int x, int y, int z, int w) { return int4{x, y, z, w}; }
template <class T> static inline T min(T a, T b) { return b < a ? b : a; }
template <class T> static inline T max(T a, T b) { return a < b ? b : a; }
#define LAUNCH_WARPS(block, kernel, threads, ...)                                                        \
    for (unsigned t_ = 0; t_ < ((unsigned)(threads) + (block) - 1) / (block); t_++) {                    \
        blockDim.x = (block); blockIdx.x = t_;                                                           \
        auto body_ = [&] { kernel(__VA_ARGS__); };                                                       \
        Block::get().run(block, [](void* b) { (*(decltype(body_)*)b)(); }, &body_);                      \
    }
#endif
static inline void* gpu_alloc(size_t n) { return calloc(n, 1); }
static inline void gpu_up(void* d, const void* s, size_t n) { memcpy(d, s, n); }
static inline void gpu_down(void* d, const void* s, size_t n) { memcpy(d, s, n); }
static inline void gpu_sync() {}
static inline void gpu_fill(void* d, int v, size_t n) { memset(d, v, n); }
enum { cudaSuccess, cudaMemcpyHostToDevice };
static inline int cudaMalloc(void** d, size_t n) { *d = calloc(n, 1); return cudaSuccess; }
static inline void cudaFree(void* d) { free(d); }
static inline void cudaMemcpy(void* d, const void* s, size_t n, int) { memcpy(d, s, n); }
static inline void cudaMemcpyAsync(void* d, const void* s, size_t n, int, int = 0) { memcpy(d, s, n); }
