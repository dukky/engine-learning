// Rustduck's whole search (port/rd_lane.h) with its net on Apple's GPU, one search a lane: the Metal side of cuda/rdsearch.cu.
//   metal/build.sh, then
//   rdsearch_metal --net FILE[:LAYOUT] --ref FILE [--lanes K]             compare with the engine's own results (port/enginerefs.cpp)
//   rdsearch_metal --net FILE[:LAYOUT] --starts FILE --nodes L --lanes K --seconds S [tt=9 cont=0 keep=7 ...]   games, a lane each
// The kernels are compiled at run time for this player and this net, from the copy metal/build.sh took of the sources.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#define GPU_METAL 1  // the Lane without the CPU stand-in's part
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "../chess.h"
#include "../rustduck_cpu.h"  // SearchResult
#include "../search.h"
#include "../selfplay.h"
#include "../positions.h"
#include "../port/rd_board.h"
#include "../port/rd_lane.h"
#include "../port/rd_net.h"
#include "../cuda/netgen.h"
#include "../port/rd_jobs.h"
#include "../port/lanehost.h"
#include "../port/packed.h"

static std::string file_text(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
    std::string s;
    char buf[1 << 16];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) s.append(buf, n);
    fclose(f);
    return s;
}
static void fail(const char* what, NSError* e) { fprintf(stderr, "%s: %s\n", what, e ? e.localizedDescription.UTF8String : "failed"); exit(1); }

struct Gpu {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLLibrary> lib;
    std::string source;
    size_t taken = 0;
    id<MTLBuffer> buffer(size_t bytes, bool ours = true) {  // ours: the host looks at it too
        bytes = std::max<size_t>(bytes, 16);
        id<MTLBuffer> b = bytes <= dev.maxBufferLength ? [dev newBufferWithLength:bytes options:ours ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate] : nil;
        if (!b) { fprintf(stderr, "no room for %zu bytes\n", bytes); exit(1); }
        taken += bytes;
        return b;
    }
    id<MTLBuffer> filled(const void* data, size_t bytes) { id<MTLBuffer> b = buffer(bytes); memcpy(b.contents, data, bytes); return b; }
    void compile(const std::string& defines) {
        const std::string dir = std::string(__FILE__).substr(0, std::string(__FILE__).rfind('/')) + "/../bin/metal/";
        std::string src = "#include <metal_stdlib>\nusing namespace metal;\n" + defines;
        src += "#define CLZ64(x) ((int)clz((u64)(x)))\n";
        for (const char* f : {"prelude.h", "chess.h", "rd_board.h", "rd_lane.h", "rd_jobs.h", "round.h", "net.h", "kernels.metal"}) {
            std::string t = file_text(dir + f);
            for (size_t at; (at = t.find("#pragma once")) != std::string::npos;) t.replace(at, 12, "            ");
            src += "#line 1 \"" + std::string(f) + "\"\n" + t;
        }
        source = src;
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.languageVersion = (MTLLanguageVersion)((4 << 16) + 1);  // pointers without a named address space
        NSError* e = nil;
        lib = [dev newLibraryWithSource:@(src.c_str()) options:o error:&e];
        if (!lib) fail("Metal compiler", e);
        if (getenv("RD_WARN") && e) fprintf(stderr, "%s\n", e.localizedDescription.UTF8String);
    }
    id<MTLComputePipelineState> kernel(const char* name) {
        NSError* e = nil;
        MTLComputePipelineDescriptor* d = [MTLComputePipelineDescriptor new];
        d.computeFunction = [lib newFunctionWithName:@(name)];
        d.label = @(name);
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&e];
        if (!p) fail(name, e);
        if (p.threadExecutionWidth != 32) { fprintf(stderr, "%s: groups of %lu threads, not 32\n", name, (unsigned long)p.threadExecutionWidth); exit(1); }
        return p;
    }
};

// The net in the order metal/net.h wants it. Rows and biases as cuda/net_fast.h has them.
struct GpuNet {
    id<MTLBuffer> ft, bias, out_w, w1, tail, info;
    int h1, skip, shift, w1_bits = getenv("RD_W1") ? atoi(getenv("RD_W1")) : 8;
    bool linear;
    struct Info { int out_b[8], scale[8]; u8 side[2][104], count[40], block[8][64]; };
    std::vector<int> order;  // the pair of neurons (one and its partner 768 further) at each place
    int neuron(int r, int lane, int w, int h) const { return order[(r * 32 + lane) * 8 + (w & 3) * 2 + h] + (w >= 4 ? rn::HALF : 0); }
    // Pairs by the largest sum of rows seen in either: the smallest last, where metal/net.h has 10 bits for a sum and not 11.
    void sort_pairs(const ng::HostNet& s) {
        std::vector<int> most(rn::HALF, 0), sum(rn::H);
        const u64 state = rng_s;
        for (const Pos& p : make_positions(400))
            for (int q = 0; q < 2; q++) {
                const u64 opp = p.col[q ^ 1];
                const int faced = 3 * POPC((p.bb[1] | p.bb[2]) & opp) + 5 * POPC(p.bb[3] & opp) + 9 * POPC(p.bb[4] & opp), k = CTZ(p.bb[5] & p.col[q]) ^ (q ? 56 : 0);
                const int block = s.lay.block[s.lay.side[(p.bb[4] & opp) ? 1 : 0][std::min(faced, 103)] + s.lay.count[POPC(p.col[0] | p.col[1])]][k];
                std::fill(sum.begin(), sum.end(), 0);
                for (int kind = 0; kind < 6; kind++) for (int c = 0; c < 2; c++) for (u64 b = p.bb[kind] & p.col[c]; b; b &= b - 1) {
                    const int8_t* row = &s.rows8[((size_t)block * 768 + (c == q ? 0 : 384) + kind * 64 + (CTZ(b) ^ (q ? 56 : 0) ^ ((k & 7) >= 4 ? 7 : 0))) * rn::H];
                    for (int j = 0; j < rn::H; j++) sum[j] += row[j];
                }
                for (int j = 0; j < rn::H; j++) most[j % rn::HALF] = std::max(most[j % rn::HALF], std::abs(sum[j]));
            }
        rng_s = state;
        for (int j = 0; j < rn::HALF; j++) order.push_back(j);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return most[a] > most[b]; });
        std::sort(order.begin(), order.begin() + rn::HALF / 3 * 2); std::sort(order.begin() + rn::HALF / 3 * 2, order.end());
        if (getenv("RD_WARN")) { int w = 0, n = 0; for (int j = 0; j < rn::HALF; j++) (j < 512 ? w : n) = std::max(j < 512 ? w : n, most[order[j]]); printf("largest sums: %d, and %d of the 256 smallest pairs\n", w, n); }
    }
    GpuNet(Gpu& g, ng::HostNet& s) {
        if (s.wide) { fprintf(stderr, "only nets with 8-bit rows\n"); exit(1); }
        skip = s.skip_from; shift = s.shift;
        h1 = 16;  // a first small layer of 16 was filled up to 32 with neurons that never fire
        for (size_t b = 0; b < rn::OUT; b++)
            for (size_t i = 16 * rn::H; i < 32 * (size_t)rn::H; i++) if (s.w1[b * 32 * rn::H + i]) h1 = 32;
        sort_pairs(s);
        const size_t rows = (size_t)s.lay.blocks * 768;
        ft = g.buffer(rows * rn::H);
        for (size_t f = 0; f < rows; f++) {
            const int8_t* row = &s.rows8[f * rn::H];
            int8_t* to = (int8_t*)ft.contents + f * rn::H;
            for (int r = 0; r < 3; r++)
                for (int t = 0; t < 32; t++)
                    for (int w = 0; w < 8; w++)
                        for (int h = 0; h < 2; h++) to[(r * 32 + t) * 16 + (w / 2) * 4 + (w & 1) + 2 * h] = row[neuron(r, t, w, h)];
        }
        auto wide = [&](const int16_t* src, std::vector<int16_t>& out) {
            for (int r = 0; r < 3; r++) for (int half = 0; half < 2; half++) for (int t = 0; t < 32; t++) for (int w = 0; w < 4; w++) for (int h = 0; h < 2; h++)
                out.push_back(src[neuron(r, t, w + 4 * half, h)]);
        };
        std::vector<int16_t> b, o, w;
        wide(s.ft_b.data(), b);
        linear = false;
        for (int i = 0; i < rn::OUT * 2; i++) {
            long sum = 0;
            for (int k = 0; k < rn::H; k++) sum += std::abs((int)s.out_w[i * rn::H + k]);
            linear |= sum != 0;
            if (sum * 65025 >= 1ll << 31) { fprintf(stderr, "output weights too large for 32-bit sums\n"); exit(1); }
            wide(&s.out_w[i * rn::H], o);
        }
        for (int k = 0; k < rn::OUT; k++) for (int j = 0; j < rn::H; j++) for (int i = 0; i < h1; i++)
            w.push_back(s.w1[(size_t)(k * rn::H1 + i) * rn::H + j / rn::HALF * rn::HALF + order[j % rn::HALF]]);
        std::vector<float> t;
        for (int k = 0; k < rn::OUT; k++) {
            const float* from = &s.tail[(size_t)k * rn::TAIL];
            t.insert(t.end(), from, from + h1);
            t.insert(t.end(), from + rn::H1, from + rn::H1 + h1 * rn::H2);
            t.insert(t.end(), from + rn::H1 + rn::H1 * rn::H2, from + rn::TAIL);
        }
        Info n = {};
        for (int k = 0; k < rn::OUT; k++) { n.out_b[k] = s.out_b[k]; n.scale[k] = (int)std::lround(-std::log2(s.out_scale[k])); }
        memcpy(n.side, s.lay.side, sizeof n.side); memcpy(n.count, s.lay.count, sizeof n.count); memcpy(n.block, s.lay.block, sizeof n.block);
        bias = g.filled(b.data(), b.size() * 2); out_w = g.filled(o.data(), o.size() * 2); w1 = g.filled(w.data(), w.size() * 2);
        std::vector<int8_t> narrow(w.begin(), w.end());
        if (w1_bits == 8) w1 = g.filled(narrow.data(), narrow.size());
        tail = g.filled(t.data(), t.size() * 4); info = g.filled(&n, sizeof n);
    }
};

struct StepArgs { u32 count; int budget, allow, keep, jobs, snap; };
constexpr int HOT_BYTES = ((int)sizeof(rg::Frame) / 16 + 4) * 16;
enum { C_REQ, C_SERVE, C_DONE, C_SPLIT, C_ARGS, C_COUNT = 8 };
// The lanes on the GPU: takes jobs, returns results, two command buffers ahead of the host (as cuda/rdsearch.cu's Device).
struct Device {
    static const int AHEAD = 2;
    Gpu& gpu;
    GpuNet& net;
    Cfg g;
    int count, budget = 2, rounds = 8, keep = 0;
    double target = 0.03;  // seconds a command buffer should take; 0: `rounds` stays as it is
    const int ticks = getenv("RD_DEFS") && strstr(getenv("RD_DEFS"), "RG_TICKS") ? 1 : 0;  // one more group, the clock
    int acc_bytes = 0, head_bytes = 0, sizeof_team = 0;
    id<MTLComputePipelineState> tables_p, start_p, empty_p, step_p, prepare_p, snap_p, net_p;
    id<MTLBuffer> lanes, tables, acc, heads, hot, ctr, list, values, marks, done, snap, cfg, slots, filter, params;
    id<MTLBuffer> jobs[AHEAD + 1];
    id<MTLCommandBuffer> running[AHEAD];
    int rounds_of[AHEAD] = {};
    u32 seen = 0, split_seen = 0, queued = 0, waited = 0;
    bool gaps = true, profile = false;
    FILE* trace = nullptr;  // --trace FILE
    std::vector<double> profile_s[3];  // starts, steps, net: seconds of each launch
    size_t laps[3] = {0, 0, 0};
    double t_launch = 0, t_wait = 0, t_fetch = 0, card_idle = 0, card_busy = 0, longest = 0, last_end = 0;
    unsigned long long served = 0, launched = 0;

    static std::string defines(const Cfg& g, const GpuNet& n, const char* trial = getenv("RD_DEFS")) {
        char s[600];
        snprintf(s, sizeof s, "#define P_TT %d\n#define P_CONT %d\n#define P_CORR %d\n#define P_COUNTER %d\n#define P_CAPTURE %d\n#define P_THREAT %d\n#define P_TT8 %d\n"
                 "#define NET_H1 %d\n#define NET_SKIP %d\n#define NET_SHIFT %d\n#define NET_LINEAR %d\n#define NET_W1_BITS %d\n",
                 g.tt_bits, g.cont_bits, g.corr_bits, g.counter, g.capture, g.threat, g.tt8, n.h1, n.skip, n.shift, (int)n.linear, n.w1_bits);
        std::string all = s;
        const auto four = [](u64 a, u64 b, u64 c, u64 d) { return "ulong4(" + std::to_string(a) + "ul," + std::to_string(b) + "ul," + std::to_string(c) + "ul," + std::to_string(d) + "ul),"; };
        all += "#define RG_TABLES 1\nconstant ulong4 RG_LINES[64] = {";
        for (int k = 0; k < 64; k++) all += four(diag_mask(k), anti_mask(k), file_line(k) & ~BIT(k), rank_line(k) & ~BIT(k));
        all += "};\nconstant ulong4 RG_RAYS[64] = {";
        for (int k = 0; k < 64; k++) {
            const u64 above = ~((BIT(k) << 1) - 1) & (k == 63 ? 0 : ~0ull);
            all += four(diag_mask(k) & above, anti_mask(k) & above, file_line(k) & above, rank_line(k) & above);
        }
        all += "};\nconstant ulong4 RG_LEAPS[64] = {";
        for (int k = 0; k < 64; k++) all += four(knight_att(BIT(k)), king_att(BIT(k)), pawn_att(BIT(k), 0), pawn_att(BIT(k), 1));
        all += "};\nconstant ulong RG_ZOBS[] = {";
        for (u32 k = 0; k < 800; k++) all += std::to_string(zob(k)) + "ul,";
        all += "};\n";
        if (const char* more = trial) {  // "A=1 B": for trials
            std::string w = more;
            for (size_t at = 0; at < w.size();) {
                size_t end = std::min(w.find(' ', at), w.size());
                std::string d = w.substr(at, end - at);
                if (d.find('=') != std::string::npos) d[d.find('=')] = ' ';
                all += "#define " + d + "\n";
                at = end + 1;
            }
        }
        return all;
    }
    Device(Gpu& gpu, GpuNet& net, const Cfg& c, int count) : gpu(gpu), net(net), g(c), count(count) {
        if (!g.singular || !g.probcut || g.lazy || g.qcap || g.see) { fprintf(stderr, "only the engine's own search\n"); exit(2); }
        gpu.compile(defines(g, net));
        tables_p = gpu.kernel("tables_k"); start_p = gpu.kernel("start_k"); empty_p = gpu.kernel("empty_k"); step_p = gpu.kernel("step_k");
        prepare_p = gpu.kernel("prepare_k"); snap_p = gpu.kernel("snap_k"); net_p = gpu.kernel("net_k");
        id<MTLBuffer> sizes = gpu.buffer(64);
        id<MTLComputePipelineState> sizes_p = gpu.kernel("sizes_k");
        now([&](id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:sizes_p];
            [e setBuffer:sizes offset:0 atIndex:0];
            [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        });
        const u32* z = (const u32*)sizes.contents;
        if (z[0] != sizeof(Lane) || z[1] != sizeof(CfgBase) || z[2] != sizeof(Job) || z[3] != sizeof(Done) || z[6] != HOT_BYTES || z[8] != sizeof(GpuNet::Info) || z[9] != sizeof(Params)) {
            fprintf(stderr, "sizes differ from Metal's: Lane %zu %u, Cfg %zu %u, Job %zu %u, Done %zu %u, hot %d %u, net %zu %u, params %zu %u\n", sizeof(Lane), z[0],
                    sizeof(CfgBase), z[1], sizeof(Job), z[2], sizeof(Done), z[3], HOT_BYTES, z[6], sizeof(GpuNet::Info), z[8], sizeof(Params), z[9]);
            exit(1);
        }
        head_bytes = z[4]; acc_bytes = z[7]; sizeof_team = z[5];
        const size_t n = (size_t)(count + 31) / 32 * 32;
        const size_t a_lane = sizeof(Lane) + (size_t)g.words * 2 + acc_bytes + head_bytes + HOT_BYTES + 4 + 2 * sizeof(Done) + (AHEAD + 1) * sizeof(Job);
        printf("bytes a lane: %zu (search %zu, tables %u, accumulators %d); %d lanes, %.2f GB; step: %zu bytes of group memory, up to %lu threads a group; net: %lu\n", a_lane, sizeof(Lane), g.words * 2,
               acc_bytes, count, a_lane * n / 1e9, (size_t)sizeof_team, (unsigned long)step_p.maxTotalThreadsPerThreadgroup, (unsigned long)net_p.maxTotalThreadsPerThreadgroup);
        if (a_lane * n > 10e9) { fprintf(stderr, "more than 10 GB\n"); exit(1); }
        lanes = gpu.buffer(n * sizeof(Lane)); tables = gpu.buffer(n * g.words * 2, false); acc = gpu.buffer(n * acc_bytes, false);
        heads = gpu.buffer(n * head_bytes); hot = gpu.buffer(n * HOT_BYTES); ctr = gpu.buffer(C_COUNT * 4); list = gpu.buffer(n * 4); values = gpu.buffer(n * 4); marks = gpu.buffer(256);
        memset(marks.contents, 0, 256);
        done = gpu.buffer(2 * (size_t)count * sizeof(Done)); snap = gpu.buffer(AHEAD * C_COUNT * 4);
        for (auto& j : jobs) j = gpu.buffer((size_t)count * sizeof(Job));
        memset(heads.contents, 0xff, n * head_bytes);
        now([&](id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:empty_p];
            [e setBuffer:hot offset:0 atIndex:0];
            [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        });
        auto cycles = build_cycles(g.cycles.mul_a, g.cycles.mul_b);
        auto bits = cycle_filter(cycles);
        slots = gpu.filled(cycles.data(), cycles.size() * sizeof(Cycle)); filter = gpu.filled(bits.data(), bits.size() * 4);
        Params p = {};
        set_params(p, TP_DEFAULT);
        params = gpu.filled(&p, sizeof p);
        CfgBase b = g;
        b.cycles.slot = (const Cycle*)slots.gpuAddress; b.cycles.filter = (const u32*)filter.gpuAddress; b.par = (const Params*)params.gpuAddress;
        cfg = gpu.filled(&b, sizeof b);
    }
    template <class F>
    void now(F&& f) {
        id<MTLCommandBuffer> c = [gpu.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        f(e);
        [e endEncoding];
        [c commit];
        [c waitUntilCompleted];
        if (c.status != MTLCommandBufferStatusCompleted) fail("GPU", c.error);
    }
    Job* next_jobs() { return (Job*)jobs[queued % (AHEAD + 1)].contents; }
    void run(const std::vector<Job>& next, std::vector<Done>& out) {
        if (!next.empty()) memcpy((void*)next_jobs(), next.data(), next.size() * sizeof(Job));
        run((int)next.size(), out);
    }
    void step_call(id<MTLComputeCommandEncoder> e, const StepArgs& a) {
        [e setComputePipelineState:step_p];
        [e setBuffer:lanes offset:0 atIndex:0]; [e setBuffer:tables offset:0 atIndex:1]; [e setBuffer:cfg offset:0 atIndex:2];
        [e setBytes:&a length:sizeof a atIndex:3];
        [e setBuffer:ctr offset:0 atIndex:4]; [e setBuffer:list offset:0 atIndex:5]; [e setBuffer:done offset:0 atIndex:6]; [e setBuffer:hot offset:0 atIndex:7]; [e setBuffer:values offset:0 atIndex:8]; [e setBuffer:marks offset:0 atIndex:9];
        [e setThreadgroupMemoryLength:(NSUInteger)(sizeof_team + 15) / 16 * 16 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake((count + 31) / 32 + ticks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    void prepare_call(id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:prepare_p];
        [e setBuffer:ctr offset:0 atIndex:0];
        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    void net_call(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, id<MTLBuffer> ft, id<MTLBuffer> out, id<MTLBuffer> scores) {
        [e setComputePipelineState:p];
        [e setBuffer:lanes offset:0 atIndex:0]; [e setBuffer:tables offset:0 atIndex:1]; [e setBuffer:cfg offset:0 atIndex:2]; [e setBuffer:list offset:0 atIndex:5];
        [e setBuffer:acc offset:0 atIndex:6]; [e setBuffer:heads offset:0 atIndex:7]; [e setBuffer:ft offset:0 atIndex:8]; [e setBuffer:net.bias offset:0 atIndex:9];
        [e setBuffer:net.out_w offset:0 atIndex:10]; [e setBuffer:net.w1 offset:0 atIndex:11]; [e setBuffer:net.tail offset:0 atIndex:12]; [e setBuffer:net.info offset:0 atIndex:13]; [e setBuffer:values offset:0 atIndex:16];
        if (out) { [e setBuffer:out offset:0 atIndex:14]; [e setBuffer:scores offset:0 atIndex:15]; }
        [e setThreadgroupMemoryLength:192 * 4 + 768 * 2 atIndex:0];
        [e dispatchThreadgroupsWithIndirectBuffer:ctr indirectBufferOffset:C_ARGS * 4 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    // --log SECONDS: the nodes so far, searches under way counted as they stand, every so often (to see what else runs beside)
    double log_every = 0, log_next = 0;
    unsigned long long log_done = 0;
    RawClock::time_point log_from;
    void log(const std::vector<Done>& out) {
        for (const Done& d : out) log_done += d.r.nodes;
        if (!queued) return;
        if (!log_next) { log_from = RawClock::now(); log_next = 1e-9; }
        const double t = seconds_since(log_from);
        if (t < log_next) return;
        log_next += log_every;
        unsigned long long sum = log_done;
        const int* h = (const int*)hot.contents;
        const int words = HOT_BYTES / 16;
        for (int i = 0; i < count; i++) sum += (u32)h[(size_t)(i / 32) * (words * 32) * 4 + ((words - 1) * 32 + i % 32) * 4 + 3];
        printf("LOG %.3f %llu\n", std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(), sum);
        fflush(stdout);
    }
    void run(int n, std::vector<Done>& out) {
        @autoreleasepool {
            auto t = RawClock::now();
            auto lap = [&](double& sum) { const auto now = RawClock::now(); sum += std::chrono::duration<double>(now - t).count(); t = now; };
            id<MTLCommandBuffer> c = [gpu.queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
            id<MTLBuffer> job = jobs[queued % (AHEAD + 1)];
            StepArgs a = {(u32)count, budget, ALLOW_ALL, keep, n, (int)(queued % AHEAD)};
            if (n) {
                [e setComputePipelineState:tables_p];
                [e setBuffer:job offset:0 atIndex:0]; [e setBytes:&a length:sizeof a atIndex:1]; [e setBuffer:tables offset:0 atIndex:2]; [e setBuffer:cfg offset:0 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];  // other memory than the next
                [e setComputePipelineState:start_p];
                [e setBuffer:job offset:0 atIndex:0]; [e setBuffer:lanes offset:0 atIndex:1]; [e setBuffer:hot offset:0 atIndex:2];
                [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [e useResource:slots usage:MTLResourceUsageRead]; [e useResource:filter usage:MTLResourceUsageRead]; [e useResource:params usage:MTLResourceUsageRead];
            // With --profile 1 every kernel has a command buffer of its own, whose times the GPU gives.
            auto cut = [&](int k) {
                if (!profile) return;
                [e endEncoding];
                const size_t at = laps[k]++;
                std::vector<double>* const to = &profile_s[k];
                to->resize(at + 1);
                [c addCompletedHandler:^(id<MTLCommandBuffer> b) { (*to)[at] = b.GPUEndTime - b.GPUStartTime; }];
                [c commit];
                c = [gpu.queue commandBuffer];
                e = [c computeCommandEncoder];
                [e useResource:slots usage:MTLResourceUsageRead]; [e useResource:filter usage:MTLResourceUsageRead]; [e useResource:params usage:MTLResourceUsageRead];
            };
            cut(0);
            for (int r = 0; r < rounds; r++) {
                step_call(e, a); cut(1);
                prepare_call(e);
                net_call(e, net_p, net.ft, nil, nil); cut(2);
            }
            [e setComputePipelineState:snap_p];
            [e setBuffer:ctr offset:0 atIndex:0]; [e setBuffer:snap offset:0 atIndex:1]; [e setBytes:&a length:sizeof a atIndex:2];
            [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [e endEncoding];
            [c commit];
            if (trace) {  // the requests this launch has served, for port/netcount.cpp: rounds must be 1
                [c waitUntilCompleted];
                static u32 launch = 0;
                const u32 n = ((const u32*)ctr.contents)[C_SERVE], *l = (const u32*)list.contents;
                for (u32 i = 0; i < n; i++) {
                    const int ply = (int)(l[i] >> 24);
                    const Lane& L = ((const Lane*)lanes.contents)[l[i] & 0xffffff];
                    const BPos &p = L.P[ply], &b = L.P[std::max(ply - 1, 0)];
                    const u32 id = l[i] & 0xffffff;
                    const int* h = (const int*)hot.contents + ((size_t)(id / 32) * (HOT_BYTES / 16 * 32) + id % 32) * 4;
                    const u64 mode = (u32)h[4 * 32 * 4 + 3] & 255, phase = (u32)h[(HOT_BYTES / 16 - 1) * 32 * 4 + 1];  // of the open node; its phase says what the value is for
                    const u64 r[12] = {(u64)l[i] << 32 | launch, p.q0, p.q1, p.q2, p.blk, p.key, b.q0, b.q1, b.q2, b.blk, b.key, (u64)L.D | mode << 8 | phase << 16};
                    fwrite(r, sizeof r, 1, trace);
                }
                launch++;
            }
            running[queued % AHEAD] = c;
            rounds_of[queued % AHEAD] = rounds;
            queued++;
            out.clear();
            lap(t_launch);
            if (queued - waited < (u32)AHEAD) return;
            finish_one();
            lap(t_wait);
            const u32* s = (const u32*)snap.contents + (waited - 1) % AHEAD * C_COUNT;
            served += s[C_SPLIT] - split_seen;
            split_seen = s[C_SPLIT];
            for (const u32 finished = s[C_DONE]; seen != finished; seen++) out.push_back(result(seen));
            lap(t_fetch);
            if (log_every) log(out);
        }
    }
    const Done& result(u32 i) const { return ((const Done*)done.contents)[i % (2 * (u32)count)]; }
    void finish_one() {
        id<MTLCommandBuffer> c = running[waited % AHEAD];
        [c waitUntilCompleted];
        if (c.status != MTLCommandBufferStatusCompleted) fail("GPU", c.error);
        const double took = c.GPUEndTime - c.GPUStartTime;
        if (last_end) card_idle += std::max(0.0, c.GPUStartTime - last_end);
        last_end = c.GPUEndTime;
        card_busy += took;
        longest = std::max(longest, took);
        const int r = rounds_of[waited % AHEAD];
        launched += r;
        running[waited % AHEAD] = nil;
        waited++;
        if (target) rounds = std::min(std::max((int)(target / took * r + 0.5), std::max(1, r / 2)), std::min(r * 2, 64));
    }
    // The net kernel alone, on the requests of one real step, again and again in turn over the variants (lists of defines): what its
    // time goes to. Nothing it writes is read. Rows folded are rows of zeros, so that the inputs of the layers stay as many.
    void net_test(const std::vector<std::string>& variants, double ms) {
        while (waited != queued) finish_one();
        StepArgs a = {(u32)count, budget, ALLOW_ALL, keep, 0, 0};
        now([&](id<MTLComputeCommandEncoder> e) {
            [e useResource:slots usage:MTLResourceUsageRead]; [e useResource:filter usage:MTLResourceUsageRead]; [e useResource:params usage:MTLResourceUsageRead];
            step_call(e, a);
            prepare_call(e);
        });
        const int n = (int)((const u32*)ctr.contents)[C_SERVE];
        id<MTLBuffer> sorted = list, plain = list;
        if (getenv("RD_SORT")) {  // would requests side by side for the same king blocks share rows? 1 White's block, 2 Black's, 3 both
            const int by = atoi(getenv("RD_SORT"));
            sorted = gpu.filled(list.contents, (size_t)n * 4);
            u32* l = (u32*)sorted.contents;
            const auto* info = (const GpuNet::Info*)net.info.contents;
            auto block = [&](u32 r, int q) {
                const BPos& p = ((const Lane*)lanes.contents)[r & 0xffffff].P[r >> 24];
                const int f = 3 * POPC((knights(p) | bishops(p)) & side_of(p, q ^ 1)) + 5 * POPC(rooks(p) & side_of(p, q ^ 1)) + 9 * POPC(queens(p) & side_of(p, q ^ 1));
                return (int)info->block[info->side[(queens(p) & side_of(p, q ^ 1)) ? 1 : 0][std::min(f, 103)] + info->count[POPC(occ_of(p))]][king_of(p, q) ^ (q ? 56 : 0)];
            };
            std::vector<int> bins(64);
            for (int i = 0; i < n; i++) for (int q = 0; q < 2; q++) bins[block(l[i], q)]++;
            std::sort(bins.rbegin(), bins.rend());
            printf("sides in the 1, 2, 4, 8, 16 commonest blocks of %d:", 2 * n);
            for (int k = 0, sum = 0; k < 16; k++) { sum += bins[k]; if (!((k + 1) & k)) printf(" %d", sum); }
            printf("\n");
            std::stable_sort(l, l + n, [&](u32 a, u32 b) { return by == 3 ? std::make_pair(block(a, 0), block(a, 1)) < std::make_pair(block(b, 0), block(b, 1)) : block(a, by - 1) < block(b, by - 1); });
        }
        id<MTLBuffer> out = gpu.buffer(acc.length, false), scores = gpu.buffer(n * 4), zeros = gpu.buffer(128 * rn::H);
        memset(zeros.contents, 0, zeros.length);
        std::vector<id<MTLComputePipelineState>> p;
        for (const auto& v : variants) { gpu.compile(defines(g, net, ("NET_TEST=1 " + v).c_str())); p.push_back(gpu.kernel("net_k")); }
        std::vector<std::vector<double>> t(variants.size());
        std::vector<long> sum(variants.size());
        std::vector<double> mean(variants.size());
        int times = 4;
        for (int round = 0; round < 9; round++)
            for (size_t k = 0; k < p.size(); k++) {
                id<MTLCommandBuffer> c = [gpu.queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                list = variants[k].find("SORTED") != std::string::npos ? sorted : plain;
                for (int i = 0; i < times; i++) net_call(e, p[k], variants[k].find("NT_ROWS") != std::string::npos ? zeros : net.ft, out, scores);
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
                if (c.status != MTLCommandBufferStatusCompleted) fail("GPU", c.error);
                const double took = c.GPUEndTime - c.GPUStartTime;
                if (!round) { if (!k) times = std::max(1, (int)(times * ms / 1e3 / took)); continue; }
                t[k].push_back(took / times);
                sum[k] = 0;
                mean[k] = 0;
                for (int i = 0; i < n; i++) mean[k] += (double)((const int*)scores.contents)[i] / n;
                for (int i = 0; i < n; i++) sum[k] = sum[k] * 31 + ((const int*)scores.contents)[i];
            }
        list = plain;
        printf("NET ALONE %d requests of %d games\n", n, count);
        for (size_t k = 0; k < p.size(); k++) {
            std::sort(t[k].begin(), t[k].end());
            printf("  %-60s %6.2f M evaluations/s (best %.2f)  scores %08x, mean %.2f\n", variants[k].c_str(), n / t[k][t[k].size() / 2] / 1e6, n / t[k][0] / 1e6, (u32)sum[k], mean[k]);
        }
    }
    unsigned long long open_nodes() {  // of the searches still going, and of those finished but not returned
        while (waited != queued) finish_one();
        unsigned long long sum = 0;
        const Lane* l = (const Lane*)lanes.contents;
        const int* h = (const int*)hot.contents;
        const int words = HOT_BYTES / 16;
        for (int i = 0; i < count; i++) if (l[i].state == 1) sum += (u32)h[(size_t)(i / 32) * (words * 32) * 4 + ((words - 1) * 32 + i % 32) * 4 + 3];
        const u32 finished = ((const u32*)ctr.contents)[C_DONE];
        for (u32 i = seen; i != finished; i++) sum += result(i).r.nodes;
        return sum;
    }
};

#include "../cuda/rdgames.h"

// write: the results found here go into this file instead, for other tables than the engine's to be compared elsewhere (--write-ref)
static int compare(Device& dev, std::vector<Ref> refs, const std::string& write, const TuneRefHead& head) {
    std::vector<Job> jobs;
    std::vector<int> owner(dev.count, -1);
    size_t next = 0, finished = 0;
    int same = 0, shown = 0, over = 0;
    auto give = [&](int lane) {
        if (next >= refs.size()) return;
        Job j = {};
        j.root = refs[next].root; j.count = 1; j.lane = lane;
        owner[lane] = (int)next++;
        jobs.push_back(j);
    };
    for (int l = 0; l < dev.count; l++) give(l);
    const auto begin = RawClock::now();
    unsigned long long total = 0;
    std::vector<Done> done;
    while (finished < refs.size()) {
        dev.run(jobs, done);
        jobs.clear();
        for (const Done& d : done) {
            if (!write.empty()) refs[owner[d.lane]].want = d.r;
            const Result& w = refs[owner[d.lane]].want;
            const bool ok = d.r.move == w.move && d.r.score == w.score && d.r.nodes == w.nodes && d.r.depth == w.depth;
            same += ok;
            over += d.overflow == 1 || d.overflow == 2;
            if (!ok && shown++ < 5)
                printf("DIFF %d: engine %04x score %d depth %d nodes %u, here %04x score %d depth %d nodes %u overflow %u\n", owner[d.lane],
                       w.move, w.score, w.depth, w.nodes, d.r.move, d.r.score, d.r.depth, d.r.nodes, d.overflow);
            total += d.r.nodes;
            finished++;
            give(d.lane);
        }
        if (seconds_since(begin) > 120) { printf("STOPPED after 120 s with %zu of %zu searches done\n", finished, refs.size()); return 1; }
    }
    if (!write.empty()) {
        FILE* f = fopen(write.c_str(), "wb");
        fwrite(&head, sizeof head, 1, f); fwrite(TP_DEFAULT, sizeof TP_DEFAULT, 1, f); fwrite(refs.data(), sizeof(Ref), refs.size(), f);
        fclose(f);
        printf("written: %zu searches, %llu nodes, %d overflows\n", refs.size(), total, over);
        return 0;
    }
    printf("IDENTICAL %d of %zu searches (move, score, depth, nodes); %llu nodes in %.2fs, %d overflows, longest command buffer %.0f ms\n", same, refs.size(), total,
           seconds_since(begin), over, 1e3 * dev.longest);
    return same != (int)refs.size();
}

int main(int argc, char** argv) {
    @autoreleasepool {
        int lanes = 1024, depth = 40, budget = 2, rounds = 4, games = 0, threads = 1, profile = 0;
        u32 nodes = 1000;
        double seconds = 0, target = 30, warm = 0, log_every = 0;
        std::string net_path, ref_path, starts_path, games_path, resume_path, trace, write_ref;
        std::vector<std::string> nettest;  // --nettest "DEFINES" for each variant: metal/net.h
        Player player;
        Cfg& g = player.g;
        for (int i = 1; i < argc; i++) {
            const std::string a = argv[i];
            if (a.find('=') != std::string::npos) { if (!player.set(a)) { fprintf(stderr, "bad option %s\n", a.c_str()); return 2; } continue; }
            if (i + 1 >= argc) return 2;
            const std::string v = argv[++i];
            if (a == "--net") net_path = v; else if (a == "--ref") ref_path = v; else if (a == "--starts") starts_path = v; else if (a == "--dump") games_path = v;
            else if (a == "--resume") resume_path = v; else if (a == "--games") games = std::stoi(v); else if (a == "--lanes") lanes = std::stoi(v);
            else if (a == "--nodes") nodes = std::stoul(v); else if (a == "--budget") budget = std::stoi(v); else if (a == "--rounds") rounds = std::stoi(v);
            else if (a == "--log") log_every = std::stod(v); else if (a == "--trace") trace = v; else if (a == "--write-ref") write_ref = v; else if (a == "--warm") warm = std::stod(v); else if (a == "--nettest") nettest.push_back(v); else if (a == "--profile") profile = std::stoi(v); else if (a == "--ms") target = std::stod(v);  // milliseconds a command buffer; 0: always --rounds
            else if (a == "--threads") threads = std::stoi(v); else if (a == "--seconds") seconds = std::stod(v); else if (a == "--depth") depth = std::stoi(v);
            else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        }
        std::vector<Ref> refs;
        TuneRefHead h = {};
        if (!ref_path.empty()) {
            FILE* f = fopen(ref_path.c_str(), "rb");
            if (!f || fread(&h, sizeof h, 1, f) != 1 || memcmp(h.magic, "RDREFS2", 8)) { fprintf(stderr, "no reference file of this version\n"); return 1; }
            std::vector<int> values((size_t)h.sets * TP_COUNT);
            if (fread(values.data(), sizeof(int), values.size(), f) != values.size()) return 1;
            if (h.sets != 1 || memcmp(values.data(), TP_DEFAULT, sizeof TP_DEFAULT)) { fprintf(stderr, "this program knows only the default constants\n"); return 1; }
            refs.resize(h.n);
            if (fread(refs.data(), sizeof(Ref), h.n, f) != (size_t)h.n) return 1;
            fclose(f);
            nodes = h.nodes; depth = h.depth;
            if (player.text.empty()) g.tt_bits = 14, g.cont_bits = -1, g.corr_bits = 14;  // the engine with Hash=1
            lanes = std::min(lanes, h.n);
        }
        g.node_limit = player.nodes ? player.nodes : nodes; g.max_depth = depth;
        cfg_layout(g);
        Gpu gpu;
        const size_t colon = net_path.rfind(':');
        ng::HostNet host(net_path.substr(0, colon), colon == std::string::npos ? "a+skip" : net_path.substr(colon + 1));  // the engine's layout today
        GpuNet net(gpu, host);
        Device dev(gpu, net, g, lanes);
        dev.budget = budget; dev.rounds = rounds; dev.keep = player.keep; dev.target = profile ? 0 : target / 1e3; dev.profile = profile; dev.log_every = log_every; if (!trace.empty()) { dev.trace = fopen(trace.c_str(), "wb"); dev.rounds = 1; dev.target = 0; } for (auto& t : dev.profile_s) t.reserve(profile ? 1 << 22 : 0);
        if (!refs.empty()) return compare(dev, refs, write_ref, h);
        const int rc = play_games(dev, starts_path, games_path, games, seconds, g.node_limit, resume_path, threads, warm);
        if (getenv("RD_DEFS") && strstr(getenv("RD_DEFS"), "RG_TICKS")) {  // where a group of the step spends its time, by a clock that another group is (short runs, few games)
            static const char* name[28] = {"pass", "rootorder", "evalwait", "evaled", "probcut", "gen", "list quiets", "captures", "return", "ret", "after", "rootafter", "rootend", "root", "rootnext", "-", "score filter", "score", "next", "move", "futile", "go", "reduce", "enter", "body", "knights", "store", "load"};
            const u32* t = (const u32*)dev.marks.contents + 2;
            double sum = 0;
            for (int k = 0; k < 28; k++) sum += t[k];
            for (int k = 0; k < 28; k++) printf("  %-12s %5.1f%%\n", name[k], 100 * t[k] / sum);
        }
        printf("GPU busy %.1f%% of the time between its buffers, longest buffer %.0f ms, rounds a buffer at the end %d, %.2f GB\n",
               100 * dev.card_busy / (dev.card_busy + dev.card_idle), 1e3 * dev.longest, dev.rounds, gpu.taken / 1e9);
        if (profile) {  // the work of the n-th launch is the same in every run: launches 200 to 599 can be compared
            const auto sum = [&](int k, size_t from, size_t to) { double t = 0; for (size_t i = from; i < std::min(to, dev.profile_s[k].size()); i++) t += dev.profile_s[k][i]; return t; };
            printf("GPU seconds: starts %.2f, steps %.2f, net %.2f; %.2f M evaluations/s in the net; launches 200 to 599: step %.4f ms, net %.4f ms\n", sum(0, 0, 1u << 31), sum(1, 0, 1u << 31), sum(2, 0, 1u << 31),
                   dev.served / sum(2, 0, 1u << 31) / 1e6, sum(1, 200, 600) / 0.4, sum(2, 200, 600) / 0.4);
        }
        if (!nettest.empty()) dev.net_test(nettest, 25);
        return rc;
    }
}
