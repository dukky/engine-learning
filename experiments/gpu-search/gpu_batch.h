// Metal dispatcher reused by the position benchmark and every self-play round.
#pragma once
#include <stdexcept>

struct StepParams { u32 slice, total, node_limit, max_depth, reset; };

struct BatchTiming {
    double longest = 0, total = 0;
    int buffers = 0, over_30ms = 0;
    u32 last_slice = 0;
};

class GpuBatch {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> lanes, input, output, weights, accum, counters;
    int max_lanes, group;
    size_t capacity;

    id<MTLBuffer> buffer(size_t size) {
        id<MTLBuffer> b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("Metal buffer allocation failed (" + std::to_string(size) + " bytes)");
        return b;
    }

public:
    BatchTiming timing;

    GpuBatch(size_t count, int requested_lanes, int group, const std::vector<short>& w)
        : group(group), capacity(count) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) throw std::runtime_error("no Metal device");
        queue = [device newCommandQueue];
        if (!queue) throw std::runtime_error("cannot create Metal command queue");
        std::string defs = "#define NETW " + std::to_string(NETW) + "\n";
        if (const char* opts = getenv("MSLDEF")) defs += opts;
        pipeline = make_pipe(device, build_library(device, {"chess.h", "search.h", "kernels.metal"}, defs), "step_k");
        if (pipeline.threadExecutionWidth != 32 || group <= 0 || group % 32 ||
            (NSUInteger)group > pipeline.maxTotalThreadsPerThreadgroup)
            throw std::runtime_error("Metal needs 32-wide SIMD and --tg a supported multiple of 32");
        max_lanes = (std::min((size_t)requested_lanes, count) + 31) / 32 * 32;
        lanes = buffer((size_t)max_lanes * sizeof(LaneMem));
        input = buffer(count * sizeof(Pos));
        output = buffer(count * sizeof(SearchResult));
        weights = buffer(w.size() * sizeof(short));
        memcpy(weights.contents, w.data(), w.size() * sizeof(short));
        accum = buffer((size_t)max_lanes * NET_ACC_STRIDE * sizeof(short));
        counters = buffer(2 * sizeof(u32));
    }

    void describe() const {
        printf("net width %d; lane state %zu bytes + %zu accumulator bytes, %d lanes = %.0f MB\n",
               NETW, sizeof(LaneMem), (size_t)NET_ACC_STRIDE * sizeof(short), max_lanes,
               (double)(lanes.length + accum.length) / 1e6);
    }

    std::vector<SearchResult> run(const std::vector<Pos>& pos, u32 nodes, int max_depth,
                                  u32 initial_slice, double target_ms) {
        if (pos.empty()) return {};
        if (pos.size() > capacity) throw std::runtime_error("Metal batch exceeds allocated capacity");
        int live_lanes = std::min(max_lanes, (int)((pos.size() + 31) / 32 * 32));
        memcpy(input.contents, pos.data(), pos.size() * sizeof(Pos));
        memset(counters.contents, 0, 2 * sizeof(u32));
        timing = {};
        u32 slice = initial_slice;
        do {
            @autoreleasepool {
                StepParams params = {slice, (u32)pos.size(), nodes, (u32)max_depth, (u32)(timing.buffers == 0)};
                id<MTLCommandBuffer> command = [queue commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
                if (!encoder) throw std::runtime_error("cannot create Metal compute encoder");
                [encoder setComputePipelineState:pipeline];
                [encoder setBuffer:lanes offset:0 atIndex:0];
                [encoder setBuffer:input offset:0 atIndex:1];
                [encoder setBuffer:output offset:0 atIndex:2];
                [encoder setBuffer:counters offset:0 atIndex:3];
                [encoder setBytes:&params length:sizeof params atIndex:4];
                [encoder setBuffer:weights offset:0 atIndex:5];
                [encoder setBuffer:accum offset:0 atIndex:6];
                [encoder dispatchThreads:MTLSizeMake(live_lanes, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
                [encoder endEncoding];
                double start = now_s();
                [command commit];
                [command waitUntilCompleted];
                double elapsed = now_s() - start;
                if (command.status != MTLCommandBufferStatusCompleted) {
                    NSString* message = command.error.localizedDescription;
                    throw std::runtime_error(message ? message.UTF8String : "Metal command did not complete");
                }
                timing.longest = std::max(timing.longest, elapsed);
                timing.total += elapsed;
                timing.buffers++;
                timing.over_30ms += elapsed > 0.030;
                timing.last_slice = slice;
                if (target_ms > 0) {
                    double factor = std::clamp((target_ms / 1e3) / std::max(elapsed, 1e-4), 0.5, 1.3);
                    slice = std::clamp((u32)(slice * factor), 1u, 4096u);
                }
            }
        } while (((const u32*)counters.contents)[1] < pos.size());
        const SearchResult* results = (const SearchResult*)output.contents;
        return {results, results + pos.size()};
    }
};
