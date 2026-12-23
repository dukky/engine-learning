// Net-only rates at one width (NETW): the ceiling each side has before any search cost.
//   cpu: our NEON update + output on 1 and 2 threads, over the legal moves of random positions
//   gpu: eval_k alone on a full batch of update+output requests, a thread or a SIMD group per request
//   rustduck (--bridge, any width build): Rustduck's own make + evaluate + undo on the same moves
// usage: netbench [--seconds S] [--lanes N] [--cpu] [--gpu] [--bridge path]
#include <memory>
#include <thread>
#include "common.h"
#include "rustduck_cpu.h"
#include "search.h"

struct Item { Pos pos; std::vector<u16> moves; };

static std::vector<Item> make_items(int count) {
    std::vector<Item> v;
    u64 s = 88172645463325252ull;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    while ((int)v.size() < count) {
        Pos p; pos_from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", p);
        int plies = 6 + rnd() % 70;
        Item item;
        for (int i = 0; i <= plies; ++i) {
            u16 mv[256]; int n = gen_moves(p, mv, false); Pos d;
            item.moves.clear();
            for (int j = 0; j < n; j++) { make_move(p, mv[j], d); if (legal_after(d, p.stm)) item.moves.push_back(mv[j]); }
            if (item.moves.empty() || i == plies) break;
            make_move(p, item.moves[rnd() % item.moves.size()], d); p = d;
        }
        if (item.moves.empty() || p.hm >= 90) continue;
        item.pos = p;
        v.push_back(item);
    }
    return v;
}

template <class Work>
static void timed(const char* name, int threads, double seconds, Work work) {
    std::vector<std::thread> pool;
    std::vector<u64> done(threads, 0);
    std::atomic<long long> sink{0};
    double start = now_s();
    for (int t = 0; t < threads; ++t) pool.emplace_back([&, t] {
        long long sum = 0; u64 n = 0;
        while (now_s() - start < seconds) n += work(t, sum);
        done[t] = n; sink += sum;
    });
    for (auto& th : pool) th.join();
    double elapsed = now_s() - start;
    u64 total = 0; for (u64 n : done) total += n;
    printf("netbench w=%d %s x%d: %.2f M/s (check %lld)\n", NETW, name, threads, total / elapsed / 1e6,
           (long long)sink);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        double seconds = 1.0; int lanes = 4096; bool cpu = false, gpu = false; const char* bridge = nullptr;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--cpu") cpu = true;
            else if (a == "--gpu") gpu = true;
            else if (a == "--seconds" && i + 1 < argc) seconds = std::stod(argv[++i]);
            else if (a == "--lanes" && i + 1 < argc) lanes = (std::stoi(argv[++i]) + 31) / 32 * 32;
            else if (a == "--bridge" && i + 1 < argc) bridge = argv[++i];
            else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        }
        auto items = make_items(256);
        if (bridge) {
            RustduckApi api(bridge);
            for (int threads : {1, 2}) for (bool score : {true, false}) {
                std::vector<std::unique_ptr<CpuEval>> evals;
                for (int t = 0; t < threads; ++t) evals.push_back(std::make_unique<CpuEval>(api));
                std::vector<size_t> at(threads, 0);
                timed(score ? "rustduck make+eval+undo" : "rustduck make+undo only", threads, seconds,
                      [&](int t, long long& sum) -> u64 {
                          const Item& it = items[at[t]++ % items.size()];
                          evals[t]->reset(it.pos);
                          u64 n = 0;
                          for (int r = 0; r < 64; ++r) for (u16 m : it.moves) {
                              Pos child; make_move(it.pos, m, child);
                              evals[t]->push(m, child);
                              if (score) sum += evals[t]->score();
                              evals[t]->pop(it.pos);
                              ++n;
                          }
                          return n;
                      });
            }
        }
#if NETW > 0
        auto weights = make_weights();
        const short* W = weights.data();
        if (cpu) for (int threads : {1, 2}) {
            std::vector<std::vector<short>> acc(threads, std::vector<short>(4 * NETW));
            std::vector<size_t> at(threads, 0);
            timed("cpu update+output", threads, seconds, [&](int t, long long& sum) -> u64 {
                const Item& it = items[at[t]++ % items.size()];
                short* a = acc[t].data();
                net_refresh(a, W, it.pos);
                u64 n = 0;
                for (int r = 0; r < 64; ++r) for (u16 m : it.moves) {
                    u32 lo, hi, k; move_deltas(it.pos, m, lo, hi, k);
                    acc_apply_cpu(a, a + 2 * NETW, W, lo, hi, k);
                    sum += net_dot_cpu(a + 2 * NETW, it.pos.stm ^ 1, W);
                    ++n;
                }
                return n;
            });
        }
        if (gpu) for (int eval_k : {1, 32}) {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            id<MTLCommandQueue> queue = [device newCommandQueue];
            std::string defs = "#define NETW " + std::to_string(NETW) + "\n#define SPLIT_NET 1\n#define EVAL_K " +
                               std::to_string(eval_k) + "\n";
            id<MTLLibrary> lib = build_library(device, {"chess.h", "search.h", "kernels.metal"}, defs);
            id<MTLComputePipelineState> pipe = make_pipe(device, lib, "eval_k");
            auto buffer = [&](size_t size) {
                id<MTLBuffer> b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
                if (!b) { fprintf(stderr, "Metal allocation of %zu bytes failed\n", size); exit(1); }
                return b;
            };
            id<MTLBuffer> lm = buffer((size_t)lanes * sizeof(LaneMem)), wb = buffer(weights.size() * 2),
                          ab = buffer((size_t)lanes * NET_ACC_STRIDE * 2), list = buffer((size_t)lanes * 4),
                          ctr = buffer(16);
            memcpy(wb.contents, W, weights.size() * 2);
            ((u32*)ctr.contents)[3] = lanes;
            LaneMem* L = (LaneMem*)lm.contents;
            for (int i = 0; i < lanes; ++i) {
                const Item& it = items[i % items.size()];
                u16 m = it.moves[(i / items.size()) % it.moves.size()];
                ((u32*)list.contents)[i] = i;
                move_deltas(it.pos, m, L[i].rq.lo, L[i].rq.hi, L[i].rq.n);
                // eval_k clears the type once served; type 0 then does the same work as type 3.
                L[i].rq.type = 3; L[i].rq.ply = 0; L[i].rq.stm = it.pos.stm ^ 1;
                net_refresh((short*)ab.contents + (size_t)i * NET_ACC_STRIDE, W, it.pos);
            }
            int rounds = 1; double busy = 0; u64 total = 0;
            double start = now_s();
            while (now_s() - start < seconds) @autoreleasepool {
                id<MTLCommandBuffer> command = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [command computeCommandEncoder];
                for (int r = 0; r < rounds; ++r) {
                    [e setComputePipelineState:pipe];
                    [e setBuffer:lm offset:0 atIndex:0]; [e setBuffer:ctr offset:0 atIndex:3];
                    [e setBuffer:wb offset:0 atIndex:5]; [e setBuffer:ab offset:0 atIndex:6];
                    [e setBuffer:list offset:0 atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(eval_k == 32 ? lanes : lanes / 32, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [e endEncoding];
                double t0 = now_s();
                [command commit]; [command waitUntilCompleted];
                double dt = now_s() - t0;
                if (command.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "Metal failed\n"); exit(1); }
                busy += dt; total += (u64)rounds * lanes;
                rounds = std::max(1, std::min(256, (int)(rounds * std::min(1.3, 0.012 / std::max(dt, 1e-4)) + 0.5)));
            }
            printf("netbench w=%d gpu eval_k=%d lanes=%d: %.2f M/s\n", NETW, eval_k, lanes, total / busy / 1e6);
        }
#endif
    }
    return 0;
}
