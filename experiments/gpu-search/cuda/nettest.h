// Is the net kernel held up by memory traffic? (build with -DRG_SMALL -DNF_TEST, run with --nettest 1; cuda/pack-nettest)
// A real batch of evaluation requests is taken out of a running search, with every accumulator as it stands then, and
// the net kernel answers that same batch again and again: it reads the accumulators in one place and writes the new ones to
// another, so that nothing changes from launch to launch.
//
// Folding: the number of a feature row, or of a game's accumulators, is cut to its lowest bits, so that the kernel does the same
// work on fewer addresses. So that it also computes the same numbers, the rows and the accumulators of the test are
// copies that repeat every 64 rows and every 16 games: folding then changes where a value lies, never the value, and all
// variants must return the same scores (checked). "real" is the kernel on the true net and the true accumulators.
#pragma once
#include <time.h>

struct NtReq { nf::Planes p; u32 id; int stm, ply, pad; };
constexpr u32 NT_ROWS = 64, NT_GAMES = 16;

__global__ void nt_record_k(const Lane* lanes, const u32* ctr, const u32* list, NtReq* out) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ctr[C_SERVE]) return;
    const Lane* L = lanes + list[i];
    const BPos p = L->P[L->rq_ply];
    NtReq r;
    r.p.q0 = p.q0; r.p.q1 = p.q1; r.p.q2 = p.q2; r.p.blk = p.blk;
    r.id = list[i]; r.stm = p.stm; r.ply = L->rq_ply; r.pad = 0;
    out[i] = r;
}
__global__ void nt_games_k(const int4* from, const u32* pool, int4* to, u32 games) {  // game g gets the accumulators of pool[g % 16]
    const u32 t = blockIdx.x * blockDim.x + threadIdx.x, g = t / 256;
    if (g >= games) return;
    for (u32 i = t % 256; i < NF_STRIDE; i += 256) to[(size_t)g * NF_STRIDE + i] = from[(size_t)pool[g % NT_GAMES] * NF_STRIDE + i];
}
template <bool COUNT>
__global__ void nt_net_k(const NtReq* reqs, u32 n, nf::Net net, int4* acc, nf::Head* heads, u32 game_mask, int* out) {
    __shared__ u32 share[NF_WARPS][768];
    const u32 t = blockIdx.x * blockDim.x + threadIdx.x, i = t / 32, lane = t % 32;
    if (i >= n) return;
    const int4* at = (const int4*)(reqs + i);
    const int4 a = at[0], b = at[1], c = at[2];
    nf::Planes p;
    p.q0 = (u64)(u32)a.y << 32 | (u32)a.x; p.q1 = (u64)(u32)a.w << 32 | (u32)a.z;
    p.q2 = (u64)(u32)b.y << 32 | (u32)b.x; p.blk = (u64)(u32)b.w << 32 | (u32)b.z;
    const u32 id = (u32)c.x;
    const int v = nf::evaluate<COUNT>(net, p, c.y, c.z, acc + (size_t)(id & game_mask) * NF_STRIDE, heads + id, share[threadIdx.x / 32], lane);
    if (!lane) out[i] = v;
}
// What the card can deliver when nothing else is asked of it: rows of 1,536 bytes, a warp a row as in the net kernel, eight
// on their way at once, at random places or one after another.
__global__ void nt_read_k(const int4* p, u32 rows, u32 each, u32 seed, bool random, int* out) {
    const u32 t = blockIdx.x * blockDim.x + threadIdx.x, warp = t / 32, lane = t % 32;
    int sum = 0;
    for (u32 k = 0; k < each; k += 8) {
        #pragma unroll
        for (u32 j = 0; j < 8; j++) {
            const u32 n = warp * each + k + j, h = (n ^ seed) * 0x9E3779B1u, f = random ? (u32)(((u64)(h ^ h >> 15) * rows) >> 32) : n % rows;
            const int4* row = p + (size_t)f * 96 + lane;
            const int4 x = __ldg(row), y = __ldg(row + 32), z = __ldg(row + 64);
            sum += x.x ^ x.y ^ x.z ^ x.w ^ y.x ^ y.y ^ y.z ^ y.w ^ z.x ^ z.y ^ z.z ^ z.w;
        }
    }
    if (sum == 0x12345678) out[0] = sum;  // so that the compiler keeps the loads
}
__global__ void nt_copy_k(const int4* from, int4* to, u32 rows, u32 each) {  // half read, half written
    const u32 t = blockIdx.x * blockDim.x + threadIdx.x, warp = t / 32, lane = t % 32;
    for (u32 k = 0; k < each; k++) {
        const size_t f = (size_t)((warp * each + k) % rows) * 96 + lane;
        const int4 x = from[f], y = from[f + 32], z = from[f + 64];
        to[f] = x; to[f + 32] = y; to[f + 64] = z;
    }
}
static double nt_epoch() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
// CLOCK_MONOTONIC, and with it steady_clock, can run fast under WSL (2% seen on 24 December); the raw clock was right.
static double nt_now() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
template <class F>  // launches f until SECONDS have passed, in groups of about 40 ms; seconds a launch
static double nt_time(double seconds, F&& f) {
    gpu_sync();
    f(); gpu_sync();
    double t = nt_now();
    for (int k = 0; k < 4; k++) f();
    gpu_sync();
    const int group = std::max(1, (int)(0.04 / std::max((nt_now() - t) / 4, 1e-6)));
    long n = 0;
    t = nt_now();
    do { for (int k = 0; k < group; k++) f(); gpu_sync(); n += group; } while ((nt_now() - t) < seconds);
    return (nt_now() - t) / n;
}

static int net_test(Device& dev, const rn::HostNet& host, double seconds) {
    // the search's next step, up to where the net would run
    const StepCfg fixed = dev.step_cfg();
    LAUNCH_BY(STEP_BLOCK, step_k, dev.count, dev.lanes, (u32)dev.count, dev.tables, fixed, dev.ctr, dev.list, dev.done, dev.budget, ALLOW_ALL, dev.hot);
    LAUNCH(prepare_k, 1, dev.ctr);
    gpu_sync();
    u32 c[C_COUNT];
    gpu_down(c, dev.ctr, sizeof c);
    const u32 n = c[C_SERVE], games = (u32)dev.count;
    if (n < 1000) { fprintf(stderr, "only %u requests\n", n); return 1; }
    NtReq* reqs = (NtReq*)gpu_alloc((size_t)n * sizeof(NtReq));
    LAUNCH(nt_record_k, n, dev.lanes, dev.ctr, dev.list, reqs);
    std::vector<NtReq> mine(n);
    gpu_sync();
    gpu_down(mine.data(), reqs, n * sizeof(NtReq));
    std::vector<nf::Head> heads(games);
    gpu_down(heads.data(), dev.heads, games * sizeof(nf::Head));
    // sixteen games whose places are all filled
    std::vector<u32> pool;
    for (u32 g = 0; g < games && pool.size() < NT_GAMES; g++) {
        bool full = true;
        for (int q = 0; q < 2; q++) for (int s = 0; s < NF_SLOTS; s++) full &= heads[g].ctx[q][s] != ~0u;
        if (full) pool.push_back(g);
    }
    if (pool.size() < NT_GAMES) { fprintf(stderr, "too few games with all accumulators in use\n"); return 1; }
    u32* dpool = (u32*)gpu_alloc(NT_GAMES * 4);
    gpu_up(dpool, pool.data(), NT_GAMES * 4);
    const size_t acc_bytes = (size_t)games * NF_STRIDE * 16;
    int4 *same = (int4*)gpu_alloc(acc_bytes), *out_acc = (int4*)gpu_alloc(acc_bytes);
    LAUNCH(nt_games_k, games * 256, (const int4*)dev.acc, dpool, same, games);
    // whole Heads apart from the ones read, as the kernel knows the place by a distance
    char* raw = (char*)gpu_alloc((size_t)(games + 1) * sizeof(nf::Head));
    const size_t apart = (size_t)raw % sizeof(nf::Head), wanted = (size_t)dev.heads % sizeof(nf::Head);
    nf::Head* out_heads = (nf::Head*)(raw + (wanted + sizeof(nf::Head) - apart) % sizeof(nf::Head));
    // the net with rows that repeat: 64 true rows, taken from all over one block
    const size_t rows = (size_t)rn::BLOCKS * 768;
    const u32 full_mask = 0xffff;
    if (rows > full_mask + 1) { fprintf(stderr, "more rows than the mask holds\n"); return 1; }
    std::vector<int4> few(NT_ROWS * 96), all(rows * 96);
    for (u32 k = 0; k < NT_ROWS; k++) gpu_down(&few[k * 96], dev.net.ft + (size_t)((mine[0].id % rn::BLOCKS) * 768 + 9 + k * 11) * 96, 1536);
    for (size_t f = 0; f < rows; f++) memcpy(&all[f * 96], &few[f % NT_ROWS * 96], 1536);
    int4* ft = (int4*)gpu_alloc(rows * 1536);
    gpu_up(ft, all.data(), rows * 1536);
    unsigned long long* sums = (unsigned long long*)gpu_alloc(3 * 8);
    int* out = (int*)gpu_alloc((size_t)n * 4);

    struct Variant { const char* name; bool real; u32 rows, games; double s[2] = {0, 0}; int runs = 0; std::vector<int> scores; double sums[3]; };
    std::vector<Variant> v;
    const u32 most = 0x10000;
    v.push_back({"real net, nothing folded", true, most, 0});
    v.push_back({"nothing folded", false, most, 0});
    for (u32 m : {64u, 512u, 1024u, 2048u, 4096u, 16384u}) v.push_back({"rows folded", false, m, 0});
    for (u32 g : {16u, 64u, 256u, 1024u, 4096u}) if (g < games) v.push_back({"accumulators folded", false, most, g});
    v.push_back({"both folded", false, 64, 16});
    v.push_back({"both folded", false, 512, 16});
    v.push_back({"both folded", false, 2048, 64});
    v.push_back({"both folded", false, 16384, 1024});
    const u32 blocks = (n + NF_WARPS - 1) / NF_WARPS;
    auto launch = [&](const Variant& x, bool count) {
        nf::Net net = dev.net;
        if (!x.real) net.ft = ft;
        int4* in = x.real ? (int4*)dev.acc : same;
        net.row_mask = x.rows - 1; net.sums = sums;
        net.acc_out = out_acc - in; net.head_out = out_heads - dev.heads;
        const u32 mask = x.games ? x.games - 1 : ~0u;
        if (count) nt_net_k<true><<<blocks, NF_WARPS * 32>>>(reqs, n, net, in, dev.heads, mask, out);
        else nt_net_k<false><<<blocks, NF_WARPS * 32>>>(reqs, n, net, in, dev.heads, mask, out);
    };
    for (Variant& x : v) {
        cudaMemset(sums, 0, 24);
        launch(x, true);
        gpu_sync();
        unsigned long long k[3];
        gpu_down(k, sums, 24);
        for (int i = 0; i < 3; i++) x.sums[i] = (double)k[i] / n;
        x.scores.resize(n);
        gpu_down(x.scores.data(), out, (size_t)n * 4);
    }
    int wrong = 0, folded_wrong = 0;
    const u32 looked = std::min(n, 2000u);
    for (u32 i = 0; i < looked; i++) {  // the true net's scores against the plain net on the CPU
        const nf::Planes& p = mine[i].p;
        uint64_t pieces[2][6];
        for (int k = 0; k < 6; k++) {
            const u64 is = ((k + 1) & 1 ? p.q0 : ~p.q0) & ((k + 1) & 2 ? p.q1 : ~p.q1) & ((k + 1) & 4 ? p.q2 : ~p.q2);
            pieces[0][k] = is & ~p.blk; pieces[1][k] = is & p.blk;
        }
        wrong += rn::evaluate(host.net, pieces, mine[i].stm) != v[0].scores[i];
    }
    for (size_t k = 2; k < v.size(); k++) folded_wrong += v[k].scores != v[1].scores;
    printf("NETTEST %u requests of %u games; true net against the CPU: %u of %u scores equal; folded variants with other scores than the unfolded one: %d of %zu\n", n, games, looked - wrong, looked, folded_wrong, v.size() - 2);
    if (wrong || folded_wrong) printf("NETTEST NOT VALID: the variants do not do the same work\n");

    // the card's own figures
    const size_t big = std::min(acc_bytes, (size_t)4 << 30);
    const u32 big_rows = (u32)(big / 1536), warps = 8192, each = 64;
    const double unit = (double)warps * each * 1536 / 1e9;
    struct Speed { const char* name; double gb[2]; };
    std::vector<Speed> card = {{"read, one after another, large", {}}, {"read, random rows, large", {}}, {"read, random rows of the net's 75 MB", {}}, {"read, random rows of 1.5 MB", {}}, {"copy, read + written", {}}, {"cudaMemcpy on the card, read + written", {}}};
    auto speed = [&](int round) {
        u32 seed = 1;
        const double t = seconds / 2;
        auto read = [&](const int4* p, u32 r, bool random) { return unit / nt_time(t, [&] { nt_read_k<<<warps / 4, 128>>>(p, r, each, seed += 0x10001, random, out); }); };
        printf("AT %.2f card's own speeds\n", nt_epoch());
        card[0].gb[round] = read(same, big_rows, false);
        card[1].gb[round] = read(same, big_rows, true);
        card[2].gb[round] = read(ft, (u32)rows, true);
        card[3].gb[round] = read(ft, 1024, true);
        card[4].gb[round] = 2 * unit / nt_time(t, [&] { nt_copy_k<<<warps / 4, 128>>>(same, out_acc, big_rows, each); });
        card[5].gb[round] = 2 * big / 1e9 / nt_time(t, [&] { cudaMemcpyAsync(out_acc, same, big, cudaMemcpyDeviceToDevice); });
        printf("AT %.2f end\n", nt_epoch());
    };
    const int cycles = 2;
    speed(0);
    for (int c = 0; c < 2 * cycles; c++)
        for (size_t k = 0; k < v.size(); k++) {
            const size_t at = c & 1 ? v.size() - 1 - k : k;
            Variant& x = v[at];
            printf("AT %.2f %zu\n", nt_epoch(), at);
            const double s = nt_time(seconds, [&] { launch(x, false); });
            x.s[0] += s; x.s[1] += s * s; x.runs++;
        }
    printf("AT %.2f end\n", nt_epoch());
    speed(1);
    printf("\nWhat the card delivers (GB/s, two rounds)\n");
    for (const Speed& s : card) printf("  %-40s %7.0f %7.0f\n", s.name, s.gb[0], s.gb[1]);
    printf("\nBytes an evaluation moves, by count\n");
    const Variant* two[2] = {&v[0], &v[1]};
    double far_bytes[2], row_bytes[2];
    for (int k = 0; k < 2; k++) {
        const double* s = two[k]->sums;
        const double refresh = s[1] ? s[1] : 0;  // rows of sides without a usable accumulator
        const double row = (s[0] + s[1]) * 1536, read = 2 * 3072, written = 2 * 3072, w1 = s[2] * 64, fixed_w = 2 * 3072, head = 432 + 48, head_w = 80;
        row_bytes[k] = row; far_bytes[k] = row + read + written + head + head_w;
        printf("  %-26s rows %.2f x 1,536 = %.0f (%.2f of them for full refreshes); accumulators read %.0f, written %.0f; first layer's weights %.1f x 64 = %.0f; output weights %.0f; descriptions %.0f read, %.0f written; all %.0f; without the %d KB of layer weights, which fit any cache here: %.0f\n",
               two[k]->name, s[0] + s[1], row, refresh, read, written, s[2], w1, fixed_w, head, head_w, row + read + written + w1 + fixed_w + head + head_w, 835, far_bytes[k]);
    }
    printf("\n%-26s %9s %8s %12s %10s %8s %8s   %s\n", "variant", "rows in", "games in", "M evals/s", "+-%", "ns each", "speed", "GB/s asked for, without layer weights");
    for (size_t k = 0; k < v.size(); k++) {
        const Variant& x = v[k];
        const double m = x.s[0] / x.runs, sd = std::sqrt(std::max(x.s[1] / x.runs - m * m, 0.0) * x.runs / (x.runs - 1)), base = v[1].s[0] / v[1].runs;
        char a[32], b[32];
        snprintf(a, sizeof a, "%.1f MB", std::min((double)x.rows, (double)rows) * 1536 / 1e6);
        snprintf(b, sizeof b, "%.1f MB", (x.games ? x.games : games) * (double)NF_STRIDE * 16 / 1e6);
        printf("%-26s %9s %8s %12.2f %10.2f %8.1f %7.2fx   %.0f\n", x.name, a, b, n / m / 1e6, 100 * sd / m, 1e9 * m / n, base / m, n / m * far_bytes[x.real ? 0 : 1] / 1e9);
    }
    const double asked = n / (v[1].s[0] / v[1].runs) * far_bytes[1] / 1e9, can = (card[1].gb[0] + card[1].gb[1] + card[4].gb[0] + card[4].gb[1]) / 4, gain = v[1].s[0] / v[v.size() - 4].s[0];
    printf("\nREADING (rule fixed before any run): unfolded the net asks for %.0f GB/s, %.0f%% of what random reads and copies reach on average (%.0f); with both folded to the smallest size it is %.2fx as fast: ", asked, 100 * asked / can, can, gain);
    if (asked >= 0.7 * can && gain >= 1.5) printf("limited by memory bandwidth.\n");
    else if (gain >= 1.5) printf("limited by waiting for far memory (latency), not by its bandwidth.\n");
    else if (gain >= 1.15) printf("held up by far memory in part; mostly something else.\n");
    else printf("not limited by far memory: arithmetic or the caches themselves.\n");
    printf("The bandwidth share counts every byte asked for, though caches answer some of them: it is an upper bound for the traffic to far memory.\n");
    fflush(stdout);
    return wrong || folded_wrong;
}
