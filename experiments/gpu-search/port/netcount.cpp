// Counts what the net kernel of a card would fetch and write, over the evaluations a real run asked for, under different rules for
// which accumulators are kept. Reads the requests from rdsearch_metal --trace FILE (a pipe will do), all rules side by side.
//   c++ -std=c++17 -O3 port/netcount.cpp -o bin/netcount;  netcount TRACE LAYOUT SKIP(requests a game not counted)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>
#include "rd_net.h"
#include "../cuda/netgen.h"
typedef uint64_t u64;
typedef uint32_t u32;
struct P4 { u64 q0, q1, q2, blk; };
struct Req { u32 launch, id; P4 p; u64 key; P4 before; u64 before_key, depth; };
static ng::Layout lay;
static int pop(u64 x) { return __builtin_popcountll(x); }
static u64 occ(const P4& p) { return p.q0 | p.q1 | p.q2; }
static int rows(const P4& a, const P4& b) {
    const u64 d = (a.q0 ^ b.q0) | (a.q1 ^ b.q1) | (a.q2 ^ b.q2) | (a.blk ^ b.blk);
    return pop(d & occ(a)) + pop(d & occ(b));
}
static int context(const P4& p, int q) {
    const u64 mine = q ? p.blk : occ(p) & ~p.blk, opp = occ(p) & ~mine;
    const int faced = 3 * pop(p.q1 & ~p.q2 & opp) + 5 * pop(p.q2 & ~(p.q0 | p.q1) & opp) + 9 * pop(p.q0 & p.q2 & opp);
    int s = __builtin_ctzll(p.q1 & p.q2 & mine);
    if (q) s ^= 56;
    return lay.block[lay.side[(p.q0 & p.q2 & opp) ? 1 : 0][std::min(faced, 103)] + lay.count[pop(occ(p))]][s] | ((s & 7) >= 4 ? 256 : 0);
}
enum Keep { ALWAYS, GUESS, PARENT, PARENT1, BOTH, NEVER };
struct Rule { const char* name; Keep keep; int main, extra, far; bool keyed; };
struct Sum { u64 n = 0, rows = 0, fresh_rows = 0, fresh = 0, read = 0, write = 0, longest = 0; };
struct Slot { P4 p; int ctx = -1; };
struct Game {
    std::vector<Slot> at[2];
    int next[2] = {0, 0};
    u64 last[64] = {}, seen[64] = {};
    bool useful[64];
    Game() { std::fill(useful, useful + 64, true); }
};
static void serve(const Rule& r, Game& g, const Req& q, Sum* s) {
    const int ply = q.id >> 24 & 63, n = r.main + r.extra, count = pop(occ(q.p));
    for (auto& a : g.at) if (a.empty()) a.resize(n);
    bool again = false;
    if (ply) {
        again = g.seen[ply - 1] == q.before_key;
        if (g.last[ply - 1] == q.before_key) g.useful[ply - 1] = true;  // the guess for the next one at that ply
        g.seen[ply - 1] = q.before_key;
    }
    const bool keep_own = r.keep == ALWAYS || ((r.keep == GUESS || r.keep == BOTH) && g.useful[ply]);
    g.useful[ply] = false; g.last[ply] = q.key;
    const bool may = ply && (r.keep == PARENT1 || ((r.keep == PARENT || r.keep == BOTH) && again));
    int longest = 0;
    for (int c = 0; c < 2; c++) {
        const int ctx = context(q.p, c);
        int best = 255, slot = -1;
        for (int k = 0; k < n; k++) if (g.at[c][k].ctx == ctx) { const int d = rows(q.p, g.at[c][k].p); if (d < count && d < best) best = d, slot = k; }
        const bool fresh = slot < 0;
        P4 from = {0, 0, 0, 0};
        if (fresh) best = count; else from = g.at[c][slot].p;
        auto place = [&](bool far, int main) {
            if (!far) return main & (r.main - 1);
            if (r.keyed) return r.main + ((ctx & 255) * 5 + (ctx >> 8) * 3 + ((ctx & 255) >> 4)) % r.extra;
            g.next[c] = (g.next[c] + 1) % r.extra;
            return r.main + g.next[c];
        };
        int did = best, writes = 0;
        const int step = ply ? rows(q.before, q.p) : 99, way = ply && context(q.before, c) == ctx ? rows(from, q.before) : 255;
        const bool via = may && best > step && way + step <= best + 2;
        if (via) {
            did = way + step;
            Slot& to = g.at[c][place(way >= r.far, ply - 1)];
            to.p = q.before; to.ctx = ctx; writes++;
        }
        const bool far = best >= r.far && !via;
        if (keep_own || far) { Slot& to = g.at[c][place(far && r.extra, ply)]; to.p = q.p; to.ctx = ctx; writes++; }
        if (s) { s->rows += did; s->write += writes; s->read += !fresh; s->fresh += fresh; if (fresh) s->fresh_rows += did; }
        longest = std::max(longest, did);
    }
    if (s) { s->n++; s->longest += longest; }
}
int main(int argc, char** argv) {
    if (argc < 4 || !ng::make_layout(argv[2], lay)) return 2;
    const std::vector<Rule> rules = {
        {"every one, 4 + 2 places (today)", ALWAYS, 4, 2, 8, false}, {"every one, 4 + 8 by king block", ALWAYS, 4, 8, 6, true}, {"every one, 8 + 8", ALWAYS, 8, 8, 6, true},
        {"guess from last time, 4 + 2", GUESS, 4, 2, 8, false}, {"guess, 4 + 8 by king block", GUESS, 4, 8, 6, true}, {"guess, 8 + 8", GUESS, 8, 8, 6, true},
        {"parent at 2nd child, 4 + 2", PARENT, 4, 2, 8, false}, {"parent at 2nd child, 4 + 4 by block", PARENT, 4, 4, 6, true}, {"parent at 2nd child, 4 + 8 by block", PARENT, 4, 8, 6, true}, {"parent at 2nd child, 8 + 8", PARENT, 8, 8, 6, true},
        {"parent at 1st child, 4 + 8", PARENT1, 4, 8, 6, true}, {"guess and parent, 4 + 8", BOTH, 4, 8, 6, true}, {"guess and parent, 8 + 8", BOTH, 8, 8, 6, true}};
    const u64 skip = std::stoull(argv[3]);
    std::vector<std::vector<Game>> games(rules.size());
    std::vector<Sum> sums(rules.size());
    std::vector<u64> had;
    FILE* f = fopen(argv[1], "rb");
    Req q;
    static_assert(sizeof q == 96, "as rdsearch_metal writes it");
    u32 launch = ~0u;
    std::unordered_map<u64, u32> batch;  // positions asked for in this launch, and by whom
    u64 all = 0, twins = 0, early = 0;
    u64 plies[64] = {};
    while (f && fread(&q, sizeof q, 1, f) == 1) {
        const u32 id = q.id & 0xffffff;
        if (q.launch != launch) { launch = q.launch; batch.clear(); }
        const auto it = batch.emplace(q.key, id);
        if (id >= had.size()) { had.resize(id + 1); for (auto& g : games) g.resize(id + 1); }
        const bool counts = ++had[id] > skip;
        if (counts) { all++; twins += !it.second; plies[q.id >> 24 & 63]++; }
        for (size_t k = 0; k < rules.size(); k++) serve(rules[k], games[k][id], q, counts ? &sums[k] : nullptr);
    }
    printf("%llu evaluations of %zu games; asked for by another game in the same launch: %llu (%.4f%%)\n", (unsigned long long)all, had.size(), (unsigned long long)twins, 100.0 * twins / all);
    printf("an evaluation (both sides together)   rows  from nothing: sides, rows  sides read  written   KB: rows, read, written, all (16 bits)   all (11 bits)\n");
    for (size_t k = 0; k < rules.size(); k++) {
        const Sum& s = sums[k];
        const double n = (double)s.n, r = s.rows / n * 1.5, a = s.read / n * 3, w = s.write / n * 3;
        printf("%-38s %5.2f   %5.2f %5.2f   %5.2f  %5.2f    %5.1f %5.1f %5.1f  %5.1f   %5.1f\n", rules[k].name, s.rows / n, s.fresh / n, s.fresh_rows / n, s.read / n, s.write / n, r, a, w, r + a + w, r + (a + w) * 2 / 3);
    }
    return 0;
}
