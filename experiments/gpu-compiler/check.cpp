// The recursive form against the state machine made from the same rules, one game at a time on a CPU: move, score, depth and nodes; and either
// against known results (--ref FILE, as made by ../gpu-search/port/enginerefs.cpp), or written as such a file (--write FILE, from the positions of --ref).
//   check NET --ref FILE [--extreme SEED] [--n N] [--nodes L] [--write FILE] [--count FILE] [--hand 1] [--only I] tt=9 cont=0 corr=10 ...
#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include "../gpu-search/chess.h"
#include "../gpu-search/port/rd_board.h"
#include "../gpu-search/port/rd_lane.h"
#include "../gpu-search/port/rd_net.h"
#include "../gpu-search/port/packed.h"
#include "plainnet.h"
#include "../gpu-search/port/tune_sets.h"
static int net_value(const rg::BPos& p);
static unsigned long long asked, went[256][256];
#define GEN_NET(p) net_value(p)
#include "rt.h"
#include "rules_sm.h"
#define GEN_RULES "rules_sm.h"
static int was_; static FILE* traced;
#define GEN_COUNT if (phase != was_) { went[was_][phase]++; was_ = phase; if (traced) fputc(phase, traced); }
#include "step.h"
#include "rules_cpu.h"
static std::unique_ptr<ng::HostNet> host;
static int net_value(const rg::BPos& p) { asked++; return plain_net(*host, p); }
int main(int argc, char** argv) {
    using namespace rg;
    std::string ref, out, count, trace;
    int n = 1 << 30, only = -1, extreme = 0; bool hand = false; u32 nodes = 0;
    Cfg g = {};
    g.tt_bits = 14; g.cont_bits = -1; g.corr_bits = 14; g.counter = g.capture = g.threat = g.singular = g.probcut = 1; g.eval_bits = 11;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i]; const size_t eq = a.find('=');
        if (a == "--ref") ref = argv[++i]; else if (a == "--write") out = argv[++i]; else if (a == "--trace") trace = argv[++i]; else if (a == "--count") count = argv[++i];
        else if (a == "--hand") hand = atoi(argv[++i]); else if (a == "--extreme") extreme = atoi(argv[++i]); else if (a == "--only") only = atoi(argv[++i]); else if (a == "--n") n = atoi(argv[++i]); else if (a == "--nodes") nodes = atoi(argv[++i]);
        else { const std::string k = a.substr(0, eq); const int v = std::stoi(a.substr(eq + 1));
            if (k == "tt") g.tt_bits = v; else if (k == "tt8") g.tt8 = v; else if (k == "cont") g.cont_bits = v; else if (k == "corr") g.corr_bits = v; else if (k == "eval") g.eval_bits = v; else return 2; }
    }
    host = std::make_unique<ng::HostNet>(argv[1], "a+skip");
    FILE* f = fopen(ref.c_str(), "rb");
    TuneRefHead h;
    if (!f || fread(&h, sizeof h, 1, f) != 1 || memcmp(h.magic, "RDREFS2", 8)) { fprintf(stderr, "no reference file\n"); return 1; }
    fseek(f, 0, SEEK_END); const long ints = (ftell(f) - (long)sizeof h - (long)h.n * (long)sizeof(Ref)) / 4; fseek(f, sizeof h, SEEK_SET);
    std::vector<int> values; for (int s = 0; s < h.sets; s++) values.insert(values.end(), TP_DEFAULT, TP_DEFAULT + TP_COUNT);
    if (fread(values.data(), 4, ints, f) != (size_t)ints || (h.sets > 1 && ints != h.sets * TP_COUNT)) return 1;
    std::vector<Ref> refs(h.n); if (fread(refs.data(), sizeof(Ref), h.n, f) != (size_t)h.n) return 1;
    fclose(f);
    if (nodes) h.nodes = nodes;
    n = std::min(n, h.n); refs.resize(n); h.n = n;
    if (extreme) {  // instead of the file's: sets with every constant at one end of the range a tune may use, or at its start. The two forms are compared with each other only
        h.sets = 64; values.assign(h.sets * TP_COUNT, 0); u64 r = (u64)extreme * 0x9E3779B97F4A7C15ull;
        for (int s = 0; s < h.sets; s++) for (int k = 0; k < TP_COUNT; k++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; const int w = r >> 33 & 7; values[s * TP_COUNT + k] = w < 3 ? TUNE[k].low : w < 6 ? TUNE[k].high : TUNE[k].start; }
        for (int i = 0; i < h.n; i++) refs[i].set = i % h.sets;
    }
    {  // the futility bound stands in 16 bits: the largest evaluation and the widest margin a tune may ask for have to fit (depth 8 is FutilityMaxDepth)
        const int margin = TUNE[TP_FUT].high * 8 / 2, most = CORR_BOUND + margin + margin * std::max(TUNE[TP_FULLPCT].high, -TUNE[TP_FULLPCT].low) / 100;
        if (most > 32767) { fprintf(stderr, "a futility bound of %d would not fit\n", most); return 1; }
        printf("largest futility bound of a tune: %d\n", most);
    }
    Params par; set_params(par, h.sets > 1 ? values.data() : TP_DEFAULT);
    par.limit = h.nodes; par.soft = 0; par.rule = 0; g.par = &par; g.node_limit = h.nodes; g.max_depth = h.depth;
    cfg_layout(g);
    auto cycles = build_cycles(g.cycles.mul_a, g.cycles.mul_b); g.cycles.slot = cycles.data();
    auto filter = cycle_filter(cycles); g.cycles.filter = filter.data();
    std::vector<Slot> block((g.words + 7) / 8);
    auto L = std::make_unique<Lane>();
    static const char* names[] = GEN_NAMES;
    if (!trace.empty()) { traced = fopen(trace.c_str(), "wb"); for (const char* x : names) fprintf(traced, "%s ", x); fputc('\n', traced); }
    int both = 0, known = 0, over = 0, deepest = 0; unsigned long long total = 0; double t_cpu = 0, t_sm = 0;
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    printf("frame %zu bytes (hand-written %zu), at hand %zu (%zu), lane %zu\n", sizeof(GenFrame), sizeof(Frame), sizeof(Regs), sizeof(Frame), sizeof(Lane));
    for (int i = 0; i < n; i++) {
        if (h.sets > 1) { set_params(par, values.data() + refs[i].set * TP_COUNT); par.limit = h.nodes; par.soft = 0; par.rule = 0; }
        if (only >= 0 && i != only) { both++; known++; continue; }
        if (hand) {  // instead of the file's results: the hand-written state machine of ../gpu-search with the same tables
            memset(block.data(), 0, block.size() * 16);
            lane_start(L.get(), refs[i].root, nullptr, 0);
            while (lane_step(L.get(), g, block.data(), (short*)block.data(), 1 << 20) != 1)
                if (L->rq) { const BPos& q = L->P[L->rq_ply]; eval_store((EvalPair*)((short*)block.data() + g.o_eval), g.eval_mask, q.key, net_value(q)); L->rq = 0; }
            refs[i].want = L->res;
        }
        Result r[2];
        for (int form = 0; form < 2; form++) {
            memset(block.data(), 0, block.size() * 16);
            lane_start(L.get(), refs[i].root, nullptr, 0);
            Slot* tt = block.data(); short* w = (short*)block.data();
            const double t = now();
            if (form == 0) {
                BPos cur = L->P[0]; u8 ply = 0; short base = 0, tbase = 0; int fp = 0; u32 nodes = 0; bool stop = false;
                Rt<Cfg> X = {L.get(), g, tt, w, &par, cur, ply, base, tbase, fp, nodes, stop};
                rules_cpu::Recursive<Cfg> R = {X};
                R.root(0, L->F[0].n, L->F[0].known);
                X.finish(); t_cpu += now() - t;
            } else {
                Kept k; k.phase = begin(k.v, L->F[0].n, L->F[0].known); k.cur = L->P[0]; k.fp = 0; k.ret = 0; k.nodes = 0; was_ = k.phase;
                while (gen_step(L.get(), k, g, tt, w, 1 << 20) != 1)
                    if (L->rq) { const BPos& q = L->P[L->rq_ply]; eval_store((EvalPair*)(w + g.o_eval), g.eval_mask, q.key, net_value(q)); L->rq = 0; }
                t_sm += now() - t;
            }
            r[form] = L->res; over += L->overflow == 1 || L->overflow == 2; deepest = std::max(deepest, L->max_fp);
        }
        auto eq = [](const Result& a, const Result& b) { return a.move == b.move && a.score == b.score && a.depth == b.depth && a.nodes == b.nodes; };
        const bool same = eq(r[0], r[1]), right = extreme || eq(r[0], refs[i].want);
        if ((!same && i - both < 3) || (out.empty() && !right && i - known < 3)) for (int k = 0; k < 3; k++) { const Result& x = k < 2 ? r[k] : refs[i].want; printf("  %d %s: %04x score %d depth %d nodes %u\n", i, k == 0 ? "recursive" : k == 1 ? "machine" : "known", x.move, x.score, x.depth, x.nodes); }
        both += same; known += right; total += r[0].nodes; refs[i].want = r[0];
    }
    printf("recursive and machine the same: %d of %d; recursive and known results: %d of %d; %llu nodes, %.2f evaluations a node, overflows %d, deepest frame %d\n", both, n, known, n, total, asked / 2.0 / total, over, deepest);
    printf("nodes a second, net included: recursive %.0f, machine %.0f\n", total / t_cpu, total / t_sm);
    if (!out.empty()) { f = fopen(out.c_str(), "wb"); fwrite(&h, sizeof h, 1, f); fwrite(TP_DEFAULT, 4, TP_COUNT, f); fwrite(refs.data(), sizeof(Ref), n, f); fclose(f); }
    if (!count.empty()) {
        static const char* name[] = GEN_NAMES; const int m = sizeof name / sizeof *name;
        f = fopen(count.c_str(), "w"); fprintf(f, "{\"nodes\": %llu, \"went\": [", total); bool first = true;
        for (int a = 0; a < m; a++) for (int b = 0; b < m; b++) if (went[a][b]) { fprintf(f, "%s[\"S_%s\", \"S_%s\", %llu]", first ? "" : ", ", name[a], name[b], went[a][b]); first = false; }
        fprintf(f, "]}\n"); fclose(f);
    }
    return both != n;
}
