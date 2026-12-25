// The data generator's games against the CPU port of Rustduck's search (rd_search.h).
//   datacheck replay GAMES.rdg [N] [EVERY]      plays N games of the file, each EVERY-th from the first, again from (seed, game, nodes)
//   datacheck play OUT.rdg SEED GAMES NODES     plays with Rustduck's full tables, for a comparison with its `datagen`
#include <memory>
#include "../chess.h"
#include "rd_board.h"
#include "rd_lane.h"
#include "rd_net.h"
#include "rd_search.h"
#include "../positions.h"
#include "../rustduck_cpu.h"
#include "../search.h"
#include "../selfplay.h"
#include "datagen.h"

static std::string fen_text(const rg::BPos& p) {
    std::string s;
    for (int r = 7; r >= 0; r--) {
        int gap = 0;
        for (int f = 0; f < 8; f++) {
            const int k = rg::kind_at(p, r * 8 + f);
            if (k < 0) { gap++; continue; }
            if (gap) s += char('0' + gap), gap = 0;
            s += (rg::colour_at(p, r * 8 + f) ? "pnbrqk" : "PNBRQK")[k];
        }
        if (gap) s += char('0' + gap);
        if (r) s += '/';
    }
    s += p.stm ? " b " : " w ";
    std::string c;
    for (int b = 0; b < 4; b++) if (p.castle >> b & 1) c += "KQkq"[b];
    return s + (c.empty() ? "-" : c) + " " + (p.ep < 64 ? std::string{char('a' + p.ep % 8), char('1' + p.ep / 8)} : "-") + " " + std::to_string(p.hm) + " 1";
}
static u32 rg_move(u32 m) {  // rd_search's move as rd_board packs it
    return m;
}
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const std::string mode = argv[1];
    const char* set = getenv("RD_BRIDGE");
    const std::string bridge = set ? set : std::string(__FILE__).substr(0, std::string(__FILE__).rfind('/')) + "/../bin/librustduck_bridge.dylib";
    rd::Prim prim(bridge.c_str()), prim2(bridge.c_str());
    const int depth = 64;
    auto finish = [&](dg::DataGame& g, rd::Search& main, rd::Search& probe, u32 nodes) {
        u32 want;
        while (g.wants(nodes, want)) {
            const std::vector<u64> before(g.keys.begin(), g.keys.end());
            auto r = (g.probing ? probe : main).go(fen_text(g.pos).c_str(), want, depth, {}, before, g.count, 7);
            g.answer(rg_move(r.move), r.score);
        }
    };
    if (mode == "play") {
        const u64 seed = std::stoull(argv[3]);
        const u32 games = std::stoul(argv[4]), nodes = std::stoul(argv[5]);
        rd::Options full, small;
        small.tt_bits = 14;  // the engine's 1 MB probe table
        auto main = std::make_unique<rd::Search>(prim, full), probe = std::make_unique<rd::Search>(prim2, small);
        dg::GameWriter w;
        w.f = fopen(argv[2], "wb");
        dg::FileHead h = {{'R', 'D', 'G', 'A', 'M', 'E', 'S', '1'}, seed, 0, nodes, 8, 2048, 18, (u32)-1, 14, {0, 0, 0, 0}};
        fwrite(&h, sizeof h, 1, w.f);
        for (u32 i = 0; i < games; i++) { dg::DataGame g(seed, i, 8); finish(g, *main, *probe, nodes); w.add(g); }
        w.flush();
        fclose(w.f);
        return 0;
    }
    dg::FileHead h;
    long good;
    const int limit = argc > 3 ? std::stoi(argv[3]) : 1 << 30;
    const int every = argc > 4 ? std::stoi(argv[4]) : 1;  // games are filed as they end: the first of a file are short
    int games = 0, bad = 0, met = 0;
    unsigned long long searches = 0;
    std::unique_ptr<rd::Search> s;
    const bool ok = dg::read_games(argv[2], h, good, [&](const dg::Stored& there) {
        if (games >= limit || met++ % every) return;
        if (!s) {
            if (h.soft || h.tt8) { fprintf(stderr, "this port knows neither the node rules nor the small table\n"); exit(2); }
            rd::Options o;
            o.tt_bits = h.tt_bits; o.cont_bits = (int)h.cont_bits; o.corr_bits = h.corr_bits;
            s = std::make_unique<rd::Search>(prim, o);
        }
        dg::DataGame g(h.seed, there.index, (int)h.rand_plies);
        finish(g, *s, *s, h.nodes);
        games++;
        searches += g.scores.size();
        if (g.moves != there.moves || g.scores != there.scores || g.result != there.result || g.end != there.end || g.opening != there.opening) {
            size_t i = 0;
            while (i < g.moves.size() && i < there.moves.size() && g.moves[i] == there.moves[i]) i++;
            if (bad++ < 5) printf("DIFF game %u: %zu and %zu plies, same moves up to ply %zu, ends %d %d\n", there.index, g.moves.size(), there.moves.size(), i, g.end, there.end);
        }
    });
    printf("replayed %d games with %llu searches after the openings: %d identical (every move, score and result)\n", games, searches, games - bad);
    return !ok || bad || !games;
}
