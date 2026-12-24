// The state machine of rd_lane.h against the recursive port (rd_search.h, itself identical to Rustduck) with the
// same table sizes: move, score, depth and nodes. usage: lanecheck NET [--n N] [--nodes L] [--depth D] [--plies P]
// [--only I] [--dump FILE] [--games FILE --starts FILE] tt=9 cont=12 corr=10 counter=1 ...
#include <cstring>
#include <memory>
#include <string>
#include "../chess.h"
#include "rd_board.h"
#include "rd_lane.h"
#include "rd_net.h"
#include "rd_search.h"
#include "../positions.h"
#include "../rustduck_cpu.h"
#include "../search.h"
#include "../selfplay.h"

static rg::BPos convert(const rd::State& st, u64 key, int castle, int ep) {
    rg::BPos p = {};
    for (int s = 0; s < 64; s++)
        if (st.squares[s]) rg::place(p, (st.squares[s] - 1) / 6, (st.squares[s] - 1) % 6, s);
    p.stm = (u8)st.stm; p.hm = (u8)st.halfmove; p.key = key; p.castle = (u8)castle; p.ep = (u8)ep;
    return p;
}
// The engine to compare with: RD_BRIDGE, or the usual build of e9f66702.
static std::string bridge_path() {
    const char* set = getenv("RD_BRIDGE");
    return set ? set : std::string(__FILE__).substr(0, std::string(__FILE__).rfind('/')) + "/../bin/librustduck_bridge.dylib";
}
static std::string fen_text(const Pos& p) {
        // the position as a FEN through the packed board
        std::string fen;
        for (int r = 7; r >= 0; r--) {
            int gap = 0;
            for (int f = 0; f < 8; f++) {
                int k = piece_at(p, r * 8 + f);
                if (k == NOPIECE) { gap++; continue; }
                if (gap) fen += char('0' + gap), gap = 0;
                fen += "PNBRQKpnbrqk"[k + ((p.col[1] >> (r * 8 + f)) & 1) * 6];
            }
            if (gap) fen += char('0' + gap);
            if (r) fen += '/';
        }
        fen += p.stm ? " b " : " w ";
        std::string c;
        for (int b = 0; b < 4; b++) if (p.castle >> b & 1) c += "KQkq"[b];
        fen += (c.empty() ? "-" : c) + " " + (p.ep < 64 ? std::string{char('a' + p.ep % 8), char('1' + p.ep / 8)} : "-") + " " + std::to_string(p.hm) + " 1";
        return fen;
}
// Replays the games a lane program wrote: every move searched again by the recursive port, with the game's
// earlier positions, must give the recorded move, score, depth and nodes.
// keep as in the lane program; -1: replay with Rustduck itself, its state kept from move to move as it does.
static int replay(rd::Search& port, const char* games, const char* starts_path, u32 nodes, int keep) {
    std::unique_ptr<RustduckApi> api;
    std::unique_ptr<FullRustduck> full;
    if (keep < 0) {
        std::string bridge = bridge_path();
        api = std::make_unique<RustduckApi>(bridge.c_str());
        full = std::make_unique<FullRustduck>(*api, 16);
    }
    auto starts = read_starts(starts_path);
    FILE* f = fopen(games, "rb");
    u32 head[2];
    int game = 0, searches = 0, bad = 0;
    for (; f && fread(head, sizeof head, 1, f) == 1; game++) {
        Pos p = starts[game % starts.size()];
        std::vector<u64> keys;
        if (full) full->reset(p);
        for (u32 ply = 0; ply < head[1]; ply++, searches++) {
            SearchResult r;
            if (fread(&r, sizeof r, 1, f) != 1) return 1;
            std::string fen = fen_text(p);
            u64 key = port.api.p_set(port.api.ctx, fen.c_str());
            if (full) {
                SearchResult w = full->go(nodes, 40);
                bool ok = w.move == r.move && w.score == r.score && w.nodes == r.nodes && w.depth == r.depth;
                if (!ok && bad++ < 5) printf("DIFF game %d ply %u %s: rustduck %04x %d %u %d, there %04x %d %u %d\n", game, ply, fen.c_str(),
                                             w.move, w.score, w.nodes, w.depth, r.move, r.score, r.nodes, r.depth);
                full->play((u16)r.move);
                Pos next;
                make_move(p, (u16)r.move, next);
                p = next;
                continue;
            }
            auto w = port.go(fen.c_str(), nodes, 40, {}, keys, (int)ply + 1, keep);
            keys.push_back(key);
            bool ok = (int)(r.move & 63) == rd::mfrom(w.move) && (int)((r.move >> 6) & 63) == rd::mto(w.move) &&
                      ((r.move >> 12) >= 8 ? (int)((r.move >> 12) & 3) + 1 : -1) == rd::promo_kind(w.move) && r.score == w.score &&
                      r.nodes == w.nodes && r.depth == w.depth;
            if (!ok && bad++ < 5) printf("DIFF game %d ply %u %s\n", game, ply, fen.c_str());
            Pos next;
            make_move(p, (u16)r.move, next);
            p = next;
        }
    }
    printf("replayed %d games: %d of %d searches identical\n", game, searches - bad, searches);
    return bad != 0 || !searches;
}
// With --dump the recursive port's results go to FILE (Ref records) for the card program to compare with.
int main(int argc, char** argv) {
    FILE* dump = nullptr;
    const char *games = nullptr, *starts = nullptr;
    int keep = 0, n = 200, only = -1, depth = 40, plies = 0;
    u32 nodes = 1000;
    rd::Options o;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--games") { games = argv[++i]; continue; }
        if (a == "--starts") { starts = argv[++i]; continue; }
        if (a == "--dump") { dump = fopen(argv[++i], "wb"); continue; }
        size_t eq = a.find('=');
        int v = std::stoi(eq != std::string::npos ? a.substr(eq + 1) : std::string(argv[i + 1]));
        if (eq == std::string::npos) i++;
        else a = a.substr(0, eq);
        if (a == "--n") n = v; else if (a == "keep") keep = v; else if (a == "--nodes") nodes = v; else if (a == "--depth") depth = v; else if (a == "--plies") plies = v;
        else if (a == "--only") only = v; else if (a == "--seed") rng_s ^= (u64)v * 0x9E3779B97F4A7C15ull;
        else if (a == "tt") o.tt_bits = v; else if (a == "cont") o.cont_bits = v; else if (a == "corr") o.corr_bits = v;
        else if (a == "counter") o.counter = v; else if (a == "capture") o.capture = v; else if (a == "threat") o.threat = v;
        else if (a == "singular") o.singular = v; else if (a == "probcut") o.probcut = v; else return 2;
    }
    if (!nodes) nodes = 0xffffffffu;
    std::string bridge = bridge_path();
    rd::Prim prim(bridge.c_str()), side(bridge.c_str());
    auto port = std::make_unique<rd::Search>(prim, o);
    if (games) return replay(*port, games, starts, nodes, keep);
    std::unique_ptr<rn::HostNet> host;
    if (!dump) host = std::make_unique<rn::HostNet>(argv[1]);
    rg::Cfg g = {};
    g.node_limit = nodes; g.max_depth = depth;
    g.tt_bits = o.tt_bits; g.cont_bits = o.cont_bits; g.corr_bits = o.corr_bits;
    g.counter = o.counter; g.capture = o.capture; g.threat = o.threat; g.singular = o.singular; g.probcut = o.probcut;
    g.eval_bits = 11;
    rg::cfg_layout(g);
    auto cycles = rg::build_cycles(g.cycles.mul_a, g.cycles.mul_b);
    g.cycles.slot = cycles.data();
    auto filter = rg::cycle_filter(cycles);
    g.cycles.filter = filter.data();
    std::vector<u8> lmr(4096);
    for (int i = 0; i < 4096; i++) lmr[i] = (u8)port->lmr_table[i / 64][i % 64];
    g.lmr = lmr.data();
    std::vector<rg::Slot> block((g.words + 7) / 8);
    auto L = std::make_unique<rg::Lane>();
    int same = 0, over = 0, max_fp = 0, max_arena = 0;
    unsigned long long total = 0, evals = 0;
    auto positions = make_positions(only >= 0 ? only + 1 : n, plies);
    printf("lane %zu bytes, frame %zu, tables %u bytes\n", sizeof(rg::Lane), sizeof(rg::Frame), g.words * 2);
    for (int i = only >= 0 ? only : 0; i < (int)positions.size(); i++) {
        const Pos& p = positions[i];
        std::string fen = fen_text(p);
        if (getenv("TRACE")) port->trace = true;
        auto want = port->go(fen.c_str(), nodes, depth);
        u64 key = side.p_set(side.ctx, fen.c_str());
        rd::State st;
        side.p_state(side.ctx, &st);
        rg::BPos root = convert(st, key, p.castle, p.ep);
        if (rg::full_hash(root) != key) root.ep = 64;  // Rustduck drops a square no pawn can take on
        if (rg::full_hash(root) != key) { printf("key differs: %s\n", fen.c_str()); return 1; }
        if (port->trace) fprintf(stderr, "LANE\n");
        if (dump) {
            rg::Ref r = {};
            r.root = root;
            r.want = {want.move, want.score, (u32)want.nodes, want.depth};
            if (i == 0) {
                rg::RefHead h = {nodes, depth, o.tt_bits, o.cont_bits, o.corr_bits, o.counter, o.capture, o.threat, o.singular, o.probcut, n, 0};
                fwrite(&h, sizeof h, 1, dump);
                fwrite(lmr.data(), 1, 4096, dump);
            }
            fwrite(&r, sizeof r, 1, dump);
            same++;
            continue;
        }
        memset(block.data(), 0, block.size() * 16);
        rg::lane_start(L.get(), root, nullptr, 0);
        while (rg::lane_step(L.get(), g, block.data(), (short*)block.data(), 1 << 20) != 1)
            if (L->rq) {
                const rg::BPos& q = L->P[L->rq_ply];
                uint64_t pieces[2][6];
                for (int col = 0; col < 2; col++) for (int k = 0; k < 6; k++) pieces[col][k] = rg::of_kind(q, k) & rg::side_of(q, col);
                rg::eval_store((rg::EvalPair*)((short*)block.data() + g.o_eval), g.eval_mask, q.key, rn::evaluate(host->net, pieces, q.stm));
                L->rq = 0;
                evals++;
            }
        auto got = L->res;
        total += want.nodes;
        over += L->overflow == 1 || L->overflow == 2;
        max_fp = std::max(max_fp, L->max_fp); max_arena = std::max(max_arena, L->max_arena);
        if (got.move == want.move && got.score == want.score && got.nodes == want.nodes && got.depth == want.depth) same++;
        else if (i - same < 5)
            printf("DIFF %d %s\n  port %04x score %d depth %d nodes %llu\n  lane %04x score %d depth %d nodes %u overflow %u\n", i, fen.c_str(),
                   want.move, want.score, want.depth, (unsigned long long)want.nodes, got.move, got.score, got.depth, got.nodes, L->overflow);
    }
    if (dump) fclose(dump);
    int ran = only >= 0 ? 1 : n;
    printf("identical %d of %d; %llu nodes, %.2f evaluations a node; deepest frame %d, largest arena %d, overflows %d\n", same, ran,
           total, (double)evals / total, max_fp, max_arena, over);
    return same != ran;
}
