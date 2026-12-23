// rd_board.h against Rustduck's own primitives, through the bridge, on random playouts. usage: primcheck [positions]
#include <cstring>
#include <string>
#include "../chess.h"
#include "rd_board.h"
#include "rd_search.h"

static rg::BPos convert(const rd::State& st, u64 key, int castle, int ep) {
    rg::BPos p = {};
    for (int s = 0; s < 64; s++)
        if (st.squares[s]) rg::place(p, (st.squares[s] - 1) / 6, (st.squares[s] - 1) % 6, s);
    p.stm = (u8)st.stm; p.hm = (u8)st.halfmove; p.key = key; p.castle = (u8)castle; p.ep = (u8)ep;
    return p;
}
static int bad = 0;
static void fail(const char* what, long long want, long long got) { if (bad++ < 20) printf("DIFF %s: rustduck %lld mine %lld\n", what, want, got); }
#define SAME(what, a, b) do { long long x_ = (long long)(a), y_ = (long long)(b); checks++; if (x_ != y_) fail(what, x_, y_); } while (0)

int main(int argc, char** argv) {
    std::string bridge = std::string(__FILE__).substr(0, std::string(__FILE__).rfind('/')) + "/../bin/librustduck_bridge.dylib";
    rd::Prim prim(bridge.c_str());
    void* c = prim.ctx;
    int n = argc > 1 ? atoi(argv[1]) : 50000, done = 0;
    unsigned long long checks = 0, upcoming = 0, eps = 0, dead = 0, stale = 0;
    rg::CycleTable cycles;
    auto table = rg::build_cycles(cycles.mul_a, cycles.mul_b);
    cycles.slot = table.data();
    auto filter = rg::cycle_filter(table);
    cycles.filter = filter.data();
    u64 r = 4242;
    auto rnd = [&] { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r; };
    const char* starts[] = {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", "4k3/8/8/8/8/8/PPPPPPPP/4K3 w - - 0 1",
                            "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1", "8/8/4k3/8/2N1N3/3K4/7p/8 b - - 0 1",
                            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", "4k3/1b6/8/8/8/3B4/8/B3K3 w - - 0 1"};
    const int castles[] = {15, 15, 0, 0, 0, 0, 3, 0};
    while (done < n) {
        int which = rnd() % 8;
        u64 key = prim.p_set(c, starts[which]);
        rd::State st;
        prim.p_state(c, &st);
        rg::BPos p = convert(st, key, castles[which], 64);
        std::vector<u64> keys = {key};
        u16 last = 0, before_last = 0;
        for (int ply = 0; ply < 200 && done < n; ply++, done++) {
            prim.p_state(c, &st);
            rg::BPos q = convert(st, key, p.castle, p.ep);
            SAME("board", 0, memcmp(&q, &p, sizeof p));
            SAME("full hash", key, rg::full_hash(p));
            SAME("in check", prim.p_in_check(c), rg::in_check(p));
            SAME("insufficient", prim.p_insufficient(c), rg::insufficient(p));
            dead += rg::insufficient(p);
            eps += p.ep < 64;
            u64 maps[5];
            prim.p_threats(c, maps);
            rg::Maps m = rg::threat_maps(p, p.stm ^ 1);
            SAME("map pawn", maps[0], m.pawn); SAME("map minor", maps[1], m.minor); SAME("map rook", maps[2], m.rook); SAME("map all", maps[3], m.all);
            u16 want[300], got[300];
            int count = 0;
            for (int mode = 0; mode < 3; mode++) {
                u64 known = mode == 2 ? m.all : 0;
                int a = prim.p_gen(c, mode == 1, known, want), b = rg::gen(p, mode == 1, known, got);
                SAME("move count", a, b);
                for (int i = 0; i < a && i < b; i++) SAME("move", want[i], got[i]);
                count = a;
            }
            u64 own = rg::side_of(p, p.stm);
            if (!rg::in_check(p)) {
                bool s = !(own & ~(rg::pawns(p) | rg::kings(p))) && count == 0;
                SAME("stalemated", prim.p_stalemated(c), s);
                stale += s;
            }
            size_t back = rnd() % 3 ? keys.size() - 1 : rnd() % keys.size();
            u16 except = rnd() % 2 && count ? want[rnd() % count] : 0;
            bool up = false;
            size_t limit = std::min({(size_t)p.hm, back, keys.size() - 1});
            // as in Rustduck: found at all, and, with an excluded move, found by another move too
            for (size_t i = 3; i <= limit; i += 2) {
                u32 mv = rg::cycle_lookup(cycles, key ^ keys[keys.size() - 1 - i]);
                if (mv && rg::cycle_playable(p, mv, except)) { up = true; break; }
            }
            SAME("upcoming", prim.p_upcoming(c, keys.data(), keys.size(), key, back, except), up);
            upcoming += up;
            rg::CheckInfo ci = rg::check_info(p);
            for (int i = 0; i < count; i++) {
                u16 mv = want[i];
                SAME("see", prim.p_see(c, mv), rg::see(p, mv));
                int thr = (int)(rnd() % 41) * 50 - 1000;
                SAME("see_ge", prim.p_see_ge(c, mv, thr), rg::see_ge(p, mv, thr));
                SAME("see_ge own value", 1, rg::see_ge(p, mv, rg::see(p, mv)));
                SAME("gives check", prim.p_gives_check(c, mv), rg::gives_check(p, ci, mv));
                rg::BPos d;
                rg::make(p, mv, d);
                SAME("child key", prim.p_make(c, mv, key), d.key);
                SAME("child check", prim.p_in_check(c), rg::in_check(d));
                prim.p_undo(c);
            }
            if (!count || p.hm >= 100) break;
            u16 mv = want[rnd() % count];
            if (rnd() % 3 == 0 && before_last)
                for (int i = 0; i < count; i++)
                    if (rg::mfrom(want[i]) == rg::mto(before_last) && rg::mto(want[i]) == rg::mfrom(before_last)) mv = want[i];
            before_last = last;
            last = mv;
            rg::BPos d;
            rg::make(p, mv, d);
            key = prim.p_make(c, mv, key);
            p = d;
            keys.push_back(key);
        }
    }
    printf("%d positions, %llu comparisons, %d differ (%llu upcoming repetitions, %llu en passant, %llu dead material, %llu stalemates)\n",
           done, checks, bad, upcoming, eps, dead, stale);
    return bad != 0;
}
