// The exactness test of the port: the same best move, score, completed depth and node count as Rustduck's
// own search (cold: every table empty) on random positions.
// usage: oracle [--n N] [--nodes L] [--depth D] [--seed S] [--threads T] [--only I] [--trace] [--show K]
#import <Foundation/Foundation.h>
#include <atomic>
#include <memory>
#include <string>
#include <pthread.h>
#include <functional>
#include <thread>
#include "../chess.h"
#include "../rustduck_cpu.h"
#include "../positions.h"
#include "rd_search.h"

static std::string square_move(int from, int to, int promotion) {  // promotion 0-3 = n b r q, -1 none
    std::string s = {char('a' + (from & 7)), char('1' + (from >> 3)), char('a' + (to & 7)), char('1' + (to >> 3))};
    if (promotion >= 0) s += "nbrq"[promotion];
    return s;
}

int main(int argc, char** argv) {
    setenv("RD_COLD", "1", 1);
    int n = 200, threads = 2, only = -1, show = 3, depth = 40;
    unsigned long long nodes = 1000;
    bool trace = false;
    int plies = 0, shuffle = 0;
    std::string fens_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--trace") { trace = true; continue; }
        if (i + 1 >= argc) return 2;
        if (a == "--fens") { fens_path = argv[++i]; continue; }
        unsigned long long v = std::stoull(argv[++i]);
        if (a == "--n") n = (int)v;
        else if (a == "--nodes") nodes = v;
        else if (a == "--depth") depth = (int)v;
        else if (a == "--threads") threads = (int)v;
        else if (a == "--only") only = (int)v;
        else if (a == "--show") show = (int)v;
        else if (a == "--plies") plies = (int)v;
        else if (a == "--history") shuffle = (int)v;  // play this many moves first, mostly undoing each other
        else if (a == "--seed") rng_s ^= v * 0x9E3779B97F4A7C15ull;
        else return 2;
    }
    if (nodes == 0) nodes = 0xffffffffu;  // depth only
    std::vector<std::string> fens;
    if (!fens_path.empty()) {
        FILE* f = fopen(fens_path.c_str(), "r");
        char line[200];
        while (f && fgets(line, sizeof line, f)) {
            line[strcspn(line, "\n")] = 0;
            if (line[0] && line[0] != '#') fens.push_back(line);
        }
        if (f) fclose(f);
        n = (int)fens.size();
    } else
        for (const Pos& p : make_positions(only >= 0 ? only + 1 : n, plies)) fens.push_back(fen_of(p));
    std::string bridge = std::string(__FILE__).substr(0, std::string(__FILE__).rfind('/')) + "/../bin/librustduck_bridge.dylib";
    RustduckApi api(bridge.c_str());
    std::atomic<int> next{only >= 0 ? only : 0}, same{0}, shown{0};
    std::atomic<unsigned long long> total{0};
    int end = (int)fens.size();
    double start = [] { return [[NSDate date] timeIntervalSince1970]; }();
    auto work = [&] {
        rd::Prim prim(bridge.c_str());
        auto port = std::make_unique<rd::Search>(prim);
        port->trace = trace;
        FullRustduck full(api, 16);
        for (int i; (i = next.fetch_add(1)) < end;) {
            std::string fen = fens[i];
            full.reset(fen);
            std::vector<rd::Move> played;
            if (shuffle) {
                prim.p_set(prim.ctx, fen.c_str());
                port->sync();
                u64 r = mix64((u64)i + 1);
                for (int ply = 0; ply < shuffle; ++ply) {
                    std::vector<rd::Move> moves;
                    port->generate(false, 0, moves);
                    if (moves.empty()) break;
                    r = mix64(r);
                    rd::Move m = moves[r % moves.size()];
                    if (ply >= 2 && (r >> 40) % 4 != 0) {  // take back this side's last move when legal
                        rd::Move last = played[ply - 2];
                        for (rd::Move c : moves)
                            if (rd::mfrom(c) == rd::mto(last) && rd::mto(c) == rd::mfrom(last) && !rd::mkind(c)) m = c;
                    }
                    int from = rd::mfrom(m), to = rd::mto(m), kind = rd::mkind(m);
                    bool capture = port->st.squares[to] != 0;
                    int flag = kind >= 1 && kind <= 4 ? (capture ? 12 : 8) + kind - 1 : kind == 6 ? (to > from ? 2 : 3)
                             : kind == 5 ? 5 : capture ? 4 : port->kind_on(from) == 0 && abs(from - to) == 16 ? 1 : 0;
                    full.play((u16)(from | (to << 6) | (flag << 12)));
                    port->make(m, 0);
                    played.push_back(m);
                }
            }
            SearchResult want = full.go((u32)nodes, depth);
            auto got = port->go(fen.c_str(), nodes, depth, played);
            int flag = want.move >> 12;
            std::string a = want.move ? square_move(want.move & 63, (want.move >> 6) & 63, flag >= 8 ? flag & 3 : -1) : "0000";
            std::string b = got.move ? square_move(rd::mfrom(got.move), rd::mto(got.move),
                                                   rd::promo_kind(got.move) >= 0 ? rd::promo_kind(got.move) - 1 : -1)
                                     : "0000";
            total += want.nodes;
            if (a == b && want.score == got.score && want.depth == got.depth && want.nodes == got.nodes) same++;
            else if (shown++ < show)
                printf("DIFF %d %s\n  rustduck %s score %d depth %d nodes %u\n  port     %s score %d depth %d nodes %llu\n",
                       i, fen.c_str(), a.c_str(), want.score, want.depth, want.nodes, b.c_str(), got.score, got.depth,
                       (unsigned long long)got.nodes);
        }
    };
    if (only >= 0) threads = 1;
    // the recursion needs far more stack than a thread gets by default
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 64 << 20);
    std::function<void()> job = work;
    std::vector<pthread_t> pool(threads);
    for (auto& t : pool)
        pthread_create(&t, &attr, [](void* f) -> void* { (*(std::function<void()>*)f)(); return nullptr; }, &job);
    for (auto& t : pool) pthread_join(t, nullptr);
    printf("identical %d of %d positions (move, score, depth, nodes); %llu nodes, %.1fs\n", same.load(),
           only >= 0 ? 1 : n, total.load(), [[NSDate date] timeIntervalSince1970] - start);
    return 0;
}
