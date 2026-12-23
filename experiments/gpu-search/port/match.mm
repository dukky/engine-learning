// What a reduction of the port's state costs: the reduced search against the unreduced one (which is
// Rustduck's, see oracle) at equal nodes, in colour pairs from balanced openings.
// usage: match --starts FILE --nodes N --pairs P [--threads T] name=value...   (tt, cont, corr, counter,
// capture, threat, singular, probcut)
#import <Foundation/Foundation.h>
#include <pthread.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <memory>
#include "../common.h"
#include "../rustduck_cpu.h"
#include "../search.h"
#include "../selfplay.h"
#include "rd_search.h"

static u16 pack(const Pos& p, rd::Move m) {
    int from = rd::mfrom(m), to = rd::mto(m), kind = rd::mkind(m);
    bool capture = piece_at(p, to) != NOPIECE;
    int flag = kind >= 1 && kind <= 4 ? (capture ? 12 : 8) + kind - 1 : kind == 6 ? (to > from ? 2 : 3)
             : kind == 5 ? 5 : capture ? 4 : piece_at(p, from) == PAWN && std::abs(from - to) == 16 ? 1 : 0;
    return mk(from, to, flag);
}

int main(int argc, char** argv) {
    int pairs = 200, threads = 2;
    unsigned long long nodes = 2000;
    std::string starts_path;
    rd::Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        if (eq != std::string::npos) {
            std::string k = a.substr(0, eq);
            int v = std::stoi(a.substr(eq + 1));
            if (k == "tt") opt.tt_bits = v;
            else if (k == "cont") opt.cont_bits = v;
            else if (k == "corr") opt.corr_bits = v;
            else if (k == "counter") opt.counter = v;
            else if (k == "capture") opt.capture = v;
            else if (k == "threat") opt.threat = v;
            else if (k == "singular") opt.singular = v;
            else if (k == "probcut") opt.probcut = v;
            else return 2;
        } else if (a == "--starts") starts_path = argv[++i];
        else if (a == "--pairs") pairs = std::stoi(argv[++i]);
        else if (a == "--nodes") nodes = std::stoull(argv[++i]);
        else if (a == "--threads") threads = std::stoi(argv[++i]);
        else return 2;
    }
    auto starts = read_starts(starts_path.c_str());
    if ((int)starts.size() < pairs) { fprintf(stderr, "not enough openings\n"); return 1; }
    std::string bridge = std::string(__FILE__).substr(0, std::string(__FILE__).rfind('/')) + "/../bin/librustduck_bridge.dylib";
    std::vector<double> score(pairs, -1);
    std::atomic<int> next{0};
    std::function<void()> work = [&] {
        rd::Prim full_prim(bridge.c_str()), cut_prim(bridge.c_str());
        auto full = std::make_unique<rd::Search>(full_prim);
        auto cut = std::make_unique<rd::Search>(cut_prim, opt);
        for (int i; (i = next.fetch_add(1)) < pairs;) {
            double sum = 0;
            bool complete = true;
            for (int colour = 0; colour < 2; ++colour) {  // the reduced side plays White, then Black
                Game game(starts[i]);
                game.adjudicate = true;
                std::vector<u64> keys;
                for (;;) {
                    game.prepare(300);
                    if (game.outcome != Playing) break;
                    auto& side = game.pos.stm == colour ? *cut : *full;
                    std::string fen = fen_of(game.pos);
                    u64 key = side.api.p_set(side.api.ctx, fen.c_str());
                    auto r = side.go(fen.c_str(), nodes, 40, {}, keys);
                    keys.push_back(key);
                    game.play({pack(game.pos, r.move), r.score, (u32)r.nodes, r.depth});
                }
                Outcome o = game.outcome;
                if (o == Illegal || o == PlyCap) complete = false;
                else if (o == WhiteWin || o == BlackWin) sum += (o == WhiteWin) == (colour == 0);
                else sum += 0.5;
            }
            if (complete) score[i] = sum / 2;
        }
    };
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 64 << 20);
    std::vector<pthread_t> pool(threads);
    for (auto& t : pool)
        pthread_create(&t, &attr, [](void* f) -> void* { (*(std::function<void()>*)f)(); return nullptr; }, &work);
    for (auto& t : pool) pthread_join(t, nullptr);
    double sum = 0, squares = 0;
    int n = 0;
    for (double s : score)
        if (s >= 0) sum += s, squares += s * s, ++n;
    auto elo = [](double s) { s = std::min(std::max(s, 0.002), 0.998); return -400 * std::log10(1 / s - 1); };
    double mean = sum / n, err = 1.96 * std::sqrt(std::max(squares / n - mean * mean, 0.0) / (n - 1));
    printf("score %.3f over %d pairs, Elo %+.0f (95%% %+.0f to %+.0f)\n", mean, n, elo(mean), elo(mean - err), elo(mean + err));
    return 0;
}
