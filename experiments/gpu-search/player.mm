// One search build as a library, so a match can set nets of different widths against each other.
// Built per width with -DNETW=w -DREAL_NET (build.sh).
#import <Foundation/Foundation.h>
#include "chess.h"
#include "rustduck_cpu.h"
#include "search.h"

extern "C" int player_width() { return NETW; }
extern "C" int player_weights() { return NET_WSIZE; }
extern "C" void player_go(const Pos* p, u32 nodes, int depth, const short* weights, u32 features,
                          const GameKeys* game, SearchResult* out) {
    *out = search_run(*p, nodes, depth, weights, nullptr, features, game);
}
// The static evaluation from the side to move's view, for checking the net against the trainer.
extern "C" int player_eval(const Pos* p, const short* weights) {
    std::vector<short> acc(2 * NETW);
    net_refresh(acc.data(), weights, *p);
    int stm = NET_STM(*p);
    return net_term(net_dot_cpu(acc.data(), stm, weights), stm, weights);
}
