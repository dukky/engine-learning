// A game clock that counts nodes: each player starts with a bank, spends what a search took and gets an increment after every move. What a
// move may take is rustduck's own time management (`clock_limits` in src/search.rs, sudden death with increment), with nodes for milliseconds
// and no overhead. Between depths the search moves the soft limit as the engine does (soft_target in rd_lane.h). So a setting that thinks
// longer pays for it later in the same game. Host only; port/clockcheck.cpp compares with the engine.
#pragma once
#include <algorithm>
struct NodeClock {
    long long bank = 0, inc = 0;  // 0: off
    int base_pct = 120, opponent_pct = 25;  // TmBasePct, TmOpponentClockPct
    static constexpr long long MOVES = 20, HARD = 3;
    struct Limits { long long soft, hard; };
    Limits limits(long long own, long long other, long long other_inc) const {
        own = std::max(own, 1ll); other = std::max(other, 1ll);
        const long long usable = own, cap = usable / 2;
        const long long soft = std::max(std::min((usable / MOVES + inc) * base_pct / 100, cap), 1ll);
        const long long hard = std::max(std::min(soft * HARD, usable * 4 / 5), soft);
        const long long mine = own + MOVES * inc, theirs = other + MOVES * other_inc;
        const long long moved = soft * opponent_pct * (mine - theirs) / (100 * std::max(mine + theirs, 1ll));
        return {std::min(std::max(soft + moved, 1ll), std::min(std::max(cap, 1ll), hard)), hard};
    }
};
