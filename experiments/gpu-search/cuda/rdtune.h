// SPSA on the card, and matches between two sets of constants. Each game's two players read their own set (Params).
//   --tune log=FILE,iterations=N,pairs=P[,skip=OPENING][,seed=S][,rate=R][,start.NAME=VALUE...][,hold.NAME=1...]     a tune
//   --tune log=FILE,fixed=SETS,pairs=P[,skip=OPENING]    a match: SETS has two lines of TUNED numbers, A's and B's
//   --tune log=FILE,matches=LIST[,seed=S]        several matches in one run, dealt in the order of LIST, so that short games fill the end of long ones:
//       set NAME VALUES...                                      TUNED numbers
//       match NAME PAIRS SKIP LIMIT_A LIMIT_B SET_A SET_B       LIMIT: nHARD:SOFT:RULE (limits a move) or cBANK:INC (a node clock)
//     dump=FILE then writes FILE.NAME for every match, the first `dumped` games of each
//   either with dump=FILE,dumped=N: the first N games in full, for port/tunereplay.cpp
//
// The method is OpenBench's, so that both tunes can be compared value by value. Iteration k (from 1) of N: every constant is
// moved by +c_k or -c_k, signs at random; the plus and the minus player meet in P opening pairs; then
//     value += sign * r_end * c_end * ((A + N) / (A + k))^0.602 / (N / k)^0.101 * (plus wins - plus losses),
// c_k = c_end * (N / k)^0.101, A = 0.1 N. Whole numbers are drawn at random from the two around the value, with the right mean.
// Here thousands of games run at once, so an iteration is dealt out with the values known then, while about as many
// iterations as fit on the lanes are still being played: its result is applied late, but once and in full size.
#pragma once
#include "../port/tune_sets.h"
#include "../port/nodeclock.h"
#include <random>
#include <map>

struct TuneSeat { Game game; std::vector<u64> keys; int iter, index, moves[2]; long long bank[2] = {0, 0}; u32 spent = 0; };  // bank: the players' node clocks
struct Bout {  // one match of a run
    std::string name; int pairs = 0, skip = 0, left = 0, written = 0, first = 0;
    int spend[2][3] = {}, sets[2][TUNED] = {};
    NodeClock clocks[2]; bool on_clock[2] = {false, false};  // against a player with a clock, one without is taken to have the same clock: the engine's rules look at both
    unsigned long long used[2] = {0, 0}, moved[2] = {0, 0};
    std::vector<double> score;
    FILE* dump = nullptr;
};
struct TuneIter { unsigned long long used[2] = {0, 0}, moved[2] = {0, 0}; int left = 0, net = 0, slot[2] = {-1, -1}, k = 0; signed char sign[TUNED]; int values[2][TUNED]; std::vector<double> score; };

template <class D>  // a Device or Halves
static int play_tune(D& dev, const std::vector<std::string>& words, const std::string& starts_path, u32 nodes, const std::string& stop_file) {
    std::string log_path, fixed_path, dump_path, list_path;
    int iterations = 0, pairs = 8, skip = 0, dumped = 0;
    u64 seed = 1;
    std::string spends[2], clock_words[2];
    double seconds = 0;  // stop here, for timings
    double every = 60, since = 0;  // seconds between lines on the way
    unsigned long long from = 0, from_plies = 0;
    double rate = 1;  // times r_end: for quick checks of the machinery only
    double value[TUNED];
    bool held[TUNED] = {};
    for (int i = 0; i < TUNED; i++) value[i] = TUNE[i].start;
    for (const std::string& w : words) {
        const size_t e = w.find('=');
        const std::string k = w.substr(0, e), v = e == std::string::npos ? "" : w.substr(e + 1);
        if (k == "log") log_path = v; else if (k == "matches") list_path = v; else if (k == "fixed") fixed_path = v; else if (k == "dump") dump_path = v;
        else if (k == "iterations") iterations = std::stoi(v); else if (k == "pairs") pairs = std::stoi(v);
        else if (k == "skip") skip = std::stoi(v); else if (k == "seed") seed = std::stoull(v); else if (k == "dumped") dumped = std::stoi(v); else if (k == "rate") rate = std::stod(v); else if (k == "every") every = std::stod(v); else if (k == "seconds") seconds = std::stod(v); else if (k == "spendA") spends[0] = v; else if (k == "spendB") spends[1] = v; else if (k == "clock") clock_words[0] = clock_words[1] = v; else if (k == "clockA") clock_words[0] = v; else if (k == "clockB") clock_words[1] = v;
        else {
            bool known = false;
            for (int i = 0; i < TUNED; i++) {
                if (k == std::string("start.") + TUNE[i].name) { value[i] = std::stod(v); known = true; }
                if (k == std::string("hold.") + TUNE[i].name) { held[i] = v != "0"; known = true; }  // stays where it is
            }
            if (!known) { fprintf(stderr, "unknown word: %s\n", w.c_str()); return 2; }
        }
    }
    const bool fixed = !fixed_path.empty() || !list_path.empty();
    // Node limits of each player: hard limit, soft limit, rule (CfgBase). spendA=17500:3575:1,spendB=5000:0:0 in a match; else both as --a.
    int spend[2][3] = {{(int)dev.g.node_limit, (int)dev.g.soft_limit, dev.g.soft_rule}, {(int)dev.g.node_limit, (int)dev.g.soft_limit, dev.g.soft_rule}};
    for (int p = 0; p < 2; p++)
        if (!spends[p].empty() && (!fixed || sscanf(spends[p].c_str(), "%d:%d:%d", &spend[p][0], &spend[p][1], &spend[p][2]) != 3 || spend[p][0] < 1)) { fprintf(stderr, "spendA and spendB are LIMIT:SOFT:RULE, for a match\n"); return 2; }
    // clock=BANK:INC[:BASEPCT]: every player has a clock that counts nodes (port/nodeclock.h) instead of limits a move; clockA and clockB give
    // the two sides of a match clocks of their own. BASEPCT is the engine's TmBasePct, 131.
    NodeClock clocks[2];
    const bool on_clock = !clock_words[0].empty() || !clock_words[1].empty();
    constexpr int CLOCK_TOP = 1 << 30;  // the common hard limit; a search starts with what its own clock does not allow counted as used
    for (int p = 0; on_clock && p < 2; p++) {
        const int got = sscanf(clock_words[p].c_str(), "%lld:%lld:%d", &clocks[p].bank, &clocks[p].inc, &clocks[p].base_pct);
        if (got < 2 || clocks[p].bank < 1 || clocks[p].inc < 0 || clocks[p].bank > 100000000 || (!fixed && clock_words[0] != clock_words[1]) || !spends[p].empty()) {
            fprintf(stderr, "clock=BANK:INC[:BASEPCT], both players or, in a match, clockA and clockB; not with spendA or spendB\n");
            return 2;
        }
        spend[p][0] = CLOCK_TOP; spend[p][1] = 0; spend[p][2] = 0;
    }
    int sets[2][TUNED];
    std::vector<Bout> bouts;
    if (!list_path.empty()) {
        if (!fixed_path.empty() || on_clock || !spends[0].empty() || !spends[1].empty()) { fprintf(stderr, "matches= brings its own limits and sets\n"); return 2; }
        std::ifstream in(list_path);
        std::map<std::string, std::vector<int>> named;
        iterations = 0;
        for (std::string line; std::getline(in, line);) {
            std::istringstream w(line);
            std::string tag, name;
            if (!(w >> tag) || tag[0] == '#') continue;
            w >> name;
            if (tag == "set") { std::vector<int> v; for (int x; w >> x;) v.push_back(x); if ((int)v.size() != TUNED) { fprintf(stderr, "set %s: %d numbers are needed\n", name.c_str(), TUNED); return 2; } named[name] = v; continue; }
            Bout b;
            std::string limit[2], set[2];
            b.name = name;
            if (tag != "match" || !(w >> b.pairs >> b.skip >> limit[0] >> limit[1] >> set[0] >> set[1]) || b.pairs < 1 || !named.count(set[0]) || !named.count(set[1])) { fprintf(stderr, "cannot read: %s\n", line.c_str()); return 2; }
            for (int p = 0; p < 2; p++) {
                b.on_clock[p] = limit[p][0] == 'c';
                std::copy(named[set[p]].begin(), named[set[p]].end(), b.sets[p]);
                const char* t = limit[p].c_str() + 1;
                if (b.on_clock[p] ? sscanf(t, "%lld:%lld:%d", &b.clocks[p].bank, &b.clocks[p].inc, &b.clocks[p].base_pct) < 2 || b.clocks[p].bank < 1 || b.clocks[p].inc < 0
                                  : limit[p][0] != 'n' || sscanf(t, "%d:%d:%d", &b.spend[p][0], &b.spend[p][1], &b.spend[p][2]) != 3 || b.spend[p][0] < 1) { fprintf(stderr, "limit %s?\n", limit[p].c_str()); return 2; }
                if (b.on_clock[p]) b.spend[p][0] = CLOCK_TOP;
            }
            for (int p = 0; p < 2; p++) if (!b.on_clock[p] && b.on_clock[p ^ 1]) b.clocks[p] = b.clocks[p ^ 1];
            b.left = b.pairs; b.first = iterations; iterations += b.pairs;
            bouts.push_back(b);
        }
        pairs = 1;
    } else if (fixed) {
        std::ifstream in(fixed_path);
        for (auto& s : sets) {  // a line may end early: the constants added last then have their start values
            std::string line;
            std::getline(in, line);
            std::istringstream w(line);
            int n = 0;
            while (n < TUNED && w >> s[n]) n++;
            if (n < 16) { fprintf(stderr, "%s: two lines of %d numbers are needed\n", fixed_path.c_str(), TUNED); return 2; }
            for (; n < TUNED; n++) { s[n] = TUNE[n].start; fprintf(stderr, "%s: %s taken as %d\n", fixed_path.c_str(), TUNE[n].name, s[n]); }
        }
        iterations = pairs;  // one pair an iteration, with the same two sets
        pairs = 1;
    }
    if (bouts.empty()) {  // a tune, or one match
        Bout b;
        b.pairs = b.left = iterations; b.skip = skip;
        for (int p = 0; p < 2; p++) { std::copy(spend[p], spend[p] + 3, b.spend[p]); b.clocks[p] = clocks[p]; b.on_clock[p] = on_clock; if (fixed) std::copy(sets[p], sets[p] + TUNED, b.sets[p]); }
        bouts.push_back(b);
    }
    std::vector<int> bout_of(iterations);
    for (size_t b = 0; b < bouts.size(); b++) for (int i = 0; i < bouts[b].pairs && bouts[b].first + i < iterations; i++) bout_of[bouts[b].first + i] = (int)b;
    int opening_top = 0;
    for (const Bout& b : bouts) opening_top = std::max(opening_top, b.skip + b.pairs * pairs);
    auto starts = read_starts(starts_path.c_str());
    if (log_path.empty() || iterations < 1 || (int)starts.size() < opening_top) { fprintf(stderr, "log, iterations and enough openings are needed\n"); return 2; }
    // A tune goes on from its log: lines "I number k net values...". What was being played is played again.
    int applied = 0;
    if (!fixed) {
        std::ifstream in(log_path);
        for (std::string line; std::getline(in, line);) {
            std::istringstream w(line);
            std::string tag;
            int number, k, net;
            if (!(w >> tag >> number >> k >> net) || tag != "I") continue;
            double v[TUNED];
            bool whole = true;
            for (double& x : v) whole &= (bool)(w >> x);
            if (whole) { std::copy(v, v + TUNED, value); applied++; }
        }
        if (applied) fprintf(stderr, "going on after %d iterations\n", applied);
    }
    FILE* log = fopen(log_path.c_str(), "a");
    if (!dump_path.empty()) for (Bout& b : bouts) b.dump = fopen((list_path.empty() ? dump_path : dump_path + "." + b.name).c_str(), "wb");
    if (!log) { fprintf(stderr, "cannot write %s\n", log_path.c_str()); return 1; }
    const double N = iterations, A = 0.1 * N;
    fprintf(log, "# start %d of %d iterations, %d pairs each, %u nodes a move, %d games at once, openings from %d, seed %llu, rate %g\n#", applied, iterations, pairs, on_clock ? 0u : nodes, dev.count, skip, (unsigned long long)seed, rate);
    for (int i = 0; i < TUNED; i++) fprintf(log, " %s=%g", TUNE[i].name, value[i]);
    fprintf(log, "\n");
    if (on_clock) for (int p = 0; p < 2; p++) fprintf(log, "# clock of %s: %lld nodes and %lld a move, base %d%%\n", p ? "B, or minus" : "A, or plus", clocks[p].bank, clocks[p].inc, clocks[p].base_pct);
    // places for sets on the card
    const int in_play = dev.count / (2 * pairs) + 2, slots = fixed ? 2 * (int)bouts.size() : 2 * (in_play + 64);
    if (slots > 32000) { fprintf(stderr, "too many sets\n"); return 2; }
    Params* card = (Params*)gpu_alloc((size_t)slots * sizeof(Params));
    Params* mine = (Params*)Device::pinned((size_t)slots * sizeof(Params));
    std::vector<int> free_slots;
    for (int i = slots; i--;) free_slots.push_back(i);
    dev.g.par = card;
    auto put = [&](int slot, const int* v, const int* spend) {  // in the kernels' own order: searches started from now on read it
        set_params(mine[slot], v);
        mine[slot].limit = spend[0]; mine[slot].soft = spend[1]; mine[slot].rule = spend[2];
        cudaMemcpyAsync(card + slot, mine + slot, sizeof(Params), cudaMemcpyHostToDevice);
    };
    std::vector<TuneIter> iters(iterations);
    std::vector<TuneSeat> seats;
    std::vector<Job> jobs;
    int at = applied, next = 0, playing = 0, done_games = 0;
    unsigned long long total = 0, plies = 0, over = 0, depth = 0;
    double all_scores = 0;
    const auto begin = RawClock::now();
    auto draw = [&](double x, std::mt19937_64& rng) { return (int)std::floor(x + std::uniform_real_distribution<double>(0, 1)(rng)); };
    auto open = [&]() {  // the values of iteration `at`
        TuneIter& it = iters[at];
        const Bout& bout = bouts[bout_of[at]];
        if (it.slot[0] >= 0) return true;
        if (!fixed && free_slots.size() < 2) return false;
        it.k = at + 1; it.left = 2 * pairs; it.score.assign(2 * pairs, -1);
        std::mt19937_64 rng(mix64(seed * 0x9E3779B97F4A7C15ull + (u64)it.k));
        const double c = std::pow(N / it.k, 0.101);
        for (int i = 0; i < TUNED; i++) {
            it.sign[i] = rng() >> 40 & 1 ? 1 : -1;
            for (int p = 0; p < 2; p++)
                it.values[p][i] = fixed ? bout.sets[p][i] : std::min(std::max(draw(value[i] + (held[i] ? 0 : p ? -1 : 1) * it.sign[i] * c * TUNE[i].c_end, rng), TUNE[i].low), TUNE[i].high);
        }
        for (int p = 0; p < 2; p++) {
            if (fixed) { it.slot[p] = 2 * bout_of[at] + p; if (at == bout.first) put(it.slot[p], it.values[p], bout.spend[p]); }
            else { it.slot[p] = free_slots.back(); free_slots.pop_back(); put(it.slot[p], it.values[p], bout.spend[p]); }
        }
        return true;
    };
    auto deal = [&](int lane) {
        while (at < iterations && next >= 2 * pairs) { at++; next = 0; }
        if (at >= iterations || !open()) return false;
        const Bout& bout = bouts[bout_of[at]];
        TuneSeat s{Game(starts[bout.skip + (at - bout.first) * pairs + next / 2]), {}, at, next, {0, 0}, {bout.clocks[0].bank, bout.clocks[1].bank}};
        s.game.adjudicate = true;
        next++;
        if (lane < (int)seats.size()) seats[lane] = std::move(s); else seats.push_back(std::move(s));
        return true;
    };
    auto over_now = [&](TuneSeat& s, Outcome o) {
        TuneIter& it = iters[s.iter];
        Bout& bout = bouts[bout_of[s.iter]];
        const double plus = o == WhiteWin ? !(s.index & 1) : o == BlackWin ? s.index & 1 : 0.5;  // even games: plus is White
        it.score[s.index] = plus;
        end_study.add(s.game, s.index & 1);
        it.net += plus == 1 ? 1 : plus == 0 ? -1 : 0;
        all_scores += plus;
        done_games++;
        if (FILE* dump = bout.written < dumped ? bout.dump : nullptr) {
            const u32 head[4] = {(u32)(bout.skip + (s.iter - bout.first) * pairs + s.index / 2), (u32)s.index & 1, (u32)s.game.trace.size(), list_path.empty() ? nodes : 0u};
            fwrite(&s.game.start, sizeof(Pos), 1, dump); fwrite(head, sizeof head, 1, dump); fwrite(it.values, sizeof it.values, 1, dump);
            fwrite(s.game.trace.data(), sizeof(SearchResult), s.game.trace.size(), dump);
            fflush(dump);
            bout.written++;
        }
        if (--it.left) return;
        for (int p = 0; p < 2; p++) { bout.used[p] += it.used[p]; bout.moved[p] += it.moved[p]; }
        if (fixed) { bout.score.push_back(it.score[0]); bout.score.push_back(it.score[1]); }
        if (!--bout.left && !list_path.empty()) {
            printf("BOUT %s nodes %.0f %.0f %s; plies a game %.1f\n", bout.name.c_str(), (double)bout.used[0] / std::max(bout.moved[0], 1ull), (double)bout.used[1] / std::max(bout.moved[1], 1ull),
                   elo_line(bout.score, bout.pairs).c_str(), (double)(bout.moved[0] + bout.moved[1]) / (2.0 * bout.pairs));
            fflush(stdout);
        }
        if (!fixed) {
            for (int i = 0; i < TUNED; i++) {
                const double step = rate * TUNE[i].r_end * TUNE[i].c_end * std::pow((A + N) / (A + it.k), 0.602) / std::pow(N / it.k, 0.101);
                if (!held[i]) value[i] = std::min(std::max(value[i] + it.sign[i] * step * it.net, (double)TUNE[i].low), (double)TUNE[i].high);
            }
            for (int p = 0; p < 2; p++) free_slots.push_back(it.slot[p]);
        }
        fprintf(log, "I %d %d %d", ++applied, it.k, it.net);
        if (!fixed) for (double x : value) fprintf(log, " %.6f", x);
        fprintf(log, " P");
        for (int i = 0; i < pairs; i++) fprintf(log, " %d", (int)(2 * (it.score[2 * i] + it.score[2 * i + 1])));
        fprintf(log, "\n");
        // a remark, which going on from the log skips: with the node rules a constant can win by making its player spend more
        fprintf(log, "# nodes %d %.1f %.1f ", it.k, (double)it.used[0] / std::max(it.moved[0], 1ull), (double)it.used[1] / std::max(it.moved[1], 1ull));
        for (int i = 0; i < TUNED; i++) fputc(fixed ? '=' : it.sign[i] > 0 ? '+' : '-', log);  // the plus player's signs
        fputc('\n', log);
        fflush(log);
    };
    auto submit = [&](int lane) {
        TuneSeat& s = seats[lane];
        s.game.prepare(300);
        if (s.game.outcome != Playing) {
            if (s.game.outcome == Illegal) { fprintf(stderr, "an illegal move\n"); exit(1); }
            over_now(s, s.game.outcome);
            return false;
        }
        const int player = s.game.pos.stm ^ (s.index & 1);
        Job j;
        j.root = packed(s.game.pos);
        const int have = (int)s.keys.size(), n = std::min(have, RG_GAME);
        for (int i = 0; i < n; i++) j.keys[i] = s.keys[have - n + i];
        j.nkeys = n; j.lane = lane; j.count = ++s.moves[player]; j.spent = 0;
        const Bout& bout = bouts[bout_of[s.iter]];
        if (bout.on_clock[player]) {
            const NodeClock::Limits l = bout.clocks[player].limits(s.bank[player], s.bank[player ^ 1], bout.clocks[player ^ 1].inc);
            j.soft = (u32)l.soft; j.spent = (u32)(CLOCK_TOP - l.hard);
        }
        s.spent = j.spent;
        j.who = player | iters[s.iter].slot[player] << 16;
        jobs.push_back(j);
        return true;
    };
    std::vector<int> idle;
    for (int l = dev.count; l--;) idle.push_back(l);
    const int full = dev.count, passes = dev.budget;
    std::vector<Done> done;
    double told = 0;
    bool stopped = false;
    for (;;) {
        while (!idle.empty()) {
            const int lane = idle.back();
            if (lane > (int)seats.size() || !deal(lane)) break;
            idle.pop_back();
            submit(lane);
            playing++;
        }
        if (!playing) break;
        dev.budget = playing * 3 < full ? std::max(passes, 4) : passes;
        dev.run(jobs, done);
        jobs.clear();
        for (const Done& d : done) {
            TuneSeat& s = seats[d.lane];
            const int player = s.game.pos.stm ^ (s.index & 1);
            const u32 n = d.r.nodes - s.spent;
            s.bank[player] += bouts[bout_of[s.iter]].clocks[player].inc - (long long)n;
            iters[s.iter].used[player] += n; iters[s.iter].moved[player]++;
            s.keys.push_back(packed(s.game.pos).key);
            s.game.play({unpacked(s.game.pos, d.r.move), d.r.score, n, d.r.depth});
            over += d.overflow == 1 || d.overflow == 2;
            total += n; depth += d.r.depth; plies++;
            if (submit(d.lane)) continue;
            playing--;
            idle.push_back(d.lane);
        }
        const double now = seconds_since(begin);
        if (now - told > every) {
            told = now;
            // with the searches under way: all games start together, so counting finished searches only is wrong by up to one
            // search a game, and the games are many
            const unsigned long long open = dev.open_nodes();
            const double at_open = seconds_since(begin);
            if (since == 0) { since = at_open; from = total + open; from_plies = plies; }
            else fprintf(stderr, "exact %.3f M nodes/s, %.0f moves/s, from %.0f s to %.0f s; nodes a finished search %.0f\n", (total + open - from) / (at_open - since) / 1e6,
                         (plies - from_plies) / (at_open - since), since, at_open, (double)total / std::max(plies, 1ull));
            fprintf(stderr, "%.0fs: %.3f M nodes/s, %d games running, %d done, iterations %d dealt, %d applied, mean depth %.2f, %.0f plies a game, overflows %llu\n", now, (total + open) / now / 1e6, playing, done_games,
                    at + (next > 0), applied, (double)depth / std::max(plies, 1ull), done_games ? (double)plies / (done_games + playing * 0.5) : 0.0, over);
            if (seconds && now > seconds) { stopped = true; break; }
            if (!stop_file.empty()) if (FILE* f = fopen(stop_file.c_str(), "r")) { fclose(f); stopped = true; break; }
        }
    }
    const double took = seconds_since(begin);
    for (Bout& b : bouts) if (b.dump) fclose(b.dump);
    end_study.print();
    printf("%s: %d games in %.0fs, %.3f M nodes/s, mean depth %.2f, %llu overflows\n", stopped ? "STOPPED" : fixed ? "MATCH OVER" : "TUNE OVER", done_games, took, total / took / 1e6, (double)depth / std::max(plies, 1ull), over);
    if (!list_path.empty()) {
        for (const Bout& b : bouts) if (b.left) {
            std::vector<double> dealt;
            for (int i = 0; i < b.pairs; i++) { const auto& s = iters[b.first + i].score; for (int k = 0; k < 2; k++) dealt.push_back(s.size() > (size_t)k ? s[k] : -1); }
            printf("NOT FINISHED %s: %d of %d pairs; %s\n", b.name.c_str(), b.pairs - b.left, b.pairs, first_pairs(dealt).c_str());
        }
    } else if (fixed) {
        const unsigned long long *used = bouts[0].used, *moved = bouts[0].moved;
        std::vector<double> score;
        for (TuneIter& it : iters) if (it.score.size() == 2) { score.push_back(it.score[0]); score.push_back(it.score[1]); }
        printf("average nodes a move: A %.0f, B %.0f\n", (double)used[0] / std::max(moved[0], 1ull), (double)used[1] / std::max(moved[1], 1ull));
        printf("MATCH %s\n", elo_line(score, (int)score.size() / 2).c_str());
    } else {
        for (int i = 0; i < TUNED; i++) printf("%-24s %6d -> %.3f\n", TUNE[i].name, TUNE[i].start, value[i]);
    }
    fclose(log);
    return 0;
}
