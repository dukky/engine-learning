// The last layer of the net's head tuned on game results: 8 output buckets of 32 weights and a bias. Rules and reasons: LASTLAYER.md. Needs -DRG_LAST.
//   --last mode=match,log=FILE,pairs=N,A=FILE,B=FILE[,skip=OPENING]             A and B: 264 numbers, words of the net file ("net": the net's own)
//   --last mode=tune,log=FILE,pairs=N,dirs=FILE,use=K,c=STEP,rate=R[,base=FILE][,judge=0|1][,judgeby=FILE][,scale=S][,seed=S][,skip=OPENING]
//   either with dump=FILE,dumped=N (for port/tunereplay.cpp), start.NAME=VALUE (constants of the search, both players), every=S, seconds=S
//
// Tune. dirs has directions, a bucket and 33 numbers each, scaled so that one unit moves the eval in that bucket by 1 engine unit, root mean square. The first `use` of
// every bucket are tuned. A pair of games from one opening is played by base + (t + s c) and base + (t - s c), each sign s at random; every pair has signs of its own.
// Then, in every bucket apart, t += rate * s * Y. With judge=0 Y is the plus player's score less 1/2, mean of the two games. With judge=1 it is what the plus player's
// expected score gained while the game stood in that bucket: value at the first position below the bucket (the result, if the game ended first) less value at its first
// position. Values are 1 / (1 + exp(-score / scale)) of a search by the net as it is on disk (or with judgeby's
// last layer: a tune that starts from another one must not be judged by a net that knows the answer), from empty tables, with the players' limit.
// The answer is the mean of t over the second half of the pairs. Every pair is in the log; the same command goes on from it.
#pragma once
#include "../port/tune_sets.h"
#include <random>
#include <set>
constexpr int LAST = 264;
static int last_bucket(const Pos& p) { const int n = POPC(p.col[0] | p.col[1]); return std::min(n < 2 ? 0 : (n - 2) * rn::OUT / 32, rn::OUT - 1); }
struct Entry { BPos root; int keys, bucket, stm; double value; };  // the first position of a bucket; value: White's
struct LastSeat { Game game; std::vector<u64> keys; int pair, index, moves[2], bucket; size_t judged; bool judging; std::vector<Entry> entries; };
struct LastPair { int left = 0, slot[2] = {-1, -1}; double score[2] = {-1, -1}; std::vector<int> sign; int words[2][LAST]; double part[2][8] = {}; unsigned long long used[2] = {0, 0}, moved[2] = {0, 0}; };

static int play_last(Device& dev, const std::vector<std::string>& words, const std::string& starts_path, const std::vector<float>& tail, u32 nodes, const std::string& stop_file) {
    std::map<std::string, std::string> o;
    int values[TUNED];
    for (int i = 0; i < TUNED; i++) values[i] = TUNE[i].start;
    for (const std::string& w : words) {
        const size_t e = w.find('=');
        if (e == std::string::npos) { fprintf(stderr, "unknown word: %s\n", w.c_str()); return 2; }
        const std::string k = w.substr(0, e), v = w.substr(e + 1);
        bool known = false;
        for (int i = 0; i < TUNED; i++) if (k == std::string("start.") + TUNE[i].name) { values[i] = std::stoi(v); known = true; }
        for (const char* n : {"mode", "log", "pairs", "A", "B", "skip", "dirs", "use", "c", "rate", "base", "judge", "judgeby", "scale", "seed", "dump", "dumped", "every", "seconds", "end"}) known |= k == n;
        if (!known) { fprintf(stderr, "unknown word: %s\n", w.c_str()); return 2; }
        o[k] = v;
    }
    auto num = [&](const char* k, double d) { return o.count(k) ? std::stod(o[k]) : d; };
    const bool tune = o["mode"] == "tune", judge = tune && num("judge", 1) != 0;
    const int pairs = (int)num("pairs", 0), skip = (int)num("skip", 0), use = (int)num("use", 2), dumped = (int)num("dumped", 0);
    const double c = num("c", 0), rate = num("rate", 0), K = num("scale", 160), every = num("every", 60), seconds = num("seconds", 0);
    const u64 seed = (u64)num("seed", 1);
    auto starts = read_starts(starts_path.c_str());
    if ((!tune && o["mode"] != "match") || o["log"].empty() || pairs < 1 || (int)starts.size() < skip + pairs || (tune && (use < 1 || c <= 0 || rate < 0))) { fprintf(stderr, "mode, log, pairs, enough openings; a tune also use, c and rate\n"); return 2; }
    typedef std::vector<double> Layer;  // in the net's own unit
    Layer own(LAST);
    for (int b = 0; b < 8; b++) for (int i = 0; i < 33; i++) own[b * 33 + i] = tail[(size_t)b * rn::TAIL + rn::TAIL - 33 + i];
    auto read = [&](const std::string& path, Layer& l) {
        if (path.empty() || path == "net") { l = own; return true; }
        std::ifstream in(path);
        l.assign(LAST, 0);
        for (double& x : l) { if (!(in >> x) || std::abs(x) > 32767) return false; x /= 8192; }
        double more; return !(in >> more);
    };
    Layer base, set[2], judge_by;
    if (!read(o["judgeby"], judge_by) || !read(tune ? o["base"] : "net", base) || (!tune && (!read(o["A"], set[0]) || !read(o["B"], set[1])))) { fprintf(stderr, "a layer is 264 whole numbers\n"); return 2; }
    struct Dir { int bucket; double d[33]; };
    std::vector<Dir> dirs;
    if (tune) {
        std::ifstream in(o["dirs"]);
        for (std::string line; std::getline(in, line);) { std::istringstream w(line); Dir d; int k; if (!(w >> d.bucket >> k)) continue; for (double& x : d.d) if (!(w >> x)) return 2; if (k < use) dirs.push_back(d); }
        if ((int)dirs.size() != 8 * use) { fprintf(stderr, "%zu directions, not %d\n", dirs.size(), 8 * use); return 2; }
    }
    const int D = (int)dirs.size();
    std::vector<double> t(D, 0.0), mean(D, 0.0), grad(D, 0.0), grad2(D, 0.0), whole(D, 0.0), whole2(D, 0.0);
    int applied = 0, averaged = 0;
    std::set<int> known;
    // the same in the engine's own runner (rustduck src/lastgames.rs), so that logs of both can go into one tune
    auto signs = [&](int pair) { const u64 r = mix64(seed * 0x9E3779B97F4A7C15ull + (u64)pair + 1); std::vector<int> s(D); for (int j = 0; j < D; j++) s[j] = mix64(r + (u64)j) >> 40 & 1 ? 1 : -1; return s; };
    auto layer = [&](const std::vector<double>& at, const std::vector<int>* s, int side) {
        Layer l = base;
        for (int j = 0; j < D; j++) { const double x = at[j] + (s ? (side ? -c : c) * (*s)[j] : 0.0); for (int i = 0; i < 33; i++) l[dirs[j].bucket * 33 + i] += x * dirs[j].d[i]; }
        return l;
    };
    // y: what the plus player gained, by bucket; score: its score less 1/2
    auto apply = [&](int pair, const double* y, double score) {
        const std::vector<int> s = signs(pair);
        for (int j = 0; j < D; j++) {
            const double a = y[dirs[j].bucket], b = score;
            grad[j] += s[j] * a; grad2[j] += a * a; whole[j] += s[j] * b; whole2[j] += b * b;
            t[j] += rate * s[j] * (judge ? a : b);
        }
        applied++; known.insert(pair);
        if (applied > pairs / 2) { averaged++; for (int j = 0; j < D; j++) mean[j] += (t[j] - mean[j]) / averaged; }
    };
    std::vector<double> all_scores(2 * (size_t)pairs, -1.0);
    {
        std::ifstream in(o["log"]);
        for (std::string line; std::getline(in, line);) {  // P pair score score, then 8 parts, and a full stop: only whole lines
            std::istringstream w(line);
            std::string tag, end; int pair; double a, b, y[8];
            if (!(w >> tag) || tag != "P" || !(w >> pair >> a >> b)) continue;
            bool ok = true; for (double& x : y) ok &= (bool)(w >> x);
            if (!ok || !(w >> end) || end != "." || pair < 0 || pair >= pairs || known.count(pair)) continue;
            all_scores[2 * pair] = a; all_scores[2 * pair + 1] = b;
            apply(pair, y, (a + b) / 2 - 0.5);
        }
        if (applied) fprintf(stderr, "going on after %d pairs\n", applied);
    }
    FILE* log = fopen(o["log"].c_str(), "a");
    FILE* dump = o["dump"].empty() ? nullptr : fopen(o["dump"].c_str(), "wb");
    if (!log) { fprintf(stderr, "cannot write %s\n", o["log"].c_str()); return 1; }
    fprintf(log, "# start: %d of %d pairs done, %u nodes a move, %d games at once;", applied, pairs, nodes, dev.count);
    for (auto& w : words) fprintf(log, " %s", w.c_str());
    fprintf(log, "\n");
    // layers on the card: slot 0 the judge's, 1 and 2 a match's players, else two a pair in play
    const int slots = tune ? 2 * (dev.count / 2 + 66) + 1 : 3;
    if (slots > 65000) { fprintf(stderr, "too many games at once\n"); return 2; }
    float* card = (float*)gpu_alloc((size_t)slots * LAST * 4);
    float* mine = (float*)Device::pinned((size_t)slots * LAST * 4);
    dev.nets.last = card;
    auto put = [&](int slot, const Layer& l, int* words) {  // as a net file would hold it
        for (int i = 0; i < LAST; i++) { const int w = std::min(std::max((int)std::lround(l[i] * 8192), -32768), 32767); mine[(size_t)slot * LAST + i] = (float)w / 8192.0f; if (words) words[i] = w; }
        cudaMemcpyAsync(card + (size_t)slot * LAST, mine + (size_t)slot * LAST, LAST * 4, cudaMemcpyHostToDevice);
    };
    put(0, judge_by, nullptr);
    if (!tune) for (int p = 0; p < 2; p++) put(1 + p, set[p], nullptr);
    std::vector<int> free_slots;
    if (tune) for (int i = slots; --i > 0;) free_slots.push_back(i);
    Params* par = (Params*)Device::pinned(sizeof(Params));
    set_params(*par, values);
    par->limit = dev.g.node_limit; par->soft = dev.g.soft_limit; par->rule = dev.g.soft_rule;
    Params* par_card = (Params*)gpu_alloc(sizeof(Params));
    cudaMemcpyAsync(par_card, par, sizeof(Params), cudaMemcpyHostToDevice);
    dev.g.par = par_card;
    std::vector<int> todo;
    for (int k = 0; k < pairs; k++) if (!known.count(k)) todo.push_back(k);
    std::map<int, LastPair> live;
    std::vector<LastSeat> seats;
    std::vector<Job> jobs;
    size_t at = 0; int next = 0, playing = 0, games = 0, written = 0;
    unsigned long long total = 0, judged_nodes = 0, plies = 0, over = 0, judged = 0, used[2] = {0, 0}, moved[2] = {0, 0};
    const auto begin = RawClock::now();
    auto deal = [&](int lane) {
        if (next == 2) { at++; next = 0; }
        if (at >= todo.size()) return false;
        const int k = todo[at];
        if (!next) {
            if (tune && free_slots.size() < 2) return false;
            LastPair& p = live[k];
            p.left = 2;
            if (tune) {
                p.sign = signs(k);
                for (int side = 0; side < 2; side++) { p.slot[side] = free_slots.back(); free_slots.pop_back(); put(p.slot[side], layer(t, &p.sign, side), p.words[side]); }
            } else for (int side = 0; side < 2; side++) p.slot[side] = 1 + side;
        }
        LastSeat s{Game(starts[skip + k]), {}, k, next, {0, 0}, last_bucket(starts[skip + k]), 0, false, {}};
        s.game.adjudicate = true;
        next++;
        if (lane < (int)seats.size()) seats[lane] = std::move(s); else seats.push_back(std::move(s));
        return true;
    };
    auto finish = [&](LastSeat& s) {
        LastPair& p = live[s.pair];
        const double white = s.game.outcome == WhiteWin ? 1 : s.game.outcome == BlackWin ? 0 : 0.5;  // even games: plus, or A, is White
        p.score[s.index] = s.index ? 1 - white : white;
        if (judge) {
            double before = 0.5; int b = last_bucket(s.game.start);
            for (const Entry& e : s.entries) { p.part[s.index][b] = (s.index ? -1 : 1) * (e.value - before); before = e.value; b = e.bucket; }
            // the opening's own value is the same in both games and falls out of their mean
            p.part[s.index][b] = (s.index ? -1 : 1) * (white - before);
        }
        games++;
        if (dump && written < dumped) {
            const u32 head[4] = {(u32)(skip + s.pair), (u32)s.index, (u32)s.game.trace.size(), nodes};
            fwrite(&s.game.start, sizeof(Pos), 1, dump); fwrite(head, sizeof head, 1, dump);
            for (int i = 0; i < 2; i++) fwrite(values, sizeof values, 1, dump);
            fwrite(s.game.trace.data(), sizeof(SearchResult), s.game.trace.size(), dump); fflush(dump); written++;
        }
        if (--p.left) return;
        double y[8];
        for (int b = 0; b < 8; b++) y[b] = (p.part[0][b] + p.part[1][b]) / 2;
        all_scores[2 * s.pair] = p.score[0]; all_scores[2 * s.pair + 1] = p.score[1];
        apply(s.pair, y, (p.score[0] + p.score[1]) / 2 - 0.5);
        for (int k = 0; k < 2; k++) { used[k] += p.used[k]; moved[k] += p.moved[k]; if (tune) free_slots.push_back(p.slot[k]); }
        fprintf(log, "P %d %g %g", s.pair, p.score[0], p.score[1]);
        for (double x : y) fprintf(log, " %.5f", x);
        fprintf(log, " .\n");
        if (tune && applied % 100 == 0) { fprintf(log, "# T %d", applied); for (double x : t) fprintf(log, " %.3f", x); fprintf(log, "\n"); }
        fflush(log);
        live.erase(s.pair);
    };
    auto fill = [&](Job& j, const LastSeat& s, const BPos& root, int have) {
        j.root = root;
        const int n = std::min(have, RG_GAME);
        for (int i = 0; i < n; i++) j.keys[i] = s.keys[have - n + i];
        j.nkeys = n; j.spent = 0;
    };
    auto submit = [&](int lane) {
        LastSeat& s = seats[lane];
        Job j;
        j.lane = lane;
        if (!s.judging) {
            s.game.prepare(300);
            if (s.game.outcome == Illegal) { fprintf(stderr, "an illegal move\n"); exit(1); }
            if (s.game.outcome == Playing) {
                const int b = last_bucket(s.game.pos);
                if (b < s.bucket) { if (judge) s.entries.push_back({packed(s.game.pos), (int)s.keys.size(), b, s.game.pos.stm, 0}); s.bucket = b; }
                const int player = s.game.pos.stm ^ (s.index & 1);
                fill(j, s, packed(s.game.pos), (int)s.keys.size());
                j.count = ++s.moves[player];
                j.who = player | live[s.pair].slot[player] << 16;
                jobs.push_back(j);
                return true;
            }
            s.judging = true;
        }
        if (s.judged < s.entries.size()) {
            const Entry& e = s.entries[s.judged];
            fill(j, s, e.root, e.keys);
            j.count = 1; j.who = 0;  // empty tables, the net's own last layer
            jobs.push_back(j);
            return true;
        }
        finish(s);
        return false;
    };
    std::vector<int> idle;
    for (int l = dev.count; l--;) idle.push_back(l);
    std::vector<Done> done;
    double told = 0, since = 0; unsigned long long from = 0; bool stopped = false;
    for (;;) {
        while (!idle.empty()) {
            const int lane = idle.back();
            if (lane > (int)seats.size() || !deal(lane)) break;
            idle.pop_back();
            if (submit(lane)) playing++; else { idle.push_back(lane); }
        }
        if (!playing) break;
        dev.run(jobs, done);
        jobs.clear();
        for (const Done& d : done) {
            LastSeat& s = seats[d.lane];
            over += d.overflow == 1 || d.overflow == 2;
            total += d.r.nodes;
            if (s.judging) {
                Entry& e = s.entries[s.judged++];
                e.value = 1 / (1 + std::exp(-(e.stm ? -d.r.score : d.r.score) / K));
                judged++; judged_nodes += d.r.nodes;
            } else {
                const int player = s.game.pos.stm ^ (s.index & 1);
                LastPair& p = live[s.pair];
                p.used[player] += d.r.nodes; p.moved[player]++; plies++;
                s.keys.push_back(packed(s.game.pos).key);
                s.game.play({unpacked(s.game.pos, d.r.move), d.r.score, d.r.nodes, d.r.depth});
            }
            if (submit(d.lane)) continue;
            playing--;
            idle.push_back(d.lane);
        }
        const double now = seconds_since(begin);
        if (now - told > every) {
            told = now;
            const unsigned long long open = dev.open_nodes();
            const double at_open = seconds_since(begin);
            if (since == 0) { since = at_open; from = total + open; }
            else fprintf(stderr, "exact %.3f M nodes/s from %.0f s to %.0f s\n", (total + open - from) / (at_open - since) / 1e6, since, at_open);
            fprintf(stderr, "%.0fs: %d games running, %d done, %d pairs applied, overflows %llu\n", now, playing, games, applied, over);
            if (seconds && now > seconds) { stopped = true; break; }
            if (!stop_file.empty()) if (FILE* f = fopen(stop_file.c_str(), "r")) { fclose(f); stopped = true; break; }
        }
    }
    const double took = seconds_since(begin);
    printf("%s: %d games in %.0fs, %.3f M nodes/s, %llu plies, %llu judged positions (%.1f%% of the nodes), %llu overflows\n", stopped ? "STOPPED" : tune ? "TUNE OVER" : "MATCH OVER", games, took, total / took / 1e6, plies, judged,
           100.0 * judged_nodes / std::max(total, 1ull), over);
    printf("average nodes a move: %s %.0f, %s %.0f\n", tune ? "plus" : "A", (double)used[0] / std::max(moved[0], 1ull), tune ? "minus" : "B", (double)used[1] / std::max(moved[1], 1ull));
    if (!tune) printf("MATCH %s\n", stopped ? first_pairs(all_scores).c_str() : elo_line(all_scores, pairs).c_str());
    else {
        const double n = std::max(applied, 1);
        printf("bucket direction     end    mean   z by part   z by result   (engine units; z of the slope over the whole tune)\n");
        for (int j = 0; j < D; j++) printf("%d %d %8.3f %8.3f %8.2f %8.2f\n", dirs[j].bucket, j % use, t[j], mean[j], grad[j] / std::sqrt(std::max(grad2[j], 1e-9)), whole[j] / std::sqrt(std::max(whole2[j], 1e-9)));
        (void)n;
        if (!stopped) {
            const Layer l = layer(mean, nullptr, 0);
            const std::string path = o.count("end") ? o["end"] : o["log"] + ".layer";
            FILE* f = fopen(path.c_str(), "w");
            for (int i = 0; f && i < LAST; i++) fprintf(f, "%d%c", std::min(std::max((int)std::lround(l[i] * 8192), -32768), 32767), i % 33 == 32 ? '\n' : ' ');
            if (f) fclose(f);
            printf("the tuned layer is in %s\n", path.c_str());
        }
    }
    fclose(log); if (dump) fclose(dump);
    return 0;
}
