// What bolder end rules would have done to finished matches (dumps of rdsearch --tune ...dump=FILE, as port/tunereplay.cpp reads them): nodes saved, results
// changed, and above all what they do to the Elo of a match by pairs. endstudy [--old WIN:PLIES:DRAW:PLIES:FROM] [--from I --to J] RULE,RULE,... FILE...
// The games as they were played, to their end by the rule in force (--old), are the truth here. A row a file and rule: nodes left, games ending earlier, results
// changed (of these, by how much A gained or lost, in points of 10,000 games), Elo played on, Elo by the rule, and the difference with its own 95% interval
// from the pairs (the two are the same games, so it is much narrower than either Elo's).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "../chess.h"
#include "rd_board.h"
#include "rd_lane.h"
#include "tune_sets.h"
#include "../rustduck_cpu.h"
#include "../search.h"
#include "../selfplay.h"
struct Sum { double nodes = 0, left = 0; long games = 0, early = 0, changed = 0, late_plies = 0, plies = 0; double points = 0; std::map<std::pair<int, u32>, std::pair<double, double>> pairs; std::map<std::pair<int, u32>, int> seen; };
static double elo(double s) { s = std::min(std::max(s, 1e-6), 1 - 1e-6); return -400 * std::log10(1 / s - 1); }
static void line(const char* who, const std::string& rule, const Sum& t) {
    double n = 0, a = 0, b = 0, dd = 0, aa = 0, d1 = 0;
    for (auto& p : t.pairs) if (t.seen.at(p.first) == 2) { const double x = p.second.first / 2, y = p.second.second / 2; n++; a += x; b += y; aa += x * x; d1 += y - x; dd += (y - x) * (y - x); }
    if (n < 2) return;
    a /= n; b /= n; d1 /= n;
    const double slope = 400 / std::log(10) / (a * (1 - a)), se = std::sqrt(std::max(dd / n - d1 * d1, 0.0) / n), se0 = std::sqrt((aa / n - a * a) / n);
    printf("%-28s %-16s nodes left %.1f%%, %.1f%% end earlier, %ld of %ld results changed (A %+.1f points of 10,000); Elo %+.2f (+-%.1f) by the rule %+.2f, difference %+.2f (+-%.2f)\n", who, rule.c_str(), 100 * t.left / t.nodes,
           100.0 * t.early / t.games, t.changed, t.games, 1e4 * t.points / t.games, elo(a), 1.96 * se0 * slope, elo(b), elo(b) - elo(a), 1.96 * se * slope);
}
int main(int argc, char** argv) {
    EndRule old; old.parse("1200:8:20:16:80");
    std::vector<EndRule> rules;
    std::vector<std::string> files;
    long from = 0, to = 1l << 40;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--old") { if (!old.parse(argv[++i])) return 2; } else if (a == "--from") from = atol(argv[++i]); else if (a == "--to") to = atol(argv[++i]);
        else if (rules.empty()) { std::istringstream w(a); for (std::string x; std::getline(w, x, ',');) { rules.push_back({}); if (!rules.back().parse(x)) return 2; } } else files.push_back(a);
    }
    Game::rule().parse("1000000000:8:-1:16:80");
    std::vector<Sum> all(rules.size());
    for (size_t fi = 0; fi < files.size(); fi++) {
        FILE* f = fopen(files[fi].c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot read %s\n", files[fi].c_str()); return 1; }
        std::vector<Sum> one(rules.size());
        Pos start; long at = 0, odd = 0;
        while (fread(&start, sizeof start, 1, f) == 1) {
            u32 head[4]; int values[2][TUNED];
            if (fread(head, sizeof head, 1, f) != 1 || fread(values, sizeof values, 1, f) != 1) break;
            std::vector<SearchResult> tr(head[2]);
            if (fread(tr.data(), sizeof(SearchResult), tr.size(), f) != tr.size()) break;
            const long k = at++;
            if (k < from || k >= to) continue;
            Game g(start); g.adjudicate = true; g.prepare(1 << 20);
            for (auto& r : tr) { if (g.outcome != Playing) break; g.play(r); g.prepare(1 << 20); }
            int res = g.outcome == WhiteWin ? 1 : g.outcome == BlackWin ? -1 : 0;
            if (g.outcome == Playing) { const int v = old.verdict(tr, tr.size(), start.stm); if (v != EndRule::NOT_YET) res = v; else odd++; }
            if (g.outcome == Illegal) { odd++; continue; }
            const double a_now = head[1] ? (1 - res) / 2.0 : (1 + res) / 2.0;
            double nodes = 0; for (auto& r : tr) nodes += r.nodes;
            for (size_t j = 0; j < rules.size(); j++) {
                size_t n = 1; int v = EndRule::NOT_YET;
                while (n < tr.size() && (v = rules[j].verdict(tr, n, start.stm)) == EndRule::NOT_YET) n++;
                double left = nodes, a = a_now;
                if (v != EndRule::NOT_YET) { left = 0; for (size_t i = 0; i < n; i++) left += tr[i].nodes; a = head[1] ? (1 - v) / 2.0 : (1 + v) / 2.0; }
                for (Sum* t : {&one[j], &all[j]}) {
                    t->nodes += nodes; t->left += left; t->games++; t->early += v != EndRule::NOT_YET; t->changed += a != a_now; t->points += a - a_now; t->plies += tr.size();
                    auto& p = t->pairs[{(int)fi, head[0]}]; p.first += a_now; p.second += a; t->seen[{(int)fi, head[0]}]++;
                }
            }
        }
        fclose(f);
        const std::string name = files[fi].substr(files[fi].rfind('/') + 1);
        printf("%s: %ld games, %.1f plies each, %ld with no end\n", name.c_str(), one[0].games, (double)one[0].plies / std::max(one[0].games, 1l), odd);
        for (size_t j = 0; j < rules.size(); j++) line(name.substr(0, 28).c_str(), rules[j].text(), one[j]);
    }
    if (files.size() > 1) for (size_t j = 0; j < rules.size(); j++) line("ALL", rules[j].text(), all[j]);
}
