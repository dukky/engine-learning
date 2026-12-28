// The order of the walkers' steps in the staged form, from a recorded search (check --trace of a program cut with --staged): a round goes over all steps once,
// a game takes those it needs as long as each stands behind the one before, and one that leaves for another part comes back in a later round.
// A step costs its time as soon as one of the warp's games takes it. Steps may stand more than once.
//   order2 TRACE STAGED.h COSTS|- GAMES_A_WARP OUT.json [CLONES] [START.json|-] [W_WALK|W_MOVES]    (the makers of moves need an order as well: 8 games a warp)
//      COSTS: lines "step cycles", as in the profile of a -DRG_WPROF build
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <vector>
using namespace std;
int main(int argc, char** argv) {
    ifstream f(argv[1], ios::binary); string line; getline(f, line);
    vector<string> name; { istringstream s(line); for (string x; s >> x;) name.push_back(x); }
    const int n = name.size(), G = atoi(argv[4]); const size_t most = argc > 6 ? atoi(argv[6]) : 12;
    vector<char> mine(n);
    { ifstream h(argv[2]); string all((istreambuf_iterator<char>(h)), {}), names, parts; smatch m;
      regex_search(all, m, regex("GEN_NAMES \\{([^}]*)\\}")); names = m[1]; regex_search(all, m, regex("GEN_PARTS \\{([^}]*)\\}")); parts = m[1];
      istringstream a(names), b(parts); string x, y; while (getline(a, x, ',') && getline(b, y, ',')) { x.erase(remove_if(x.begin(), x.end(), [](char c) { return c == '"' || c == ' '; }), x.end());
        for (int i = 0; i < n; i++) if (name[i] == x) mine[i] = y.find(argc > 8 ? argv[8] : "W_WALK") != string::npos; } }
    vector<double> cost(n, 150); for (int i = 0; i < n; i++) { if (name[i].substr(0, 3) == "op_") cost[i] = 900; if (name[i] == "RET") cost[i] = 900; if (name[i] == "op_enter") cost[i] = 600; if (name[i] == "op_gen") cost[i] = 6000; if (name[i] == "op_score" || name[i] == "op_retain" || name[i] == "op_gives_check" || name[i] == "op_any_special") cost[i] = 2500; }
    if (strcmp(argv[3], "-")) { ifstream c(argv[3]); string a; double x; while (c >> a >> x) for (int i = 0; i < n; i++) if (name[i] == a) cost[i] = x; }
    vector<unsigned char> t; vector<char> fresh; vector<char> used(n); long nodes = 0; bool away = true;  // fresh: the game has been elsewhere before this step
    for (char c; f.get(c) && t.size() < 400000;) { const int s = (unsigned char)c; if (s >= n) continue; if (!mine[s]) { away = true; continue; } t.push_back(s); fresh.push_back(away); away = false; used[s] = 1; nodes += name[s] == "op_enter"; }
    double rounds = 0, length = 0;
    auto judge = [&](const vector<int>& o) {
        const int m = o.size(); static vector<vector<short>> next; next.assign(n, vector<short>(m + 1, -1));
        for (int s = 0; s < n; s++) { int k = -1; for (int i = m - 1; i >= 0; i--) { if (o[i] == s) k = i; next[s][i] = k; } }
        vector<double> at(m); long P = 0; size_t i = 0;
        while (i < t.size()) { P++; int p = 0; bool first = true; while (i < t.size() && (first || !fresh[i])) { const int k = next[t[i]][p]; if (k < 0) break; at[k]++; p = k + 1; i++; first = false; } }
        double T = 60; for (int k = 0; k < m; k++) T += 8 + cost[o[k]] * (1 - pow(1 - at[k] / P, G));
        rounds = (double)P / nodes; length = T;
        return rounds * T / G;
    };
    vector<int> best; double score = 1e18; mt19937 r(1);
    const int only = getenv("SEED") ? atoi(getenv("SEED")) : -1;
    for (int seed = 0; seed < 6; seed++) {
        if (only >= 0 && seed != only) continue;
        r.seed(seed + 1);
        vector<int> o; for (int i = 0; i < n; i++) if (used[i]) o.push_back(i);
        if (seed) shuffle(o.begin(), o.end(), r);  // the first try starts from the order of the rules
        if (argc > 7 && strcmp(argv[7], "-")) { ifstream g(argv[7]); string all((istreambuf_iterator<char>(g)), {}); vector<int> p; smatch m; for (auto b = all.cbegin(); regex_search(b, all.cend(), m, regex("\"S_(\\w+)\"")); b = m[0].second) for (int k = 0; k < n; k++) if (name[k] == m[1] && used[k]) p.push_back(k);
            for (int k : o) if (!count(p.begin(), p.end(), k)) p.push_back(k); o = p; }
        size_t base = 0; for (char u : used) base += u; double now = judge(o), heat = now * 0.02;
        for (long k = 0; k < 120000; k++, heat *= 0.9999) {
            vector<int> x = o; const int what = r() % 10;
            if (what < 3) {  // a run of neighbours to another place: what follows on each other has to move together
                const int i = r() % x.size(), l = 2 + r() % 8; if (i + l > (int)x.size()) continue;
                vector<int> run(x.begin() + i, x.begin() + i + l); x.erase(x.begin() + i, x.begin() + i + l); x.insert(x.begin() + r() % (x.size() + 1), run.begin(), run.end());
            } else if (what < 7) { const int i = r() % x.size(), s = x[i]; x.erase(x.begin() + i); x.insert(x.begin() + r() % (x.size() + 1), s); }
            else if (what < 9) { if (x.size() >= base + most) continue; const int s = x[r() % x.size()]; if (cost[s] > 500) continue; x.insert(x.begin() + r() % (x.size() + 1), s); }
            else { const int i = r() % x.size(); if (count(x.begin(), x.end(), x[i]) < 2) continue; x.erase(x.begin() + i); }
            const double v = judge(x);
            if (v < now || exp((now - v) / heat) * 4294967296.0 > r()) { o = x; now = v; }
            if (now < score) { score = now; best = o; }
        }
        fprintf(stderr, "try %d: %.0f\n", seed, now);
    }
    judge(best); printf("%zu places, %.2f rounds a node, a round %.0f cycles, %.0f cycles a node and game\n", best.size(), rounds, length, score);
    ofstream j(argv[5]); j << "["; for (size_t i = 0; i < best.size(); i++) j << (i ? ", " : "") << "\"S_" << name[best[i]] << "\""; j << "]\n";
}
