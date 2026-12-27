// The order of the steps in a pass, chosen by replaying a recorded search (check --trace) under a model of the card: a pass goes over all steps once and a
// step costs its time as soon as one of a warp's 32 games takes it. Steps may stand twice. Fewer passes a node against longer passes.
//   order TRACE COSTS|- PASSES OUT.json [CLONES] [START.json]      COSTS: lines "step cycles" (parts of card profiles); others get a guess
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>
using namespace std;
int main(int argc, char** argv) {
    ifstream f(argv[1], ios::binary); string line; getline(f, line);
    vector<string> name; { istringstream s(line); for (string x; s >> x;) name.push_back(x); }
    string t((istreambuf_iterator<char>(f)), {}); t.erase(remove_if(t.begin(), t.end(), [&](char c) { return (unsigned char)c >= name.size(); }), t.end()); if (t.size() > 400000) t.resize(200000);
    const int n = name.size(), B = atoi(argv[3]); const size_t most = argc > 5 ? atoi(argv[5]) : 20;
    const bool plain = !strcmp(argv[2], "-");  // without costs: the first model, in which few passes count for more; the better one on a GTX 1080 Ti
    vector<double> cost(n, plain ? 150 : 1500); vector<char> used(n); int wait = 0; long nodes = 0;
    for (int i = 0; i < n; i++) { if (name[i] == "WAIT") { wait = i; cost[i] = 400; } if (name[i].substr(0, 3) == "op_") cost[i] = 800; if (name[i] == "op_gen") cost[i] = 5000; if (name[i] == "op_pick" || name[i] == "op_enter" || name[i] == "op_score" || name[i] == "RET") cost[i] = 1500; }
    if (strcmp(argv[2], "-")) { ifstream c(argv[2]); string a; double x; while (c >> a >> x) for (int i = 0; i < n; i++) if (name[i] == a) cost[i] = x; }
    int enter = find(name.begin(), name.end(), "op_enter") - name.begin();
    for (unsigned char c : t) { used[c] = 1; nodes += c == enter; }
    double passes = 0, launches = 0, length = 0;
    const double empty = plain ? 12 : 200, ask = 30;  // cycles of a step nobody takes, and of the question that spares a whole group of five its steps
    vector<char> wide(n); for (int i = 0; i < n; i++) wide[i] = name[i] == "op_gen" || name[i] == "op_score";
    auto judge = [&](const vector<int>& o) {
        const int m = o.size(); static vector<vector<short>> next; next.assign(n, vector<short>(m + 1, -1));
        for (int s = 0; s < n; s++) { int k = -1; for (int i = m - 1; i >= 0; i--) { if (o[i] == s) k = i; next[s][i] = k; } }
        vector<double> at(m); long P = 0, La = 0; size_t i = 0;
        while (i < t.size()) {
            La++;
            bool stop = false;
            for (int b = 0; b < B && !stop && i < t.size(); b++) {
                P++; int p = 0;
                while (i < t.size()) { const int k = next[(unsigned char)t[i]][p]; if (k < 0) break; at[k]++; p = k + 1; i++; if (i < t.size() && (unsigned char)t[i] == wait) { stop = true; break; } }
            }
        }
        double T = 0; for (int k = 0; k < m; k++) T += cost[o[k]] * (1 - pow(1 - at[k] / (La * B), 32));
        if (plain) T += empty * m;
        else for (int k = 0; k < m;) {  // as rulec.py makes the groups
            if (wide[o[k]]) { T += empty; k++; continue; }
            double in = 0; int g = 0; for (; g < 5 && k < m && !wide[o[k]]; g++, k++) in += at[k];
            T += ask + g * empty * (1 - pow(1 - min(1.0, in / (La * B)), 32));
        }
        passes = (double)P / nodes; launches = (double)La / nodes; length = T;
        return launches * B * T / 32;
    };
    vector<int> best; double score = 1e18; mt19937 r(1);
    for (int seed = 0; seed < 4; seed++) {
        vector<int> o; for (int i = 0; i < n; i++) if (used[i] && i != wait) o.push_back(i);
        shuffle(o.begin(), o.end(), r); o.insert(o.begin(), wait);
        if (argc > 6) {  // from a known order
            ifstream g(argv[6]); string a, all; while (getline(g, a)) all += a; vector<int> p;
            for (size_t i = 0; (i = all.find("\"S_", i)) != string::npos;) { const size_t e = all.find('"', i + 1); const string s = all.substr(i + 3, e - i - 3); i = e + 1; for (int k = 0; k < n; k++) if (name[k] == s && used[k]) p.push_back(k); }
            for (int k : o) if (!count(p.begin(), p.end(), k)) p.push_back(k);
            o = p;
        }
        size_t base = 0; for (char u : used) base += u; double now = judge(o); double heat = now * 0.02;
        for (long k = 0; k < 60000; k++, heat *= 0.9998) {
            vector<int> x = o; const int what = r() % 10;
            if (what < 7) { int i = 1 + r() % (x.size() - 1), s = x[i]; x.erase(x.begin() + i); x.insert(x.begin() + 1 + r() % x.size(), s); }
            else if (what < 9) { if (x.size() >= base + most) continue; int s = x[1 + r() % (x.size() - 1)]; if (name[s] == "op_gen" || name[s] == "op_score" || name[s] == "op_order_root") continue; x.insert(x.begin() + 1 + r() % x.size(), s); }
            else { int i = 1 + r() % (x.size() - 1); if (count(x.begin(), x.end(), x[i]) < 2) continue; x.erase(x.begin() + i); }
            const double v = judge(x);
            if (v < now || exp((now - v) / heat) * 4294967296.0 > r()) { o = x; now = v; }
            if (now < score) { score = now; best = o; }
        }
        fprintf(stderr, "try %d: %.0f\n", seed, now);
    }
    judge(best); printf("%zu places for %ld steps, %.3f launches and %.3f passes a node, a pass %.0f cycles, %.0f cycles a node and game\n", best.size(), (long)count(used.begin(), used.end(), 1), launches, passes, length, score);
    ofstream j(argv[4]); j << "["; for (size_t i = 0; i < best.size(); i++) j << (i ? ", " : "") << "\"S_" << name[best[i]] << "\""; j << "]\n";
}
