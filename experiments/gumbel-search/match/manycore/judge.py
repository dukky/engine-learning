#!/usr/bin/env python3
"""judge.py QUALITY.jsonl ENGINE NODES [JOBS]: at home, after step 3: for every position each move that somebody chose is played and searched by ENGINE (Rustduck) with NODES;
prints for each engine and number of threads the mean loss in centipawns against the best of the chosen moves (each capped at 200), and the share of positions with that best move. With 60 positions only large differences mean something."""
import collections, json, os, re, statistics as st, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
Q = [json.loads(l) for l in open(sys.argv[1])]; here = os.path.dirname(os.path.abspath(__file__))
P = [[l for l in g.strip().split("\n") if l.startswith("position")][1] for g in open(here + "/pack/positions.txt" if os.path.exists(here + "/pack") else here + "/positions.txt").read().split("ucinewgame\n") if g.strip()]
def value(x):
    i, m = x; p = P[i] + ("" if " moves " in P[i] else " moves") + " " + m
    e = subprocess.Popen([sys.argv[2]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True); e.stdin.write(f"uci\nsetoption name Hash value 256\nisready\n{p}\ngo nodes {sys.argv[3]}\n"); e.stdin.flush(); cp = None
    for l in e.stdout:
        s = re.search(r"score (cp|mate) (-?\d+)", l)
        if s: cp = int(s[2]) if s[1] == "cp" else (1500 if int(s[2]) > 0 else -1500)
        if l.startswith("bestmove"): break
    e.kill(); e.wait(); return x, 1500 if cp is None else -cp
todo = sorted({(q["pos"], q["move"]) for q in Q})
with ThreadPoolExecutor(int(sys.argv[4]) if len(sys.argv) > 4 else 2) as ex: V = dict(ex.map(value, todo))
best = {i: max(v for (j, _), v in V.items() if j == i) for i, _ in todo}; R = collections.defaultdict(list)
for q in Q: R[q["engine"], q["threads"]].append((min(200, best[q["pos"]] - V[q["pos"], q["move"]]), q["nodes"]))
for k, v in sorted(R.items()):
    L = [x[0] for x in v]; e = 2 * st.stdev(L) / len(L) ** .5 if len(L) > 1 else 0
    print(f"{k[0]:9s} {k[1]:3d} threads: loss {st.mean(L):5.1f} +- {e:.1f} cp, best chosen move {sum(x == 0 for x in L)} of {len(L)}; positions a move {st.mean(x[1] for x in v):,.0f}")
