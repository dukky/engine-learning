#!/usr/bin/env python3
"""After why.py: from our mistake on, play Rustduck's best line and look where our own search comes to see the harm, and whether it had looked at the
moves that lead there.   usage: walk.py WHY.json NODES PLIES games.jsonl ...   (CPUS, OURS, RD as in settle.py)
For each ply: Rustduck's value and ours for our side (points of 100), and the share of our search's visits that Rustduck's next move got."""
import json, math, os, sys
import chess
from settle import E, over
f, nodes, plies, *files = sys.argv[1:]; nodes, plies = int(nodes), int(plies)
R = [x for x in json.load(open(f)) if x.get("why") in ("unseen", "tactics", "judgement")]
G = [r for g in files for r in map(json.loads, open(g)) if r["res_a"] == 1.0]
pts = lambda v, s: 50 * (1 + math.tanh(v / s)); C = []
def look(c):
    class Two: pass
    t = Two(); t.rd = E(os.environ["RD"], c); t.us = E(os.environ["OURS"], c, {"MCTS_THREADS": "1", "MCTS_CONVERT": "0", "MCTS_EARLYSTOP": "0", "MCTS_EDGES": "1"}); t.end = lambda: (t.rd.end(), t.us.end()); return t
def one(t, x):
    g = G[x["game"]]; mv = [*g["moves"][:x["ply"]], x["m"]]; b = chess.Board(g["start"][4:]); [b.push_uci(m) for m in mv]; row = []
    for j in range(plies):
        if b.is_game_over(): break
        p = f"position {g['start']} moves " + " ".join(mv); r, v = t.rd.go(p, 1000000); sign = -1 if j % 2 == 0 else 1
        t.us.ask("ucinewgame\nisready", "readyok"); o = t.us.ask(f"{p}\ngo nodes {nodes}", "bestmove"); cp = int(o.rsplit(" score cp ", 1)[1].split()[0])
        e = {a.split(":")[0]: int(a.split(":")[1]) for a in (o.split("info string edges ")[1].split("\n")[0].split() if "info string edges" in o else [])}
        row.append((round(pts(sign * v, 297)), round(pts(sign * cp, 250)), r, round(e.get(r, 0) / max(1, sum(e.values())), 3))); b.push_uci(r); mv.append(r)
    return row
W = over(R, look, one); see, low = [], []
for x, row in zip(R, W):
    k = next((j for j, (a, u, *_) in enumerate(row) if u - a <= 10), None); before = [s for j, (*_, s) in enumerate(row[:k if k is not None else len(row)]) if j % 2 == 0]
    see.append(k); low.append(min(before) if before else None)
    print(x["game"], x["why"], x["san"], "seen after", k, "| Rustduck ours next share:", "; ".join(f"{a} {u} {m} {s}" for a, u, m, s in row))
print("plies until ours is within 10 points of Rustduck's:", sorted(-1 if k is None else k for k in see), "(-1: not within", plies, ")")
print("smallest share of visits that a move of theirs on the way had:", sorted(l for l in low if l is not None))
