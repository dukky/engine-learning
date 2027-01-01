#!/usr/bin/env python3
"""Why were games lost to Rustduck? Side B (ours) of tc_match.py records.

usage: why.py OUT.json SIMS MAXGAMES games-*.jsonl      (CPUS, OURS, RD as in settle.py; SIMS: about what our engine had a move)
1. Rustduck (1,000,000 nodes) scores every position with us to move. Lost between our last turn at -150 or better (the openings are unbalanced: with
   -60 and -200 19 of 27 games counted as bad from the start) and the first after it from which on it stays at -350 or worse; "one move" if a single move in that stretch cost 150 or more, else "slide"; phase by pieces.
2. The worst move m of that stretch against Rustduck's choice b there: our own search of SIMS nodes after b and after m, and our root search.
   unseen: our own search likes b better than m once it looks there (policy or exploration kept it from looking);
   tactics: our search prefers m, and Rustduck sees the harm of m (half of it) within 30,000 nodes;
   judgement: our search prefers m, and it takes Rustduck more.
"""
import collections, json, math, os, re, sys
import chess
from settle import E, over, CPUS
out, sims, most, *files = sys.argv[1:]; sims, most = int(sims), int(most)
rd = lambda c: E(os.environ["RD"], c)
ours = lambda c: E(os.environ["OURS"], c, {"MCTS_THREADS": "1", "MCTS_CONVERT": "0", "MCTS_EARLYSTOP": "0"})
G = [r for f in files for r in map(json.loads, open(f)) if r["res_a"] == 1.0][:most]
T = []
for k, r in enumerate(G):
    b = chess.Board(r["start"][4:]); us = chess.BLACK if r["a_white"] else chess.WHITE
    for i, m in enumerate(r["moves"]):
        if b.turn == us: T.append((k, i, sum(chess.popcount(b.pieces_mask(p, c)) for p in (2, 3, 4, 5) for c in (True, False)), b.san(chess.Move.from_uci(m))))
        b.push_uci(m)
P = lambda k, n, *more: f"position {G[k]['start']} moves " + " ".join([*G[k]["moves"][:n], *more]) if n or more else f"position {G[k]['start']}"
clip = lambda v: max(-1000, min(1000, v)); pts = lambda v: 50 * (1 + math.tanh(v / 297))
A = json.load(open(out + ".scores")) if os.path.exists(out + ".scores") else over(T, rd, lambda e, t: e.go(P(t[0], t[1]), 1000000))
json.dump(A, open(out + ".scores", "w"))
R = []
for k, r in enumerate(G):
    rows = [(t[1], clip(a[1]), a[0], t[2], t[3]) for t, a in zip(T, A) if t[0] == k]; s = [x[1] for x in rows] + [-1000]
    ok = [i for i, x in enumerate(s) if x >= -150]
    if not ok: R.append({"game": k, "kind": "bad from the start"}); continue
    t0 = ok[-1]; t1 = next(i for i in range(t0 + 1, len(s)) if all(x <= -350 for x in s[i:]))
    d, i = max((s[i] - s[i + 1], i) for i in range(t0, t1)); n = rows[min(t1, len(rows) - 1)][3]
    R.append({"game": k, "kind": "one move" if d >= 150 else "slide", "phase": "many pieces (9+)" if n >= 9 else "middle (5-8)" if n >= 5 else "endgame (0-4)", "turns": t1 - t0, "ply": rows[i][0], "drop": d, "before": s[i], "b": rows[i][2], "m": G[k]["moves"][rows[i][0]], "san": rows[i][4]})
W = [x for x in R if "ply" in x and x["b"] != x["m"]]
look = lambda e, x: (-e.go(P(x["game"], x["ply"], x["b"]), sims)[1], -e.go(P(x["game"], x["ply"], x["m"]), sims)[1], e.go(P(x["game"], x["ply"]), sims), e.go(P(x["game"], x["ply"]), 4 * sims)[0])
for x, (vb, vm, root, big) in zip(W, over(W, ours, look)): x.update(ours_b=vb, ours_m=vm, ours_root=root[1], again=root[0], big=big)
def harm(e, x):
    f = lambda n: [-e.go(P(x["game"], x["ply"], y), n)[1] for y in (x["b"], x["m"])]
    full = f(3000000); need = None
    for n in (1000, 3000, 10000, 30000, 100000, 300000, 1000000):
        v = f(n)
        if pts(clip(v[0])) - pts(clip(v[1])) >= (pts(clip(full[0])) - pts(clip(full[1]))) / 2 > 0: need = n; break
    return full, need
for x, (full, need) in zip(W, over(W, rd, harm)):
    x.update(rd_b=full[0], rd_m=full[1], need=need)
    x["why"] = "not a mistake at 3M nodes" if full[0] - full[1] < 30 else "unseen" if x["ours_b"] > x["ours_m"] else "tactics" if need and need <= 30000 else "judgement"
json.dump(R, open(out, "w"), indent=0)
n = len(R); C = lambda k, v=R: dict(collections.Counter(x[k] for x in v if k in x).most_common())
print(f"{n} lost games: {C('kind')}; phase {C('phase')}; turns from level to lost, median {sorted(x['turns'] for x in R if 'turns' in x)[len(W) // 2]}")
print(f"the worst move of each ({len(W)}): {C('why')}; median drop {sorted(x['drop'] for x in W)[len(W) // 2]}; played again from an empty tree the same move {sum(x['again'] == x['m'] for x in W)}, Rustduck's {sum(x['again'] == x['b'] for x in W)}; with 4 times the nodes the same {sum(x['big'] == x['m'] for x in W)}, Rustduck's {sum(x['big'] == x['b'] for x in W)}")
print("nodes Rustduck needs to see half the harm:", dict(sorted(collections.Counter(str(x["need"]) for x in W).items())))
for x in W: print(x["game"], x["phase"], x["kind"], x["san"], "->", x["b"], "Rustduck", x["rd_b"], x["rd_m"], "ours", x["ours_b"], x["ours_m"], "root", x["ours_root"], x["why"], "needs", x["need"])
