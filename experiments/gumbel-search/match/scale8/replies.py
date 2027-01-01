#!/usr/bin/env python3
"""Question 96: do we overlook the replies that punish our mistakes, or any good reply?

usage: replies.py OUT.jsonl PLIES NODES SIMS WHY.json=GAMES.jsonl ...     env: CPUS, RD, OURS (the build), NETS "old=FILE new=FILE"
Mistakes: the worst moves why.py found. Controls: two for each, moves of ours from the same games that Rustduck approves (within 8 centipawns of
its choice at NODES and again at 3 times NODES) in the same phase, before the game was lost (-150 or better).
After each move Rustduck's best line is played PLIES on. At each reply of the opponent on it: our root search of NODES with each net gives prior
and share of visits of Rustduck's reply, and our favourite; the reply is IMPORTANT if our favourite there is worth 5 points of 100 less (by Rustduck).
SIMS: the root search for what we play at the mistakes, with each net.
"""
import collections, json, math, os, random, sys
import chess
from settle import E, over
out, plies, nodes, sims, *sets = sys.argv[1:]; plies, nodes, sims = int(plies), int(nodes), int(sims)
nets = dict(x.split("=") for x in os.environ["NETS"].split()); pts = lambda v: 50 * (1 + math.tanh(v / 297)); random.seed(96)
phase = lambda b: (lambda n: "many" if n >= 9 else "middle" if n >= 5 else "endgame")(sum(chess.popcount(b.pieces_mask(p, c)) for p in (2, 3, 4, 5) for c in (True, False)))
class Both:
    def __init__(s, c):
        s.rd = E(os.environ["RD"], c); s.us = {n: E(os.environ["OURS"], c, {"MCTS_THREADS": "1", "MCTS_CONVERT": "0", "MCTS_EARLYSTOP": "0", "MCTS_EDGES": "2", "MCTS_NET": f}) for n, f in nets.items()}
    def end(s): s.rd.end(); [e.end() for e in s.us.values()]
    def see(s, p, n):
        r = {}
        for k, e in s.us.items():
            e.ask("ucinewgame\nisready", "readyok"); o = e.ask(f"{p}\ngo nodes {n}", "bestmove"); L = [x.split(":") for x in o.split("info string edges ")[1].split("\n")[0].split()]; t = max(1, sum(int(x[1]) for x in L))
            r[k] = ({x[0]: (float(x[3]), int(x[1]) / t) for x in L}, int(o.rsplit(" score cp ", 1)[1].split()[0]), o.rsplit("bestmove", 1)[1].split()[0])
        return r
M, pool = [], []
for a in sets:
    w, g = a.split("="); G = [r for r in map(json.loads, open(g)) if r["res_a"] == 1.0]; R = json.load(open(w)); A = json.load(open(w + ".scores")); bad = {(x["game"], x["ply"]) for x in R if "ply" in x}; i = 0
    for k, r in enumerate(G):
        b = chess.Board(r["start"][4:]); us = chess.BLACK if r["a_white"] else chess.WHITE
        for n, m in enumerate(r["moves"]):
            if b.turn == us and i < len(A) and k < len(R):
                best, v = A[i]; i += 1; x = {"set": os.path.basename(w), "game": k, "ply": n, "start": r["start"], "before": r["moves"][:n], "fen": b.fen(), "move": m, "phase": phase(b), "rd_before": v}
                if (k, n) in bad and next(y for y in R if y.get("ply") == n and y["game"] == k).get("why") in ("unseen", "tactics", "judgement"): M.append({"group": "mistake", **x})
                elif best == m and v >= -150 and n > 0: pool.append({"group": "control", **x})
            b.push_uci(m)
def approve(e, x):
    p = f"position {x['start']} moves " + " ".join(x["before"]); m, v = e.go(p, 3 * nodes_rd); return m == x["move"] or -e.go(p + " " + x["move"], 3 * nodes_rd)[1] >= v - 8
nodes_rd = 1000000; C = []
for x in M:
    c = [y for y in pool if y["phase"] == x["phase"] and y not in C]; C += random.sample(c, min(3, len(c)))
ok = over(C, lambda c: E(os.environ["RD"], c), approve); C = [x for x, y in zip(C, ok) if y]; random.shuffle(C); C = C[:2 * len(M)]
def line(t, x):
    b = chess.Board(x["fen"]); b.push_uci(x["move"]); mv = [*x["before"], x["move"]]; x["line"] = []
    if x["group"] == "mistake":
        s = t.see(f"position {x['start']}" + (" moves " + " ".join(x["before"]) if x["before"] else ""), sims); x["played_again"] = {k: v[2] for k, v in s.items()}
    for j in range(plies):
        if b.is_game_over(): break
        p = f"position {x['start']} moves " + " ".join(mv); r, v = t.rd.go(p, nodes_rd)
        if j % 2 == 0:
            d = {"fen": b.fen(), "reply": r, "rd_cp": -v}
            for k, (L, cp, fav) in t.see(p, nodes).items():
                cost = 0.0 if fav == r else pts(v) - pts(-t.rd.go(p + " " + fav, nodes_rd)[1])
                d[k] = {"prior": L[r][0], "share": round(L[r][1], 5), "rank": 1 + sum(y[0] > L[r][0] for y in L.values()), "our_cp": -cp, "favourite": fav, "favourite_costs": round(cost, 1)}
            x["line"].append(d)
        b.push_uci(r); mv.append(r)
    del x["before"]; return x
X = over(M + C, Both, line)
with open(out, "w") as f: f.writelines(json.dumps(x) + "\n" for x in X)
def table(X):
    for g in ("mistake", "control"):
        Y = [x for x in X if x["group"] == g]; print(f"{g}: {len(Y)} moves, {sum(len(x['line']) for x in Y)} replies")
        for k in nets:
            I = [(x, d) for x in Y for d in x["line"] if d[k]["favourite_costs"] >= 5]; few = lambda d, c: d[k]["share"] < c; med = lambda v: sorted(v)[len(v) // 2] if v else None
            print(f"  {k}: replies that are important {len(I)}; of these under 1% of the visits {sum(few(d, .01) for _, d in I)}, under 4% {sum(few(d, .04) for _, d in I)}, prior under 2% {sum(d[k]['prior'] < .02 for _, d in I)}, median prior {med([d[k]['prior'] for _, d in I])}, median share {med([d[k]['share'] for _, d in I])}")
            print(f"     lines with an important reply {len({id(x) for x, _ in I})}, with one under 4% {len({id(x) for x, d in I if few(d, .04)})}, under 1% {len({id(x) for x, d in I if few(d, .01)})}; any reply of Rustduck's under 4%: {sum(few(d, .04) for x in Y for d in x['line'])}")
            if g == "mistake": print(f"     the same move played again {sum(x['played_again'][k] == x['move'] for x in Y)} of {len(Y)}")
table(X)
for s in sorted({x["set"] for x in X}): print("==", s); table([x for x in X if x["set"] == s])
