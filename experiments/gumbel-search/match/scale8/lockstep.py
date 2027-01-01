#!/usr/bin/env python3
"""Games at fixed nodes between engines with different numbers of real threads, the machine always full: all games wait for each other, the
searches with T threads run (CPUs // T) at a time.  (The scheme of games.py on Rustduck's branch team-cores-1228.)

usage: lockstep.py OUT.jsonl OPENINGS SKIP PAIRS SLOTS "CMD|THREADS|NODES|OPTION=V,.." "CMD|THREADS|NODES|.."     {T} in CMD: the threads
Side A is the first. Records as tc_match.py writes them (start, res_a), for pairs.py. A game ends by the rules, or is won when one side
has been 600 or more ahead by both engines for six plies, or drawn when both have said 0.10 or less for 16 plies from ply 60 on. A file that is there is gone on with.
"""
import collections, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import chess
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here + "/..")
from tc_match import Uci
CPUS = len(os.sched_getaffinity(0))
out, ops, skip, pairs, slots, *S = sys.argv[1:]; S = [s.split("|") for s in S]
O = [l.strip() for l in open(ops) if l.startswith("fen")][int(skip):][:int(pairs)]
done = {(r["start"], r["a_white"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
todo = [(o, w) for o in O for w in (True, False) if (o, w) not in done][::-1]
log = open(out, "a"); pools = [ThreadPoolExecutor(max(1, CPUS // int(s[1]))) for s in S]


class E(Uci):
    def score(s, pos, n):
        s.nodes = 0; s.send(pos); s.send(f"go nodes {n}"); v = 0
        for l in s.p.stdout:
            f = l.split()
            if "score" in f:
                k = f.index("score"); v = int(f[k + 2]) if f[k + 1] == "cp" else (30000 if int(f[k + 2]) > 0 else -30000)
                if "nodes" in f: s.nodes = int(f[f.index("nodes") + 1])
            if l.startswith("bestmove"): return f[1], v
        raise SystemExit("engine died")


class G: on = False


def start(g):
    g.on = bool(todo)
    if g.on:
        g.o, g.w = todo.pop(); g.b = chess.Board(g.o[4:]); g.ms, g.win, g.dr, g.n = [], [0, 0], 0, [0, 0, 0, 0]
        for e in g.e: e.send("ucinewgame"); e.send("isready"); e.wait("readyok")


def step(g, k):
    m, s = g.e[k].score("position " + g.o + (" moves " + " ".join(g.ms) if g.ms else ""), S[k][2])
    g.n[k] += g.e[k].nodes; g.n[2 + k] += 1; g.b.push_uci(m); g.ms.append(m); x = s if k == 0 else -s
    g.win = [g.win[0] + 1 if x >= 600 else 0, g.win[1] + 1 if x <= -600 else 0]; g.dr = g.dr + 1 if abs(s) <= 10 else 0
    o = g.b.outcome(); why = "rules"
    if o: r = .5 if o.winner is None else float((o.winner == chess.WHITE) == g.w)
    elif g.b.is_repetition(3) or g.b.halfmove_clock >= 100: r = .5
    elif max(g.win) >= 6: r, why = float(g.win[0] >= 6), "won"
    elif g.dr >= 16 and len(g.ms) >= 60: r, why = .5, "level"
    else: return
    log.write(json.dumps({"start": g.o, "a_white": g.w, "res_a": r, "reason": why, "plies": len(g.ms), "moves": g.ms, "nodes": dict(zip(("a", "b", "moves_a", "moves_b"), g.n))}) + "\n"); log.flush(); start(g)


L = []
for _ in range(int(slots)):
    g = G(); g.e = [E(s[0].replace("{T}", s[1]), [x for x in s[3].split(",") if x]) for s in S]; start(g); L.append(g)
n = 0
while any(g.on for g in L):
    k = n % 2; n += 1
    list(pools[k].map(lambda g: step(g, k), [g for g in L if g.on and (g.b.turn == chess.WHITE) == (g.w == (k == 0))]))
for g in L:
    for e in g.e: e.p.kill(); e.p.wait()
