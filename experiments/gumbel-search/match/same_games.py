"""Do two builds search identically over whole games? Both get every position of a game in turn (tree kept from
move to move, `go nodes N`), and the move, node count and score of every search must agree. The first one's move is played.

usage: same_games.py --a CMD --b CMD --openings FILE --skip K --games G --nodes N[,N...]
"""
import argparse, random

import chess

from match import drawn, load_openings
from tc_match import Uci


def search(e, pos, n):
    e.send(pos)
    e.send(f"go nodes {n}")
    info = ""
    for line in e.p.stdout:
        if line.startswith("info depth"):
            w = line.split()
            info = " ".join(w[w.index(k) + 1] for k in ("nodes",) if k in w) + " " + " ".join(w[w.index("cp") + 1:][:1])
            if "convert" in line:
                info = "convert"  # the endgame search runs by the clock, its move may differ
        if line.startswith("bestmove"):
            return line.split()[1], info


ap = argparse.ArgumentParser()
for k in ("a", "b", "openings", "nodes"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--skip", type=int, default=0)
ap.add_argument("--games", type=int, default=10)
a = ap.parse_args()
ops = load_openings(a.openings)
random.Random(1).shuffle(ops)
ns = [int(x) for x in a.nodes.split(",")]
total = conv = 0
ea, eb = Uci(a.a), Uci(a.b)
for g, (start, moves) in enumerate(ops[a.skip:a.skip + a.games]):
    b = chess.Board() if start == "startpos" else chess.Board(start[4:])
    moves = list(moves)
    for m in moves:
        b.push_uci(m)
    for e in (ea, eb):
        e.send("ucinewgame"); e.send("isready"); e.wait("readyok")
    while not b.is_checkmate() and not drawn(b) and len(moves) < 300:
        pos = "position " + start + (" moves " + " ".join(moves) if moves else "")
        x, y = search(ea, pos, ns[g % len(ns)]), search(eb, pos, ns[g % len(ns)])
        if "convert" in (x[1], y[1]):
            conv += 1
            assert x[1] == y[1], (pos, x, y)
        elif x != y:
            raise SystemExit(f"DIFFERENT after {total} equal searches: {pos}\n{x}\n{y}")
        total += 1
        moves.append(x[0]); b.push_uci(x[0])
    print(f"game {g}: {len(moves)} plies, {total} searches so far", flush=True)
print(f"SAME {total} searches in {a.games} games ({conv} of them endgame conversions, move not compared)")
