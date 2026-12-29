"""Where were lost games lost? Another engine scores every position of our lost games at fixed nodes.

usage: losses.py --judge CMD --nodes 100000 --procs 4 games-*.jsonl
A game is lost between the last of our turns with a score of at least -0.6 pawns and the first one after it from which on it stays
at -2 or worse. Kind: "one move" if one of our moves in that stretch cost 1.5 pawns or more, else "step by step"; phase by the
pieces (without pawns and kings) on the board when it was lost: 9 or more, 5 to 8, 4 or fewer. The judge is no oracle.
"""
import argparse, collections, json, random
from multiprocessing import Pool

import chess, chess.engine

CAP = 1000


def look(job):
    name, g, cmd, nodes = job
    b, eng = chess.Board(g["start"][4:]), chess.engine.SimpleEngine.popen_uci(cmd)
    us, rows = chess.WHITE if g["a_white"] else chess.BLACK, []
    for m in g["moves"]:
        mv = chess.Move.from_uci(m)
        if b.turn == us:
            i = eng.analyse(b, chess.engine.Limit(nodes=nodes), game=object())
            rows.append((max(-CAP, min(CAP, i["score"].pov(us).score(mate_score=CAP))), b.fen(), b.san(mv), b.san(i["pv"][0]) if i.get("pv") else "?", sum(chess.popcount(b.pieces_mask(p, c)) for p in (2, 3, 4, 5) for c in (True, False))))
        b.push(mv)
    eng.quit()
    s = [r[0] for r in rows] + [-CAP]
    ok = [i for i, x in enumerate(s) if x >= -60]
    if not ok:
        return name, g["start"], "bad from the start", None, len(rows), []
    t0 = ok[-1]
    t1 = next(i for i in range(t0 + 1, len(s)) if all(x <= -200 for x in s[i:]))
    drops = [(s[i] - s[i + 1], i) for i in range(t0, t1)]
    d, i = max(drops)
    n = rows[min(t1, len(rows) - 1)][4]
    phase = "many pieces (9+)" if n >= 9 else "middle (5-8)" if n >= 5 else "endgame (0-4)"
    r = rows[i]
    return name, g["start"], "one move" if d >= 150 else "step by step", phase, t1 - t0, [i + 1, r[1], r[2], r[3], r[0], s[i + 1]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True); ap.add_argument("--nodes", type=int, default=100000); ap.add_argument("--procs", type=int, default=4); ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    jobs = [(f.split("/")[-1][6:].rsplit("-", 1)[0], g, a.judge, a.nodes) for f in a.files for g in map(json.loads, open(f)) if g["res_a"] == 0]
    with Pool(a.procs) as p:
        out = p.map(look, jobs, 1)
    for name in sorted({o[0] for o in out}):
        o = [x for x in out if x[0] == name]
        print(f"LOSSES {name}: {len(o)}", dict(collections.Counter(x[2] for x in o)), dict(collections.Counter(x[3] for x in o)))
        for k, v in sorted(collections.Counter((x[2], x[3]) for x in o).items(), key=lambda x: -x[1]):
            print("LOSSES  ", v, *k)
        for x in random.Random(1229).sample([x for x in o if x[5]], min(3, sum(bool(x[5]) for x in o))):
            print("GAME", name, x[2], "|", x[3], "| our turns from level to lost:", x[4], "| costliest move no.", x[5])
