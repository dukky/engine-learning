#!/usr/bin/env python3
"""Summarise fastchess PGNs from the MCTS ladder: GumbelMcts score overall and
per (opponent, time control), terminations, and who forfeited."""
import glob
import re
import sys
from collections import defaultdict

ME = "GumbelMcts"


def games(path):
    txt = open(path).read()
    for g in txt.split("[Event ")[1:]:
        h = {}
        for k in ("White", "Black", "Result", "Termination", "TimeControl"):
            m = re.search(r'\[%s "([^"]+)"\]' % k, g)
            h[k] = m.group(1) if m else "?"
        h["w_forfeit"] = "White loses on time" in g
        h["b_forfeit"] = "Black loses on time" in g
        yield h


def add(d, s):
    for i in range(3):
        d[i] += s[i]


def main(paths):
    total = [0, 0, 0]
    by_opp = defaultdict(lambda: [0, 0, 0])
    term = defaultdict(int)
    tcs = defaultdict(int)
    forfeits = defaultdict(int)
    for p in paths:
        for h in games(p):
            if ME not in (h["White"], h["Black"]):
                continue
            opp = h["Black"] if h["White"] == ME else h["White"]
            me_is_white = h["White"] == ME
            r = h["Result"]
            s = [0, 0, 0]
            if r == "1/2-1/2":
                s[1] = 1
            elif (r == "1-0") == me_is_white:
                s[0] = 1
            else:
                s[2] = 1
            add(total, s)
            add(by_opp[(opp, h["TimeControl"])], s)
            term[h["Termination"]] += 1
            tcs[h["TimeControl"]] += 1
            if h["Termination"] == "time forfeit":
                me_forfeit = h["w_forfeit"] if me_is_white else h["b_forfeit"]
                forfeits["me" if me_forfeit else "opp"] += 1
    n = sum(total)
    print(f"overall: W{total[0]} D{total[1]} L{total[2]} n={n} "
          f"score%={100*(total[0]+0.5*total[1])/max(1,n):.1f}")
    for (o, t), v in sorted(by_opp.items()):
        m = sum(v)
        print(f"  {o:15s} {t:8s} W{v[0]} D{v[1]} L{v[2]} n={m} "
              f"score%={100*(v[0]+0.5*v[1])/m:.1f}")
    print("terminations:", dict(term), "TCs:", dict(tcs), "forfeits:", dict(forfeits))


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(glob.glob("*.pgn")))
