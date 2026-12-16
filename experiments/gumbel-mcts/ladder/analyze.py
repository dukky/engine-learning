#!/usr/bin/env python3
"""Fit a CCRL-Blitz-1CPU-scale Elo for GumbelMcts at each sims budget from the
ladder PGNs (ladder-s<sims>-<anchor>.pgn).  Logistic MLE with fixed anchor
ratings; 95% CI from the likelihood-ratio contour (2*dNLL = 3.841).  Time
forfeit games are excluded from the fit and counted separately."""
import glob
import math
import re
from collections import defaultdict

import numpy as np

ME = "GumbelMcts"
RATING = {
    "Pasteque000": 350,
    "Monchester": 565,
    "Algae": 743,
    "Megalodon": 935,
    "Quokka": 1277,
    "Minnow": 1449,   # version uncertain; excluded from primary fit
}


def parse(path):
    txt = open(path).read()
    out = []
    for g in txt.split("[Event ")[1:]:
        h = {}
        for k in ("White", "Black", "Result", "Termination", "TimeControl"):
            m = re.search(r'\[%s "([^"]+)"\]' % k, g)
            h[k] = m.group(1) if m else "?"
        if ME not in (h["White"], h["Black"]):
            continue
        me_white = h["White"] == ME
        opp = h["Black"] if me_white else h["White"]
        r = h["Result"]
        if r == "1/2-1/2":
            s = 0.5
        elif (r == "1-0") == me_white:
            s = 1.0
        else:
            s = 0.0
        me_forfeit = False
        if h["Termination"] == "time forfeit":
            me_forfeit = ("White loses on time" in g) == me_white
        out.append((opp, h["TimeControl"], s, h["Termination"], me_forfeit))
    return out


def fit(rows):
    """rows: list of (anchor_rating, score).  Returns (Rhat, lo, hi)."""
    Rs = np.arange(-200.0, 2400.0, 0.5)

    def nll(R):
        c = 0.0
        for ra, s in rows:
            p = 1.0 / (1.0 + 10.0 ** ((ra - R) / 400.0))
            if s == 1.0:
                c -= math.log(p)
            elif s == 0.0:
                c -= math.log(1 - p)
            else:
                c -= math.log(p * (1 - p))
        return c

    lls = np.array([nll(r) for r in Rs])
    thr = lls.min() + 3.841 / 2
    ci = Rs[lls <= thr]
    return Rs[lls.argmin()], ci.min(), ci.max()


def main():
    by_sims = defaultdict(list)
    for p in sorted(glob.glob("ladder-s*-*.pgn")):
        m = re.match(r"ladder-s(\d+)-(.+)\.pgn", p)
        if not m:
            continue
        by_sims[int(m.group(1))].extend(parse(p))
    for sims in sorted(by_sims):
        recs = by_sims[sims]
        per = defaultdict(lambda: [0, 0, 0, 0, 0])  # W D L ff_me ff_opp
        for opp, tc, s, term, me_f in recs:
            v = per[(opp, tc)]
            v[0 if s == 1.0 else 1 if s == 0.5 else 2] += 1
            if term == "time forfeit":
                v[3 if me_f else 4] += 1
        print(f"=== sims={sims} ===")
        for (opp, tc), v in sorted(per.items(), key=lambda kv: RATING.get(kv[0][0], 0)):
            n = sum(v[:3])
            sc = 100 * (v[0] + 0.5 * v[1]) / max(1, n)
            print(f"  {opp:12s} {tc:6s} W{v[0]} D{v[1]} L{v[2]} n={n} score={sc:5.1f}%"
                  f"  ff_me={v[3]} ff_opp={v[4]}  (CCRL {RATING.get(opp, '?')})")
        rows_all, rows_primary = [], []
        for opp, tc, s, term, me_f in recs:
            if term == "time forfeit" or opp not in RATING:
                continue
            rows_all.append((RATING[opp], s))
            if opp != "Minnow":
                rows_primary.append((RATING[opp], s))
        if rows_primary:
            r, lo, hi = fit(rows_primary)
            print(f"  MLE (no Minnow, no forfeits): {r:.0f}  95% CI [{lo:.0f}, {hi:.0f}]"
                  f"  games={len(rows_primary)}")
        if len(rows_all) != len(rows_primary):
            r, lo, hi = fit(rows_all)
            print(f"  MLE incl Minnow: {r:.0f}  95% CI [{lo:.0f}, {hi:.0f}]  games={len(rows_all)}")
        print(f"  clean games={len(rows_all)} forfeits excluded={len(recs)-len(rows_all)}")


if __name__ == "__main__":
    main()
