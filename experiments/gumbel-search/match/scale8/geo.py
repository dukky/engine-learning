#!/usr/bin/env python3
"""split.py's records by game: geo.py OUT.json BASE. The mean over games of the log ratio to BASE, so that a few positions where a search ends
in finished games all the time do not count for the rest; 95% by resampling games. `work`: net time, values and policies weighted 1 to 1.3."""
import json, math, random, sys
D = json.load(open(sys.argv[1])); R = D["rows"]; base = sys.argv[2]; random.seed(1)
def by(v, k, n):
    d = {}
    for x in v:
        a = d.setdefault(x["game"], [0.0, 0.0]); a[0] += n * (x["values"] + 1.3 * x["policies"] if k == "work" else x[k]); a[1] += x["ms"]
    return {g: a[0] / a[1] for g, a in d.items()}
for n, v in R.items():
    s = f"{n:10s}"
    for k in ("sims", "work", "depth"):
        a, b = by(v, k, int(D["threads"][n][1])), by(R[base], k, int(D["threads"][base][1])); L = [math.log(a[g] / b[g]) for g in a if g in b and a[g] > 0 and b[g] > 0]
        if not L: continue
        q = sorted(sum(random.choices(L, k=len(L))) / len(L) for _ in range(1000)); s += f"  {k} x{math.exp(sum(L) / len(L)):.3f} [{math.exp(q[25]):.3f}, {math.exp(q[974]):.3f}]"
    print(s)
