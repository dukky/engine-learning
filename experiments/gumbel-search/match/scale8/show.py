#!/usr/bin/env python3
"""The table of split.py's records: show.py OUT.json [BASE]. Rates are of all threads or copies together, against BASE; 95% by resampling games.
Thread-us a simulation = threads x wall time / simulations: what one simulation costs in thread time."""
import json, random, sys
D = json.load(open(sys.argv[1])); R = D["rows"]; base = sys.argv[2] if len(sys.argv) > 2 else next(iter(R))
games = sorted({x["game"] for v in R.values() for x in v}); random.seed(1); picks = [random.choices(games, k=len(games)) for _ in range(1000)]
def by(rows, k):
    d = {g: [0.0, 0.0] for g in games}
    for x in rows: d[x["game"]][0] += x[k]; d[x["game"]][1] += x["ms"]
    return d
def rate(d, gs, n): a = [sum(d[g][j] for g in gs) for j in (0, 1)]; return n * a[0] / a[1]
for n, v in R.items():
    t, c = (int(x) for x in D["threads"][n]); s = f"{n:12s}"
    for k in ("sims", "values", "policies"):
        d, b = by(v, k), by(R[base], k); bc = int(D["threads"][base][1]); q = sorted(rate(d, p, c) / rate(b, p, bc) for p in picks)
        s += f" {k} {rate(d, games, c):7.0f}k/s x{rate(d, games, c) / rate(b, games, bc):.2f} [{q[25]:.2f}, {q[974]:.2f}]"
    S = lambda k: sum(x[k] for x in v)
    s += f" | us/sim {1000 * t * S('ms') / S('sims'):.2f} waiting {S('wait_ns') / 1e6 / t / S('ms') * 100:.1f}% before threads {S('early') / S('ms') * 100:.1f}% CPUs {S('cpu') / S('ms'):.2f} again {100 * S('again') / S('sims'):.2f}% depth {S('depth') / S('sims'):.1f} policies/sim {S('policies') / S('sims'):.3f} values/sim {S('values') / S('sims'):.3f} sims {S('sims') / len(v) / 1000:.0f}k"
    print(s)
