#!/usr/bin/env python3
"""where.py SHORT.json LONG.json: 8 threads (`eight`) over one thread with a longer clock (`one17`), search by search: on which searches are the threads lost?"""
import json, math, sys
R = {}
for f in sys.argv[1:]: R.update(json.load(open(f))["rows"])
def by(v):
    o = {}
    for x in v:
        a = o.setdefault((x["game"], x["move"]), dict.fromkeys(("sims", "values", "ms", "depth", "wait_ns", "again", "evals"), 0))
        for k in a: a[k] += x[k]
    return o
e, o, c = by(R["eight"]), by(R["one17"]), by(R["copies17"]); geo = lambda v: math.exp(sum(map(math.log, v)) / max(1, len(v)))
S = lambda a: a["sims"] / a["ms"]; V = lambda a: a["values"] / a["ms"]
L = sorted((S(e[g]) / S(o[g]), g) for g in e if g in o)
print(len(L), "searches. 8 over one: sims, values | one: thousand sims a s, values a sim, evaluated a sim | 8: values a sim, waiting %, again %, depth")
for r, g in L[:6] + L[6::6]:
    a, b = e[g], o[g]; va = a["values"] / a["sims"]; w = a["wait_ns"] / 1e4 / 8 / a["ms"]; ag = 100 * a["again"] / a["sims"]
    print(f"{r:5.2f} {V(a) / max(1e-9, V(b)):5.2f} | {S(b):6.0f} {b['values'] / b['sims']:.3f} {b['evals'] / b['sims']:.2f} | {va:.3f} {w:5.1f} {ag:5.1f} {a['depth'] / a['sims']:5.1f}")
for name, G in (("a value in 5 simulations or more", [g for _, g in L if o[g]["values"] / o[g]["sims"] >= .2]), ("fewer", [g for _, g in L if o[g]["values"] / o[g]["sims"] < .2])):
    print(f"{name}: {len(G)} searches, 8 threads sims x{geo([S(e[g]) / S(o[g]) for g in G]):.2f} values x{geo([V(e[g]) / max(1e-9, V(o[g])) for g in G if V(o[g]) > 0 and V(e[g]) > 0]):.2f}; 8 copies sims x{geo([8 * S(c[g]) / S(o[g]) for g in G if g in c]):.2f}")
