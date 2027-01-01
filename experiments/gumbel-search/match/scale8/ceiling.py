#!/usr/bin/env python3
"""Question 81 read out: ceiling.py DIR. Side B (ours) against A (Rustduck); openings resampled, the same ones in all arms.

score, Elo; log2 of wins over losses (draws do not squeeze it); for the S arms the deficit: how often Rustduck's clock must be halved for
an even score, 4 + (Elo short of even) / (Elo a halving of its clock is worth there, from the arms at other shares or SLOPE, 103 from question 74).
"""
import collections, glob, json, math, os, random, sys
D = collections.defaultdict(lambda: collections.defaultdict(list)); N = collections.defaultdict(list)
for f in glob.glob(sys.argv[1] + "/games-*.jsonl"):
    n = os.path.basename(f)[6:].rsplit("-", 1)[0]
    for l in open(f):
        r = json.loads(l); D[n][r["start"]].append(1 - r["res_a"]); N[n].append(r)
D = {n: {k: v for k, v in d.items() if len(v) == 2} for n, d in D.items()}
SLOPE = float(os.environ.get("SLOPE", 103)); T = {"q": -2, "1": 0, "4": 2, "16": 4}
elo = lambda s: -400 * math.log10(1 / min(max(s, 1e-3), 1 - 1e-3) - 1)
score = lambda d, ks: sum(sum(d[k]) for k in ks) / 2 / len(ks)
def wl(d, ks): v = [x for k in ks for x in d[k]]; return math.log2((v.count(1.0) + .5) / (v.count(0.0) + .5))
q = lambda v: (sorted(v)[int(.025 * len(v))], sorted(v)[int(.975 * len(v))])
random.seed(1); allk = sorted({k for d in D.values() for k in d}); B = [random.choices(allk, k=len(allk)) for _ in range(4000)]
def boot(f): return q([x for x in (f(b) for b in B) if x is not None])
pick = lambda d, b: [k for k in b if k in d]
for n in sorted(D):
    d = D[n]; ks = list(d)
    if not ks: continue
    v = [x for k in ks for x in d[k]]; e = boot(lambda b: elo(score(d, pick(d, b))) if pick(d, b) else None); w = boot(lambda b: wl(d, pick(d, b)) if pick(d, b) else None)
    g = [r for r in N[n] if "nodes" in r]; m = [sum(r["nodes"][k] for r in g) / max(1, sum(r["nodes"]["moves_" + k] for r in g)) for k in "ab"] if g else [0, 0]
    lost = collections.Counter(r["reason"].split()[0] for r in N[n] if r["reason"].split()[0] in ("time", "illegal", "hung", "crashed"))
    print(f"{n:6s} {len(ks):4d} pairs +{v.count(1.0)} ={v.count(.5)} -{v.count(0.0)}  score {score(d, ks):.4f}  Elo {elo(score(d, ks)):+.0f} [{e[0]:+.0f}, {e[1]:+.0f}]  log2 W/L {wl(d, ks):+.2f} [{w[0]:+.2f}, {w[1]:+.2f}]  nodes a move {m[1]:,.0f} against {m[0]:,.0f}  {dict(lost)}")
for row in "SE":
    A = [(n, T[n[1:]]) for n in D if n[0] == row and n[1:] in T and len(D[n]) >= 10]
    if len(A) < 2: continue
    def fit(val):
        def f(b):
            P = []
            for n, x in A:
                ks = pick(D[n], b)
                if not ks: return None
                P.append((x, val(D[n], ks), len(D[n])))
            W = sum(w for *_, w in P); mx, my = sum(x * w for x, _, w in P) / W, sum(y * w for _, y, w in P) / W
            return sum(w * (x - mx) * (y - my) for x, y, w in P) / sum(w * (x - mx) ** 2 for x, _, w in P)
        return f(allk), *boot(f)
    print(f"{row}: a doubling of both clocks changes Elo by {'%+.1f [%+.1f, %+.1f]' % fit(lambda d, k: elo(score(d, k)))}, log2 W/L by {'%+.3f [%+.3f, %+.3f]' % fit(wl)}")
    if row == "S":
        for n, x in A: print(f"   deficit at {2 ** x}x: {4 - elo(score(D[n], list(D[n]))) / SLOPE:.2f} halvings")
        print(f"   the deficit changes by {'%+.3f [%+.3f, %+.3f]' % fit(lambda d, k: -elo(score(d, k)) / SLOPE)} a doubling (at {SLOPE:.0f} Elo a halving)")
