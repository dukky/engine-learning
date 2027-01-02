"""Change in Elo of side B between two matches on the same openings, 95% by resampling openings together.

usage: change.py BEFORE.jsonl AFTER.jsonl
"""
import collections, json, math, random, sys


def load(f):
    p = collections.defaultdict(list)
    for l in open(f):
        r = json.loads(l); p[r["start"]].append(1 - r["res_a"])
    return {k: sum(v) / 2 for k, v in p.items() if len(v) == 2}


elo = lambda s: -400 * math.log10(1 / min(max(s, 1e-4), 1 - 1e-4) - 1)
a, b = (load(f) for f in sys.argv[1:3])
k = sorted(set(a) & set(b)); n = len(k); mean = lambda d, ks: sum(d[x] for x in ks) / len(ks)
q = lambda v: (sorted(v)[int(0.025 * len(v))], sorted(v)[int(0.975 * len(v))])
random.seed(1); B = [random.choices(k, k=n) for _ in range(10000)]
for name, d in (("before", a), ("after", b)):
    lo, hi = q([elo(mean(d, x)) for x in B]); print(f"{name}: {mean(d, k):.4f}, Elo {elo(mean(d, k)):+.0f} [{lo:+.0f}, {hi:+.0f}], {n} pairs")
v = [elo(mean(b, x)) - elo(mean(a, x)) for x in B]; lo, hi = q(v)
ma, mb = mean(a, k), mean(b, k); sa, sb = (math.sqrt(sum((d[x] - m) ** 2 for x in k) / n) for d, m in ((a, ma), (b, mb)))
r = sum((a[x] - ma) * (b[x] - mb) for x in k) / n / (sa * sb)
print(f"change {elo(mb) - elo(ma):+.0f} Elo [{lo:+.0f}, {hi:+.0f}]; spread a pair {sa:.3f} and {sb:.3f}, correlation {r:+.2f}")
