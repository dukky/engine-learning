"""Rating of one engine from matches against rated anchors (10+0.1, normal draw rules).

usage: fit_anchors.py ANCHORS.json PREFIX games-*.jsonl     (files games-PREFIX-<anchor>-<shard>.jsonl)
Logistic model with the anchor ratings fixed; the rating solves sum(score - expected) = 0. The 95%
interval comes from resampling opening pairs within each anchor (2,000 times), so draws and the
two colours of an opening count as they really vary. Anchor rating errors are not included.
"""
import collections, json, os, random, sys


def fit(groups):
    lo, hi = 0.0, 5000.0
    for _ in range(60):
        r = (lo + hi) / 2
        g = sum(sum(x) - len(x) / (1 + 10 ** ((R - r) / 400)) for R, x in groups)
        lo, hi = (r, hi) if g > 0 else (lo, r)
    return (lo + hi) / 2


def main():
    rating = {a["name"]: a["ccrl"] for a in json.load(open(sys.argv[1]))["anchors"]}
    prefix = "games-" + sys.argv[2] + "-"
    pairs, left = collections.defaultdict(lambda: collections.defaultdict(list)), []
    for f in sys.argv[3:]:
        b = os.path.basename(f)
        if not b.startswith(prefix):
            continue
        name = b[len(prefix):].rsplit("-", 1)[0]
        for line in open(f):
            r = json.loads(line)
            pairs[name][r["start"]].append(r["res_a"])
    data = {n: [sum(v) / 2 for v in p.values() if len(v) == 2] for n, p in pairs.items()}
    groups = [(rating[n], x) for n, x in data.items()]
    r = fit(groups)
    rnd = random.Random(1)
    boot = sorted(fit([(R, rnd.choices(x, k=len(x))) for R, x in groups]) for _ in range(2000))
    print(f"{sys.argv[2]}: {r:.0f} [{boot[50]:.0f}, {boot[1949]:.0f}] from {2 * sum(len(x) for _, x in groups)} games at 10+0.1 "
          "(CCRL Blitz scale of the anchors, not an official CCRL rating)")
    for n in sorted(data, key=rating.get):
        x = data[n]
        s = sum(x) / len(x)
        print(f"  {n:16s} {rating[n]}  {2 * len(x):4d} games  score {s:.3f}  expected {1 / (1 + 10 ** ((rating[n] - r) / 400)):.3f}")


if __name__ == "__main__":
    main()
