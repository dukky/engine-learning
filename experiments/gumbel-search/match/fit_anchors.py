"""Rating of one engine from matches against rated anchors (10+0.1, normal draw rules).

usage: fit_anchors.py ANCHORS.json --selftest
       fit_anchors.py ANCHORS.json PREFIX games-*.jsonl     (files games-PREFIX-<anchor>-<shard>.jsonl)
Logistic model with the anchor ratings fixed; the rating solves sum(score - expected) = 0. The 95%
interval comes from resampling opening pairs within each anchor (2,000 times), so draws and the
two colours of an opening count as they really vary. Anchor rating errors are not included.
"""
import collections, json, math, os, random, sys


def fit(groups):
    """groups: (anchor rating, sum of pair scores, pairs)."""
    lo, hi = 0.0, 5000.0
    for _ in range(40):
        r = (lo + hi) / 2
        lo, hi = (r, hi) if sum(s - n / (1 + 10 ** ((R - r) / 400)) for R, s, n in groups) > 0 else (lo, r)
    return (lo + hi) / 2


def rate(groups, boots=2000, seed=1):
    """groups: (anchor rating, list of pair scores). Rating and 95% interval."""
    rnd = random.Random(seed)
    b = sorted(fit([(R, sum(rnd.choices(x, k=len(x))), len(x)) for R, x in groups]) for _ in range(boots))
    return fit([(R, sum(x), len(x)) for R, x in groups]), b[int(boots * 0.025)], b[int(boots * 0.975) - 1]


def selftest(anchors, reps=400, pairs=50):
    """Bias and coverage on simulated matches with a known rating: draws at a realistic rate, an
    advantage for White, and openings that favour one side (so the games of a pair are related)."""
    rnd = random.Random(5)
    for true in (2850, 3000, 3150, 3300):
        got, inside, width = [], 0, 0.0
        for k in range(reps):
            groups = []
            for R in anchors:
                x = []
                for _ in range(pairs):
                    side, v = rnd.gauss(30, 60), 0.0  # Elo of White in this opening
                    for white in (1, -1):
                        # win and draw chances around the logistic expectation of the pair
                        p = 1 / (1 + 10 ** ((R - true - white * side) / 400))
                        d = min(0.45, 1.6 * p, 1.6 * (1 - p))
                        u = rnd.random()
                        v += 1.0 if u < p - d / 2 else 0.5 if u < p + d / 2 else 0.0
                    x.append(v / 2)
                groups.append((R, x))
            r, lo, hi = rate(groups, 300, k)
            got.append(r)
            inside += lo <= true <= hi
            width += (hi - lo) / 2 / reps
        m = sum(got) / reps
        sd = math.sqrt(sum((g - m) ** 2 for g in got) / reps)
        print(f"true {true}: mean {m:.1f}, spread of the estimate {sd:.1f}, mean half-width {width:.1f} (1.96 spread = {1.96 * sd:.1f}), "
              f"true rating inside the interval {100 * inside / reps:.1f}%")


def main():
    rating = {a["name"]: a["ccrl"] for a in json.load(open(sys.argv[1]))["anchors"]}
    if sys.argv[2] == "--selftest":
        return selftest(sorted(rating.values()))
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
    r, lo, hi = rate(groups)
    print(f"{sys.argv[2]}: {r:.0f} [{lo:.0f}, {hi:.0f}] from {2 * sum(len(x) for _, x in groups)} games at 10+0.1 "
          "(CCRL Blitz scale of the anchors, not an official CCRL rating)")
    for n in sorted(data, key=rating.get):
        x = data[n]
        s = sum(x) / len(x)
        print(f"  {n:16s} {rating[n]}  {2 * len(x):4d} games  score {s:.3f}  expected {1 / (1 + 10 ** ((rating[n] - r) / 400)):.3f}")


if __name__ == "__main__":
    main()
