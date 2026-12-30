"""Where time odds would draw level (MATCHES.md, questions 61 and 62): a straight line of Elo against log2 of the
clock factor, weighted by the arms' variances; 95% interval by resampling openings (all arms together).

usage: odds_fit.py games-q61-*/*.jsonl      (arm names end in the factor: x125 is 1.25 times, x2 twice)
Games of one opponent with one number of threads at a time.
"""
import collections, json, math, os, random, sys

from pairs import elo, stats


def fit(xs, ys, ws):
    W = sum(ws)
    mx, my = sum(w * x for w, x in zip(ws, xs)) / W, sum(w * y for w, y in zip(ws, ys)) / W
    b = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys)) / sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
    return my - b * mx, b


def main():
    pairs = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in sys.argv[1:]:
        name = os.path.basename(f)[len("games-"):].rsplit("-", 1)[0]
        for line in open(f):
            r = json.loads(line)
            pairs[name][r["start"]].append(r["res_a"])
    xs, data, ws = [], [], []
    for name in sorted(pairs):
        d = int(name.rsplit("-x", 1)[1])
        full = {k: sum(v) / 2 for k, v in pairs[name].items() if len(v) == 2}
        m, se = stats(list(full.values()))
        m1 = min(max(m, 0.005), 0.995)
        se_elo = max(se, 1e-4) * 400 / math.log(10) / (m1 * (1 - m1))
        xs.append(math.log2(d / 100 if d >= 100 else d)); data.append(full); ws.append(1 / se_elo ** 2)
        print(f"{name}: score {m:.4f}, Elo {elo(m):+.0f} +- {1.96 * se_elo:.0f} ({len(full)} pairs)")
    a, b = fit(xs, [elo(sum(d.values()) / len(d)) for d in data], ws)
    opens = sorted(set().union(*data))
    zeros = []
    rng = random.Random(1)
    for _ in range(2000):
        pick = rng.choices(opens, k=len(opens))
        ys = []
        for d in data:
            v = [d[k] for k in pick if k in d]
            ys.append(elo(sum(v) / len(v)))
        a1, b1 = fit(xs, ys, ws)
        zeros.append(2 ** min(-a1 / b1, 10) if b1 > 0 else math.inf)
    zeros.sort()
    z = 2 ** (-a / b) if b > 0 else math.inf
    beyond = " (an extrapolation: beyond the largest factor played)" if z > 2 ** max(xs) else ""
    print(f"line: Elo = {a:+.0f} {b:+.0f} x log2(factor); level at {z:.2f} times the clock [{zeros[50]:.2f}, {zeros[1949]:.2f}]{beyond}")


if __name__ == "__main__":
    main()
