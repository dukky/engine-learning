#!/usr/bin/env python3
"""Does Elo between two nets on the card predict the known CPU result? The rule is in README.md, "Net against net".

usage: netfit.py pairs.txt netmatch.log      verdict and fits for each node budget
       netfit.py --power                     how often the rule passes for a given true scatter (simulated)
"""
import math
import random
import re
import sys

LIMIT = 4.0  # Elo of scatter allowed


def read_pairs(path):
    pairs = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        a, b, kind, elo, half, games, nodes, source = line.split()
        pairs.append(dict(a=a, b=b, kind=kind, known=float(elo), se=float(half) / 1.96, source=source))
    return pairs


def fit(rows, coarse=False):
    """rows: (known, its se, card, its se). known = slope * card + scatter + both noises. Returns slope, tau and
    their 90% profile-likelihood intervals. Through the origin, because which net is called A is arbitrary."""
    def cost(b, t):
        total = 0.0
        for k, s, c, e in rows:
            v = s * s + t * t + b * b * e * e
            total += math.log(v) + (k - b * c) ** 2 / v
        return total

    slopes = [i * 0.05 for i in range(0, 51)] if coarse else [i * 0.01 for i in range(-50, 301)]
    taus = [i * 0.5 for i in range(0, 31)] if coarse else [i * 0.25 for i in range(0, 81)]
    grid = [[cost(b, t) for t in taus] for b in slopes]
    best = min(min(r) for r in grid)
    i, j = next((i, j) for i, r in enumerate(grid) for j, v in enumerate(r) if v == best)
    ok_b = [slopes[i2] for i2, r in enumerate(grid) if min(r) <= best + 2.706]
    ok_t = [taus[j2] for j2 in range(len(taus)) if min(r[j2] for r in grid) <= best + 2.706]
    return slopes[i], (ok_b[0], ok_b[-1]), taus[j], (ok_t[0], ok_t[-1])


def verdict(rows, coarse=False):
    clear = [r for r in rows if abs(r[0]) > 2 * r[1]]
    wrong = [r for r in clear if r[0] * r[2] <= 0]
    clearly_wrong = [r for r in wrong if abs(r[2]) > 1.96 * r[3]]
    slope, sb, tau, st = fit(rows, coarse)
    if not wrong and tau <= LIMIT:
        word = "PASS"
    elif clearly_wrong or st[0] > LIMIT:
        word = "FAIL"
    else:
        word = "UNDECIDED"
    return word, len(clear), len(wrong), slope, sb, tau, st


def power(pairs, card_half):
    rng = random.Random(1)
    print(f"simulated, card +-{card_half} Elo a pair, slope 1, true differences drawn from the known results shrunk for their noise")
    for tau in (0, 2, 4, 6, 8, 12):
        n = {"PASS": 0, "FAIL": 0, "UNDECIDED": 0}
        for _ in range(200):
            rows = []
            for p in pairs:
                shrink = 16.0 ** 2 / (16.0 ** 2 + p["se"] ** 2)
                true = rng.gauss(p["known"] * shrink, p["se"] * math.sqrt(shrink))
                e = card_half / 1.96
                # which pairs count as known to differ stays as it is in life: the known value is fixed
                rows.append((p["known"], p["se"], true + rng.gauss(0, tau) + rng.gauss(0, e), e))
            n[verdict(rows, True)[0]] += 1
        print(f"  true scatter {tau:2d}: pass {n['PASS'] / 2:.0f}%, undecided {n['UNDECIDED'] / 2:.0f}%, fail {n['FAIL'] / 2:.0f}%")


def main():
    if sys.argv[1] == "--power":
        pairs = [p for p in read_pairs(sys.argv[2] if len(sys.argv) > 2 else "cuda/pairs.txt") if p["kind"] != "null"]
        for half in (3.0, 5.0):
            power(pairs, half)
        return
    pairs = read_pairs(sys.argv[1])
    card = {}
    for line in open(sys.argv[2]):
        m = re.match(r"\S+ (\S+) v (\S+) nodes (\d+): .*?Elo ([-+][\d.]+) \(95% ([-+][\d.]+) to ([-+][\d.]+)\)", line)
        if m:
            a, b, nodes, elo, lo, hi = m.groups()
            card[a, b, int(nodes)] = (float(elo), (float(hi) - float(lo)) / 2 / 1.96)
    for nodes in sorted({k[2] for k in card}):
        print(f"== {nodes} nodes a move")
        null = card.get((pairs[0]["a"], pairs[0]["b"], nodes)) if pairs[0]["kind"] == "null" else None
        print("control, a net against itself:", "not played" if null is None else "exactly level" if null[0] == 0 and null[1] == 0 else f"NOT LEVEL {null}: results void")
        rows, groups = [], {}
        for p in pairs:
            got = card.get((p["a"], p["b"], nodes))
            if p["kind"] == "null" or got is None:
                continue
            row = (p["known"], p["se"], got[0], got[1])
            rows.append(row)
            groups.setdefault(p["kind"], []).append(row)
            mark = "" if abs(p["known"]) <= 2 * p["se"] else "  right sign" if p["known"] * got[0] > 0 else "  WRONG SIGN"
            print(f"  {p['a']:>10} v {p['b']:<9} {p['kind']:<6} known {p['known']:+6.1f} +-{1.96 * p['se']:.1f}  card {got[0]:+7.2f} +-{1.96 * got[1]:.2f}{mark}")
        if len(rows) < 6:
            print("  too few pairs for a verdict")
            continue
        word, clear, wrong, slope, sb, tau, st = verdict(rows)
        print(f"  {word}: {clear - wrong} of {clear} clear pairs with the right sign; scatter {tau:.1f} Elo (90% {st[0]:.1f} to {st[1]:.1f}); "
              f"known = {slope:.2f} x card (90% {sb[0]:.2f} to {sb[1]:.2f}); {len(rows)} pairs")
        for kind, part in groups.items():
            if len(part) >= 4:
                s, si, t, ti = fit(part)
                print(f"    {kind}: known = {s:.2f} x card ({si[0]:.2f} to {si[1]:.2f}), scatter {t:.1f} ({ti[0]:.1f} to {ti[1]:.1f}), {len(part)} pairs")
    both = [(a, b) for (a, b, n) in card if n == 1000 and (a, b, 5000) in card and card[a, b, 1000][1] > 0]
    if len(both) >= 6:
        s, si, t, ti = fit([(*card[a, b, 5000], *card[a, b, 1000]) for a, b in both])
        print(f"== 5,000 against 1,000 nodes: Elo at 5,000 = {s:.2f} x Elo at 1,000 (90% {si[0]:.2f} to {si[1]:.2f}), scatter {t:.1f} ({ti[0]:.1f} to {ti[1]:.1f}), {len(both)} pairs")


main()
