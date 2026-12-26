#!/usr/bin/env python3
"""Do matches on the card at 25,000 nodes a move judge training data and recipes as the CPU did? The rule is in README.md, "Screening recipes".

usage: screenfit.py pairs.txt screen.txt     table, agreements, correlation and slope for each mode
       screenfit.py --power [CARD_HALF]      how often 6 of 8 would agree by chance, and if the card were right (simulated)
"""
import math
import random
import re
import sys

ORDER = "len15/l05 schC/schB sub102/l05 t80only/h1536-s1 schD/schA ownonly/h1536-s1 ws0/l05 mixg15/h1536-s1".split()
NEED = 6


def known(path):
    out = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        a, b, kind, elo, half = line.split()[:5]
        out[a + "/" + b] = (float(elo), float(half))
    return out


def agrees(k, kh, c, ch):
    return k * c > 0 and abs(k - c) <= math.hypot(kh, ch)


def fit(rows):
    """Through the origin (which net is called A is arbitrary), errors on both sides: known = slope * card. Also the correlation about the origin."""
    def cost(b):
        return sum((k - b * c) ** 2 / (kh * kh + b * b * ch * ch) + math.log(kh * kh + b * b * ch * ch) for k, kh, c, ch in [(k, kh / 1.96, c, ch / 1.96) for k, kh, c, ch in rows])
    grid = [i / 100 for i in range(-200, 401)]
    best = min(map(cost, grid))
    ok = [b for b in grid if cost(b) <= best + 3.841]
    kk, cc, kc = (sum(r[i] * r[j] for r in rows) for i, j in ((0, 0), (2, 2), (0, 2)))
    return min(grid, key=cost), ok[0], ok[-1], kc / math.sqrt(kk * cc)


def report(title, rows):
    print(title)
    print(f"  {'pair':20}{'CPU':>16}{'card':>16}{'difference':>18}  sign  agrees")
    good = signs = 0
    for name, k, kh, c, ch in rows:
        ok = agrees(k, kh, c, ch)
        good += ok
        signs += k * c > 0
        print(f"  {name:20}{k:+8.1f} +-{kh:4.1f}{c:+9.1f} +-{ch:4.1f}{c - k:+9.1f} +-{math.hypot(kh, ch):5.1f}  {'right' if k * c > 0 else 'WRONG':5} {'yes' if ok else 'no'}")
    line = f"  {good} of {len(rows)} agree, {signs} signs right"
    if len(rows) > 2:
        slope, lo, hi, corr = fit([r[1:] for r in rows])
        line += f"; correlation {corr:+.2f}, CPU = {slope:.2f} x card (95% {lo:.2f} to {hi:.2f})"
    print(line + (f"; {'PASS' if good >= NEED else 'FAIL'}" if len(rows) == len(ORDER) else ""))


def results(path):
    """The last result of every pair and mode; lines 'A v B nodes N v N: MATCH ... Elo x (95% lo to hi)'. More games of a pair on other openings are pooled."""
    out = {}
    for line in open(path):
        m = re.match(r"(\S+) v (\S+) nodes (\d+) v \d+: MATCH A scores ([\d.]+) over (\d+) pairs.*pairs (\d+) (\d+) (\d+) (\d+) (\d+);", line)
        if m:
            five = out.setdefault(("hard limit" if int(m[3]) == 25000 else "node rules", m[1] + "/" + m[2]), [0] * 5)
            for i in range(5):
                five[i] += int(m[6 + i])
    done = {}
    for key, five in out.items():
        n = sum(five)
        mean = sum(i * x for i, x in enumerate(five)) / 4 / n
        var = sum(x * (i / 4 - mean) ** 2 for i, x in enumerate(five)) / n
        elo = lambda s: -400 * math.log10(1 / min(max(s, .002), .998) - 1)
        err = 1.96 * math.sqrt(var / (n - 1))
        done[key] = (elo(mean), (elo(mean + err) - elo(mean - err)) / 2, n)
    return done


def power(pairs, ch):
    rng = random.Random(1)
    n = 20000
    spread = math.sqrt(sum(pairs[p][0] ** 2 for p in ORDER) / len(ORDER))
    cases = {
        "the card shows nothing but its own noise": lambda k, kh: rng.gauss(0, ch / 1.96),
        "the card shows real differences as large as the CPU's, but unrelated": lambda k, kh: rng.gauss(0, math.hypot(spread, ch / 1.96)),
        "the card is right (the CPU's error included)": lambda k, kh: rng.gauss(rng.gauss(k, kh / 1.96), ch / 1.96),
        "the card shows two thirds of every difference": lambda k, kh: rng.gauss(rng.gauss(k, kh / 1.96) / 1.5, ch / 1.96),
    }
    for name, draw in cases.items():
        total = passed = 0
        each = [0] * len(ORDER)
        for _ in range(n):
            ok = [agrees(*pairs[p], draw(*pairs[p]), ch) for p in ORDER]
            each = [a + b for a, b in zip(each, ok)]
            total += sum(ok)
            passed += sum(ok) >= NEED
        print(f"{name}: {total / n:.1f} of 8 agree on average, {NEED} or more in {100 * passed / n:.1f}% ({', '.join(f'{p.split(chr(47))[0]} {100 * e / n:.0f}%' for p, e in zip(ORDER, each))})")


if __name__ == "__main__":
    if sys.argv[1] == "--power":
        power(known(__file__.rsplit("/", 1)[0] + "/pairs.txt"), float(sys.argv[2]) if len(sys.argv) > 2 else 7.0)
    else:
        cpu, got = known(sys.argv[1]), results(sys.argv[2])
        for mode in ("hard limit", "node rules"):
            rows = [(p, *cpu[p], *got[mode, p][:2]) for p in ORDER if (mode, p) in got]
            if rows:
                report(f"{mode}, {len(rows)} pairs, {min(got[mode, r[0]][2] for r in rows) * 2} games or more each", rows)
                clear = [r for r in rows if abs(r[1]) > r[2]]
                if len(clear) < len(rows):
                    report("  without those whose CPU result does not exclude 0", clear)
