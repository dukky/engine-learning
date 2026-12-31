"""What would a tune find? The methods on made-up surfaces, with the noise of our own pairs of games.

usage: simulate.py [--runs 40] [--jobs 4] [--games 20000,40000,80000] [--offset 0.5] [--only NAME,..]

A surface: d settings in steps, each with its own best point (normal, sd `offset` steps from the default), its own
loss a step away (log-normal, median LOSS Elo at 10+0.1), lopsided (a step too far on one side costs up to three times
that on the other), and pairs of settings that partly stand in for each other. `possible` is what the best point is worth.
Methods:
  fit-clock   random points around a centre against each other, quadratic fit, centre moved after each batch; 10+0.1
  fit-16k     the same at 16,000 simulations: effects 1.6 times as large, more noise, and best points moved by some steps (sd): fit-16k-m0.4
  spsa        simultaneous perturbation, 10+0.1, with several gains (in a real run only one can be tried)
"""
import argparse, math, os, random
from multiprocessing import Pool

from model import SLOPE, Fit
from tune import WIDTH, draw_pair, next_centre

D, LOSS = 8, 6.0
NOISE = {"clock": 0.149, "16k": 0.176}  # sd of a pair's score, in MATCHES.md's games with today's nets
BIGGER = 1.6  # effects at 16,000 simulations over those at 10+0.1 (questions 8, 16, 22, 26)
SAME = 4  # pairs played at each drawn point here (only to save time; the real run draws a new point for each)


class Surface:
    def __init__(self, r, offset, loss=LOSS):
        self.o = [r.gauss(0, offset) for _ in range(D)]
        self.k = [loss * math.exp(r.gauss(0, 0.6)) for _ in range(D)]
        self.s = [r.uniform(-1, 1) for _ in range(D)]
        self.pairs = [(*r.sample(range(D), 2), r.uniform(-0.8, 0.8)) for _ in range(D)]
        self.zero = 0.0
        self.zero = self.elo([0.0] * D)

    def elo(self, x):
        """Over the defaults."""
        u = [a - b for a, b in zip(x, self.o)]
        t = 0.0
        for k, s, v in zip(self.k, self.s, u):
            e = max(min(s * v, 3.0), -3.0)
            t -= k * (2 * (math.exp(e) - e - 1) / (s * s) if abs(s) > 0.05 else v * v)
        for i, j, c in self.pairs:
            t -= c * math.sqrt(self.k[i] * self.k[j]) * u[i] * u[j] / 2
        return t - self.zero

    def possible(self):
        x, step = [0.0] * D, 0.5
        while step > 0.01:
            moved = False
            for i in range(D):
                for h in (step, -step):
                    y = x[:]
                    y[i] = min(max(y[i] + h, -2.5), 2.5)
                    if self.elo(y) > self.elo(x) + 1e-9:
                        x, moved = y, True
            step = step if moved else step / 2
        return self.elo(x)

    def moved(self, r, sd):
        m = Surface.__new__(Surface)
        m.__dict__.update(self.__dict__, o=[o + r.gauss(0, sd) for o in self.o], zero=0.0)
        m.zero = m.elo([0.0] * D)
        return m


def score(r, elo, noise, n):
    return 1 / (1 + 10 ** (-elo / 400)) + r.gauss(0, noise / math.sqrt(n))


def by_fit(r, surface, pairs, noise, scale=1.0, batches=5, width=WIDTH):
    fit, centre, limits = Fit(D), [0.0] * D, [(-2.5, 2.5)] * D
    for _ in range(batches):
        for _ in range(pairs // batches // SAME):
            x, z = draw_pair(r, centre, limits, width)
            s = score(r, scale * (surface.elo(x) - surface.elo(z)), noise, SAME)
            fit.add(x, z, s, SAME, (s - 0.5) ** 2 + noise ** 2 * (1 - 1 / SAME))
        centre = next_centre(fit.done(), centre, limits)
    return fit.best([(max(lo, c - 1), min(hi, c + 1)) for (lo, hi), c in zip(limits, centre)]), fit


def by_spsa(r, surface, pairs, noise, gain, c_end=1.0):
    x, a_big = [0.0] * D, 0.1 * pairs
    for k in range(pairs):
        c = c_end * (pairs / (k + 1)) ** 0.101
        a = gain * c_end ** 2 * ((a_big + pairs) / (a_big + k + 1)) ** 0.602
        sign = [r.choice((-1, 1)) for _ in range(D)]
        up = surface.elo([v + c * s for v, s in zip(x, sign)]) - surface.elo([v - c * s for v, s in zip(x, sign)])
        res = 4 * (score(r, up, noise, 1) - 0.5)  # wins less losses of the two games
        x = [min(max(v + a / c * res * s, -2.5), 2.5) for v, s in zip(x, sign)]
    return x


def one(job):
    name, seed, games, offset, loss, more = job
    r = random.Random(f"{seed}-{offset}")
    s = Surface(r, offset, loss)
    r = random.Random(f"{seed}-{offset}-{name}-{games}")
    told = None
    if name.startswith("fit"):
        if name.startswith("fit-16k"):
            x, fit = by_fit(r, s.moved(r, float(name.split("-m")[1])), games // 2, more * NOISE["16k"], BIGGER)
        else:
            w = float(name.split("-w")[1]) if "-w" in name else WIDTH
            b = int(name.split("-b")[1]) if "-b" in name else 5
            x, fit = by_fit(r, s, games // 2, more * NOISE["clock"], width=w, batches=b)
        told = fit.gain(x)
    else:
        x = by_spsa(r, s, games // 2, more * NOISE["clock"], float(name.split("-")[1]))
    return name, games, s.elo(x), s.possible(), told


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--games", default="20000,40000,80000")
    ap.add_argument("--offset", type=float, default=0.5)
    ap.add_argument("--loss", type=float, default=LOSS, help="median loss a step away, Elo")
    ap.add_argument("--noise", type=float, default=1.0, help="times the noise of a pair")
    ap.add_argument("--only", default="fit-clock,fit-16k-m0.2,fit-16k-m0.4,spsa-0.0003,spsa-0.001,spsa-0.003,spsa-0.01")
    a = ap.parse_args()
    jobs = [(m, s, g, a.offset, a.loss, a.noise) for g in map(int, a.games.split(",")) for m in a.only.split(",") for s in range(a.runs)]
    got = {}
    with Pool(a.jobs) as pool:
        for name, games, elo, possible, told in pool.imap_unordered(one, jobs, 4):
            got.setdefault((games, name), []).append((elo, possible, told))
    print(f"{a.runs} surfaces, best points {a.offset} steps (sd) from the defaults, a step costs {a.loss} Elo, noise x{a.noise}; Elo at 10+0.1 over the defaults")
    print("| games | method | possible | found: mean | +- of the mean | worst tenth | worse than the start | by its own fit | off by (sd) |\n|---|---|---|---|---|---|---|---|---|")
    for (games, name), v in sorted(got.items()):
        e = sorted(x[0] for x in v)
        n, m = len(e), sum(e) / len(e)
        se = math.sqrt(sum((x - m) ** 2 for x in e) / max(n - 1, 1) / n)
        own = [x[2] for x in v if x[2]]
        t = f"{sum(o[0] for o in own) / n:.1f} | {math.sqrt(sum((x[2][0] - x[0]) ** 2 for x in v) / n):.1f}" if own else "- | -"
        print(f"| {games} | {name} | {sum(x[1] for x in v) / n:.1f} | {m:+.1f} | {se:.1f} | {e[n // 10]:+.1f} | {sum(x < 0 for x in e) / n:.0%} | {t} |")


if __name__ == "__main__":
    main()
