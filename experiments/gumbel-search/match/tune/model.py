"""The settings as numbers in steps, and a quadratic of the Elo fitted to pairs of games (standard library only).

A pair is two games on one opening with colours swapped, one side at x, the other at z. Its score for x, less a half,
is taken as SLOPE * (f(x) - f(z)) with f(x) = sum b_i x_i + sum q_ij x_i x_j, in Elo, x in steps from the defaults.
The coefficients have a normal prior (PRIOR), so little data moves little; the best point is that of the fitted f in the box.
"""
import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
SLOPE = math.log(10) / 1600  # of the score at 0 Elo
# mean and standard deviation in Elo: of b_i a step; of the square of a step (a loss); of the product of two steps
PRIOR = {"b": (0.0, 4.0), "square": (-6.0, 3.0), "cross": (0.0, 1.5)}
NO_PRIOR = {"b": (0.0, 1000.0), "square": (0.0, 1000.0), "cross": (0.0, 1000.0)}  # the data alone


def load_settings(path=os.path.join(HERE, "settings.json")):
    return json.load(open(path))["settings"]


def value(s, x):
    """The setting's value at x steps, inside its limits."""
    return min(max(s["start"] * s["step"] ** x if s["scale"] == "log" else s["start"] + s["step"] * x, s["lo"]), s["hi"])


def values(settings, x):
    return {s["name"]: round(value(s, a), 5) for s, a in zip(settings, x)}


def point(settings, v):
    return [steps(s, v[s["name"]]) for s in settings]


def steps(s, v):
    return math.log(v / s["start"]) / math.log(s["step"]) if s["scale"] == "log" else (v - s["start"]) / s["step"]


def env(settings, x):
    """`NAME=value ...` for the engine's environment. "times": the value is a multiple of that other setting."""
    v = values(settings, x)
    return " ".join(f"{s['env']}={v[s['name']] * v.get(s.get('times'), 1.0):.4f}" for s in settings)


def box(settings):
    return [(steps(s, s["lo"]), steps(s, s["hi"])) for s in settings]


def features(x):
    d = len(x)
    return list(x) + [x[i] * x[j] for i in range(d) for j in range(i, d)]


def cholesky(a):
    n = len(a)
    l = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(p * q for p, q in zip(l[i][:j], l[j][:j]))
            l[i][j] = math.sqrt(s) if i == j else s / l[j][j]
    return l


def solve(l, y):
    """x with l l^T x = y."""
    n, z = len(y), []
    for i in range(n):
        z.append((y[i] - sum(p * q for p, q in zip(l[i], z))) / l[i][i])
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (z[i] - sum(l[k][i] * x[k] for k in range(i + 1, n))) / l[i][i]
    return x


class Fit:
    """Sums over the pairs; `add` them, then `done`."""

    def __init__(self, d, prior=PRIOR):
        self.d, self.n, self.yy = d, 0, 0.0
        kinds = ["b"] * d + ["square" if i == j else "cross" for i in range(d) for j in range(i, d)]
        self.mean, self.sd = [prior[k][0] for k in kinds], [prior[k][1] for k in kinds]
        m = len(kinds)
        self.xx, self.xy = [[0.0] * (i + 1) for i in range(m)], [0.0] * m

    def add(self, x, z, score, n=1, sq=None):
        """`n` pairs at these points with mean score `score` for x (and mean square `sq` of score - 1/2)."""
        f = [SLOPE * (p - q) for p, q in zip(features(x), features(z))]
        y = score - 0.5
        for i, fi in enumerate(f):
            if fi:
                w, row = n * fi, self.xx[i]
                self.xy[i] += w * y
                for j in range(i + 1):
                    row[j] += w * f[j]
        self.n += n
        self.yy += n * (y * y if sq is None else sq)

    def done(self):
        """Coefficients (posterior mean) `c`; `noise`: standard deviation of a pair's score."""
        m, var = len(self.xy), max(self.yy, 1e-3) / max(self.n, 1)
        for _ in range(3):  # the noise follows from the fit, the weight of the prior from the noise
            a = [[self.xx[i][j] / var + (1 / self.sd[i] ** 2 if i == j else 0.0) for j in range(i + 1)] for i in range(m)]
            self.l = cholesky(a)
            self.c = solve(self.l, [y / var + mu / s ** 2 for y, mu, s in zip(self.xy, self.mean, self.sd)])
            fit = sum(c * y for c, y in zip(self.c, self.xy))
            full = sum(self.c[i] * self.c[j] * self.xx[i][j] * (1 if i == j else 2) for i in range(m) for j in range(i + 1))
            var = max((self.yy - 2 * fit + full) / max(self.n, 1), 1e-4)
        self.noise = math.sqrt(var)
        return self

    def gain(self, x, z=None):
        """Elo of x over z (the defaults), and its standard deviation under the model."""
        f = [p - q for p, q in zip(features(x), features(z or [0.0] * self.d))]
        return sum(p * q for p, q in zip(self.c, f)), math.sqrt(max(sum(p * q for p, q in zip(f, solve(self.l, f))), 0.0))

    def error(self, i):
        """Standard deviation of coefficient i."""
        return math.sqrt(solve(self.l, [float(j == i) for j in range(len(self.c))])[i])

    def best(self, limits):
        """The highest point of the fitted f inside `limits` (per setting), one setting after another until it stands still."""
        d, k, q = self.d, self.d, {}
        for i in range(d):
            for j in range(i, d):
                q[i, j] = q[j, i] = self.c[k]
                k += 1
        tops = []
        for start in ([0.0] * d, [(lo + hi) / 2 for lo, hi in limits]):
            x = [min(max(v, lo), hi) for v, (lo, hi) in zip(start, limits)]
            for _ in range(500):
                moved = 0.0
                for i, (lo, hi) in enumerate(limits):
                    g = self.c[i] + sum(q[i, j] * x[j] for j in range(d) if j != i)
                    s = q[i, i]
                    new = min(max(-g / (2 * s), lo), hi) if s < 0 else max((lo, hi), key=lambda v: g * v + s * v * v)
                    moved, x[i] = max(moved, abs(new - x[i])), new
                if moved < 1e-6:
                    break
            tops.append(x)
        return max(tops, key=lambda x: self.gain(x)[0])
