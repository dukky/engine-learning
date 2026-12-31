"""Looks taken after the first reading (they change no verdict): second.py DIR DIR2.
A: does the error correction, applied to every evaluation below a node, bring the node's mean nearer to the truth?
B: which part of the record does the work.  C: how often either would change the root's move."""
import os, sys, warnings
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from data import *

warnings.filterwarnings("ignore")
rng = np.random.default_rng(77)
R = load(sys.argv[1], "rec", REC)
O = load(sys.argv[1], "root", ROOT)
R2 = np.dtype(REC.descr[:REC.names.index("t")] + [("d", "<f4"), ("dc", "<f4")])
Z = load(sys.argv[2], "rec2", R2)
MARK = marks()[:40]


def boot(num, den, g):
    u, i = np.unique(g, return_inverse=True)
    a, b = np.bincount(i, num), np.bincount(i, den)
    k = rng.integers(0, len(u), (2000, len(u)))
    return a.sum() / b.sum(), *np.percentile(a[k].sum(1) / b[k].sum(1), [2.5, 97.5])


def cut(e0, e1, g):
    return "%.2f%% [%.2f, %.2f]" % tuple(100 * x for x in boot(e0 ** 2 - e1 ** 2, e0 ** 2, g))


ols = lambda X, y: np.linalg.lstsq(X, y, rcond=None)[0]

RD = np.full(len(R), np.nan)
if len(sys.argv) > 3:        # Rustduck's scores (judge.py), in the scale that values.py found
    j = np.load(sys.argv[3]); j = j[np.isfinite(j[:, 1])]
    RD[j[:, 0].astype(int)] = np.tanh(np.clip(j[:, 1], -30000, 30000) / 760)
# the two passes joined on tree, size and node
key = lambda a: a["tree"].astype(np.int64) * 2 ** 40 + a["level"].astype(np.int64) * 2 ** 24 + a["node"]
root_row = (Z["depth"] == 1) & (Z["sim"] == 60000)
A, RD = R[R["level"] > 1], RD[R["level"] > 1]
z = Z[~root_row]
z = z[np.argsort(key(z))]
so = np.argsort(key(A))
A, RD = A[so], RD[so]
both, ia, iz = np.intersect1d(key(A), key(z), return_indices=True)
A, z, RD = A[ia], z[iz], RD[ia]
assert np.array_equal(A["sums"], z["sums"])
L, G, T = A["level"], A["tree"] % OPENINGS, A["t"].astype(float)
m, F = A["sums"][:, 7] / L.astype(float), G % 2 == 0
print(f"{len(A)} nodes in both passes, {root_row.sum()} root moves")

print("\n== A. The correction applied to every evaluation below a node")
one = np.ones(len(A))
for l in (64, 256, 1024):
    x = L == l
    f, h = x & F, x & ~F
    X0 = np.column_stack([one, m])
    b0 = ols(X0[f], T[f])
    e0 = T[h] - X0[h] @ b0
    s = f"{l:5}: size of the shift {np.std(z['d'][h]):.4f}; "
    for n, c in (("real", z["d"]), ("keys handed round", z["dc"])):
        X1 = np.column_stack([one, m, c])
        b = ols(X1[f], T[f])
        s += f"{n}: fitted {cut(e0, T[h] - X1[h] @ b, G[h])} (factor {b[2]:+.2f}), as it stands {cut(T[h] - m[h], T[h] - m[h] - c[h], G[h])}; "
    print(s)

    if l < 1024 and np.isfinite(RD).any():
        f, h = x & F & np.isfinite(RD), x & ~F & np.isfinite(RD)
        b0, X1 = ols(X0[f], RD[f]), np.column_stack([one, m, z["d"]])
        b = ols(X1[f], RD[f])
        print(f"       judged by Rustduck: fitted {cut(RD[h] - X0[h] @ b0, RD[h] - X1[h] @ b, G[h])} (factor {b[2]:+.2f}), as it stands {cut(RD[h] - m[h], RD[h] - m[h] - z['d'][h], G[h])}; {h.sum()} nodes")
if os.environ.get("TL_ONLYA"):
    sys.exit()

print("\n== B. Parts of the record")


def columns(r):
    l = r["level"].astype(float)
    mm = r["sums"][:, 7] / l
    part = np.diff(np.column_stack([np.zeros(len(r)), r["sums"].astype(float)]), axis=1) / (l[:, None] / 8)
    k = r["kids"].astype(float)
    has = k[:, :, 1] > 0
    ev = np.maximum(r["evals"], 1)
    dis = (r["sown"] - r["snnue"]) / ev
    C = {"mean": [mm, np.log2(l)]}
    C["over time"] = [part[:, i] - mm for i in range(8)] + [mm - r["sums"][:, 3] / (l / 2)]
    C["spread"] = [np.sqrt(np.maximum(r["vsq"] / l - mm ** 2, 0))]
    C["own values"] = [r["v"] - mm]
    C["the nets' disagreement"] = [r["own"] - mm, r["nnue"] - mm, r["own"] - r["nnue"], abs(r["own"] - r["nnue"]), dis, r["sabs"] / ev, np.sqrt(np.maximum(r["ssq"] / ev - dis ** 2, 0))]
    C["values of the best moves"] = [np.where(has[:, i], k[:, i, 2] - mm, 0) for i in range(5)] + [np.where(has, k[:, :, 2], -9).max(1) - mm] + [np.where(k[:, i, 3] > 0, k[:, i, 2] - k[:, i, 4], 0) for i in range(5)]
    C["visits and priors"] = [k[:, i, 0] for i in range(5)] + [k[:, i, 1] / l for i in range(5)] + [k[:, i, 1] / l - 2 * k[:, i, 3] / l for i in range(5)] + [r[c] for c in ("kl", "back", "mass", "top")] + [(k[:, :, 3].argmax(1) != 0)]
    C["the rest"] = [r["evals"] / l, np.log1p(r["far"]), r["sdepth"] / l, r["ended"] / l, r["lost"], r["won"]] + [r[c] for c in ("moves", "seen", "check", "clock", "men")]
    return {n: np.nan_to_num(np.column_stack(c).astype(float)) for n, c in C.items()}


C = columns(A)
e = np.zeros(len(A)); sc = {}
for l in (64, 256, 1024):
    x = L == l
    X0 = np.column_stack([one, m])[x]
    e[x] = T[x] - X0 @ ols(X0[F[x]], T[x][F[x]])
    sc[l] = np.sqrt(np.mean(e[x & F] ** 2))
    e[x] /= sc[l]
trees = lambda: HistGradientBoostingRegressor(max_iter=250, learning_rate=0.04, max_leaf_nodes=12, min_samples_leaf=60, l2_regularization=20, random_state=1)
h = ~F
pred = {}
def fitted(names, extra=None):
    X = np.column_stack([C[n] for n in names] + ([] if extra is None else [extra]))
    return trees().fit(X[F], e[F]).predict(X[h])
allc = list(C)
full = fitted(allc)
curve = fitted(["mean"])
print("everything", cut(e[h], e[h] - full, G[h]))
print("only a curve in the mean", cut(e[h], e[h] - curve, G[h]))
print("everything, beyond that curve", cut(e[h] - curve, e[h] - full, G[h]))
for n in allc[1:]:
    print(f"   {n:28} alone with the mean {cut(e[h], e[h] - fitted(['mean', n]), G[h])}   without it {cut(e[h], e[h] - fitted([c for c in allc if c != n]), G[h])}")
print("everything and the error correction", cut(e[h], e[h] - fitted(allc, z["d"][:, None]), G[h]))

print("\n== C. The root's move")
r = Z[root_row & (Z["level"] >= 64)]
Cr = columns(r)
X, Xr = np.column_stack([C[n] for n in allc]), np.column_stack([Cr[n] for n in allc])
# (many moves of the root have more visits than any node of the log: sizes above 1,024 are read as 1,024)
Xr[:, 1] = np.minimum(Xr[:, 1], 10)
y = T - m
s = StandardScaler().fit(X[F])
w = np.where(L == 64, 1 / sc[64], np.where(L == 256, 1 / sc[256], 1 / sc[1024]))
t1 = trees().fit(X[F], y[F], sample_weight=w[F] ** 2)
dr = t1.predict(Xr)
look = {(int(a), int(b)): (c, d, q) for a, b, c, d, q in zip(r["tree"], r["node"], r["d"], r["dc"], dr)}


def visits(P, Q, N, c):
    lo, hi = Q.max() + 1e-9, Q.max() + c * np.sqrt(N) + 1
    for _ in range(60):
        lam = (lo + hi) / 2
        k = np.maximum(c * P * np.sqrt(N) / (lam - Q) - 1, 0)
        lo, hi = (lam, hi) if k.sum() > N else (lo, lam)
    return k


O = O[np.argsort(O["tree"], kind="stable")]
ts, b = np.unique(O["tree"], return_index=True)
out = {n: [] for n in ("error correction", "keys handed round", "record", "record, shifts dealt out")}
gap = {n: [] for n in out}
for t, a, q in zip(ts, b, np.r_[b[1:], len(O)]):
    o = O[a:q]
    if len(o) < 2 or (o["proven"] != 0).any() or t % OPENINGS % 2 == 0:
        continue
    N, P, V = o["visits"].sum(), o["prior"].astype(float), o["visits"]
    Q = -o["vsum"].astype(float) / V
    c = min(np.geomspace(0.3, 8, 15), key=lambda c: np.sum((np.log1p(visits(P, Q, N, c)) - np.log1p(V)) ** 2 * V))
    old = visits(P, Q, N, c).argmax()
    sh = np.array([look.get((int(t), int(k)), (0, 0, 0)) for k in o["node"]], float)
    big = np.flatnonzero(V >= 64)
    dealt = sh[:, 2].copy(); dealt[big] = sh[big, 2][rng.permutation(len(big))]
    jd = o["jvisits"].sum() > 0
    for n, d in zip(out, (sh[:, 0], sh[:, 1], sh[:, 2], dealt)):
        Q2 = Q - d
        new = visits(P, Q2, N, c).argmax()
        out[n].append((t % OPENINGS, new != old, jd, o["jvisits"].argmax() == old, o["jvisits"].argmax() == new, np.std(d[big]) if len(big) else 0))
        if jd:
            y_ = o["jvisits"] >= 2000
            y_ &= V >= 64
            if y_.sum() > 1:      # differences between moves: what they share changes no choice
                j, w_ = o["jmean"][y_].astype(float), np.ones(y_.sum())
                e0, e1 = Q[y_] - j, Q2[y_] - j
                gap[n].append((t % OPENINGS, np.sum((e0 - e0.mean()) ** 2), np.sum((e1 - e1.mean()) ** 2)))
for n, v in out.items():
    v = np.array(v, float); j = v[:, 2] == 1
    g_ = np.array(gap[n])
    q = boot(v[:, 1], np.ones(len(v)), v[:, 0])
    d = boot(g_[:, 1] - g_[:, 2], g_[:, 1], g_[:, 0])
    k = boot(v[j, 4] - v[j, 3], np.ones(j.sum()), v[j, 0])
    print(f"{n}: changes {100*q[0]:.1f}% [{100*q[1]:.1f}, {100*q[2]:.1f}] of {len(v)} root moves (shift between moves {v[:,5].mean():.4f}); the long root search's move is met in {100*v[j,3].mean():.1f}% before, {100*v[j,4].mean():.1f}% after, difference {100*k[0]:+.1f} [{100*k[1]:+.1f}, {100*k[2]:+.1f}] ({int(j.sum())} trees); squared error of the differences between root moves {100*d[0]:+.1f}% off [{100*d[1]:.1f}, {100*d[2]:.1f}]")
