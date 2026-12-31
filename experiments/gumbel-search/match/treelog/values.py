"""Ideas 1 to 3 of TREELOG.md, read from the log: values.py DIR. Rules: TREELOG.md."""
import sys, warnings
import numpy as np
import numpy.lib.recfunctions
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data import *

warnings.filterwarnings("ignore")
base = sys.argv[1]
rng = np.random.default_rng(1231)
R = load(base, "rec", REC)
S = load(base, "snap", SNAP)
O = load(base, "root", ROOT)
G = R["tree"] % OPENINGS          # the opening
FIT = G % 2 == 0
KEYN = ["pawns", "material", "last move", "last move + pawns", "last two moves"]
print(f"{len(np.unique(R['tree']))} trees, {len(np.unique(G))} openings, {len(R)} judged nodes, {len(S)} snapshot nodes")


def cut(e0, e1, g, draws=2000):
    """Share of the squared error taken off, with its interval over openings."""
    u, i = np.unique(g, return_inverse=True)
    a, b = np.bincount(i, e0 ** 2), np.bincount(i, e1 ** 2)
    k = rng.integers(0, len(u), (draws, len(u)))
    d = 1 - b[k].sum(1) / a[k].sum(1)
    return 1 - b.sum() / a.sum(), *np.percentile(d, [2.5, 97.5])


def show(c):
    return f"{100 * c[0]:6.2f}% [{100 * c[1]:.2f}, {100 * c[2]:.2f}]"


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


L = R["level"]
m = np.where(L > 1, R["sums"][:, 7] / L, R["v"]).astype(float)
half = np.where(L > 1, R["sums"][:, 3] / (L / 2), 0).astype(float)
T = R["t"].astype(float)
JUDGES = {"other exploration": "t_expl", "value net alone": "t_own", "Rustduck's net alone": "t_nnue"}

if len(sys.argv) > 2:
    # Rustduck's score in the scale of the truth: tanh(score / s) with a factor, both fitted on the fitting openings
    j = np.load(sys.argv[2])
    j = j[np.isfinite(j[:, 1])]
    i, c = j[:, 0].astype(int), np.clip(j[:, 1], -30000, 30000)
    f = FIT[i]
    s = min(range(60, 1500, 10), key=lambda s: np.mean((np.tanh(c[f] / s) - T[i][f]) ** 2))
    R = np.lib.recfunctions.append_fields(R, "t_rd", np.full(len(R), np.nan, "f4"), usemask=False)
    R["t_rd"][i] = np.tanh(c / s)
    JUDGES["Rustduck, 100,000 nodes"] = "t_rd"
    print(f"Rustduck's scores: tanh(score / {s}) on {len(i)} nodes")
print("\n== The truth itself")
for l in (1, 64, 256, 1024):
    x = L == l
    e = m[x] - T[x]
    s = f"level {l}: {x.sum()} nodes, proven {np.mean(R['tproven'][x]):.3f}, mean squared error of the mean {np.mean(e**2):.5f} (without proven {np.mean(e[R['tproven'][x]==0]**2):.5f}), truth at half its length against whole {np.mean((R['thalf'][x]-T[x])**2):.5f}"
    for n, c in JUDGES.items():
        y = x & np.isfinite(R[c])
        if y.any():
            s += f"; {n}: truth differs {np.mean((R[c][y]-T[y])**2):.5f}, errors correlate {np.corrcoef(m[y]-T[y], m[y]-R[c][y])[0,1]:.3f}"
    print(s)

# ---------------------------------------------------------------- 1
print("\n== 1. Error correction")
POW = (0.0, 0.5, 1.0)
idx = np.flatnonzero((L == 64) | (L == 1))
order = np.argsort(R["tree"][idx], kind="stable")
idx = idx[order]
# (the rows of a tree lie together)
sb = np.flatnonzero(np.r_[True, S["tree"][1:] != S["tree"][:-1]])
st, se = S["tree"][sb], np.append(sb[1:], len(S))
assert len(np.unique(st)) == len(st)
where = {t: (a, b) for t, a, b in zip(st, sb, se)}
n = len(idx)
Sw, Se, Cw, Ce, Aw, Ae = (np.zeros((n, 5, 3)) for _ in range(6))   # real keys, dealt out anew, and with ancestors
AFTER = bool(os.environ.get("TL_AFTER"))     # a later look: the search-wide means unweighted too, only idea 1
B = np.zeros((n, 4 if AFTER else 2))
off = lambda t, k: np.random.default_rng((int(t), int(k))).normal()
offs = np.zeros((n, 5))
for t in np.unique(R["tree"][idx]):
    if t not in where:
        continue
    a, b = where[t]
    s = S[a:b]
    node = s["node"].astype(np.int64)
    pos = {int(x): i for i, x in enumerate(node)}
    par = np.array([pos.get(int(p), -1) for p in s["parent"]])
    dep = s["depth"].astype(int)
    bydepth = [np.flatnonzero(dep == d) for d in range(dep.max() + 1)]
    W = (s["vsum"] - s["v"]) / (s["visits"] - 1.0)
    e = np.clip(s["v"], -1, 1) - W
    sg = np.where(s["white"] == 1, 1.0, -1.0)
    w = (s["visits"] - 1.0)[:, None] ** np.array(POW)[None]
    perm = np.random.default_rng(int(t)).permutation(len(s))
    for q in range(np.searchsorted(R["tree"][idx], t), np.searchsorted(R["tree"][idx], t, "right")):
        r = R[idx[q]]
        ok = s["key"] != r["key"]
        up = np.zeros(len(s), bool)
        i = pos.get(int(r["node"]) if r["level"] == 64 else int(r["near"]), -1)
        while i >= 0:
            up[i] = True
            i = par[i]
        if r["level"] == 64:
            down = np.zeros(len(s), bool)
            i = pos[int(r["node"])]
            down[i] = True
            for d in range(dep[i] + 1, len(bydepth)):
                x = bydepth[d]
                down[x] = down[par[x]]
            ok &= ~down
        no = ok & ~up
        use = no if r["level"] == 64 else ok
        sr = 1.0 if r["white"] else -1.0
        ww = w[use, 1]
        B[q, :2] = (ww @ e[use]) / ww.sum(), sr * (ww @ (e * sg)[use]) / ww.sum()
        if AFTER:
            B[q, 2:] = e[use].mean(), sr * (e * sg)[use].mean()
        for k in range(5):
            if r["keys"][k] == 0:
                continue
            ek = e * sg * sr if k < 2 else e
            for keys, u, dw, de in ((s["keys"][:, k], use, Sw, Se), (s["keys"][perm, k], use, Cw, Ce), (s["keys"][:, k], no, Aw, Ae)):
                y = u & (keys == r["keys"][k])
                if y.any():
                    dw[q, k], de[q, k] = w[y].sum(0), ek[y] @ w[y]
            offs[q, k] = off(t, r["keys"][k]) * (sr if k < 2 else 1)

g1, lev = G[idx], L[idx]
fit1 = g1 % 2 == 0
v1 = np.clip(R["v"][idx].astype(float), -1, 1)
err = v1 - T[idx]


def q1(sw, se, err, sel, label, choose=None):
    """Chooses on the fitting openings (four folds), reads the others once."""
    X0 = np.column_stack([np.ones(n), v1, B])
    f, h = sel & fit1, sel & ~fit1
    folds = g1 // 2 % 4
    best = None
    opts = [(k, p, c) for p in range(3) for c in (0.3, 1, 3, 10, 30) for k in [0, 1, 2, 3, 4, -1]] if choose is None else [choose]
    def feats(o):
        k, p, c = o
        kap = c * 15 ** POW[p]
        x = se[:, :, p] / (sw[:, :, p] + kap)
        return np.column_stack([X0, x if k < 0 else x[:, k]])
    alone = {}
    for o in opts:
        X, s1, s0 = feats(o), 0, 0
        for z in range(4):
            tr, te = f & (folds != z), f & (folds == z)
            s1 += np.sum((err[te] - X[te] @ ols(X[tr], err[tr])) ** 2)
            s0 += np.sum((err[te] - X0[te] @ ols(X0[tr], err[tr])) ** 2)
        c = 1 - s1 / s0
        if o[0] not in alone or c > alone[o[0]][0]:
            alone[o[0]] = (c, o)
        if best is None or c > best[0]:
            best = (c, o)
    o = best[1]
    X = feats(o)
    b0, b1 = ols(X0[f], err[f]), ols(X[f], err[f])
    e0, e1 = err[h] - X0[h] @ b0, err[h] - X[h] @ b1
    c = cut(e0, e1, g1[h])
    name = "all five" if o[0] < 0 else KEYN[o[0]]
    print(f"{label}: {show(c)}  chosen: {name}, weight visits^{POW[o[1]]}, shrink {o[2]}; coefficient {np.round(b1[X0.shape[1]:], 2)}; {h.sum()} unseen nodes, squared error {np.mean(err[h]**2):.4f}, after what is taken out first {np.mean(e0**2):.4f}")
    if choose is None and label.startswith("REAL"):
        for k, (c, o2) in sorted(alone.items()):
            X = feats(o2)
            print(f"      {('all five' if k < 0 else KEYN[k]):18} fitting games {100*c:5.2f}%, unseen {show(cut(e0, err[h] - X[h] @ ols(X[f], err[f]), g1[h]))}, has other nodes: {np.mean(sw[h][:, max(k,0), 0] > 0):.2f}, median {np.median(sw[h][:, max(k,0), 0]):.0f}")
    return o, b1, e0, e1


chosen = {}
for l in (64, 1):
    sel = lev == l
    nm = "nodes with 64 visits" if l == 64 else "new leaves"
    print("--", nm)
    chosen[l] = q1(Sw, Se, err, sel, "REAL")
    if l == 1:
        q1(Aw, Ae, err, sel, "  without its ancestors")
        for i, (c, no_) in enumerate([(sel & (R["tproven"][idx] == 0), "  without proven truths")]):
            q1(Sw, Se, err, c, no_)
    q1(Cw, Ce, err, sel, "CONTROL (keys dealt out anew)")
    for k in range(5):
        a = np.sqrt(0.1 / 0.9 * np.mean((err[sel] - np.mean(err[sel])) ** 2))
        o = a * offs[:, k]
        q1(Sw, Se + Sw * o[:, None, None] * (np.arange(5) == k)[None, :, None], err + o, sel, f"PLANTED 10% on {KEYN[k]}")
    print("   the error of the mean at 64 visits instead:" if l == 64 else "", end="")
    if l == 64:
        q1(Sw, Se, m[idx] - T[idx], sel, "")
    for nme, c in JUDGES.items():
        y = sel & np.isfinite(R[c][idx])
        if y.sum() < 200:
            continue
        t2 = np.nan_to_num(R[c][idx].astype(float))
        q1(Sw, Se, v1 - t2, y, f"  judge: {nme}", choose=chosen[l][0])

if AFTER:
    sys.exit()
# ---------------------------------------------------------------- 2
print("\n== 2. Fading")
trend = m - half
blocks = np.diff(np.column_stack([np.zeros(len(R)), R["sums"].astype(float)]), axis=1) / (np.maximum(L, 8) / 8)[:, None]


def q2(trend, T, label, sel=None, quiet=False):
    red, sig = [], []
    A0, A1, A2 = {}, {}, {}
    parts = []
    for l in (64, 256, 1024):
        x = (L == l) & np.isfinite(T) & (True if sel is None else sel)
        f, h = x & FIT, x & ~FIT
        if not h.any():
            continue
        X0, X1 = np.column_stack([np.ones(len(m)), m]), np.column_stack([np.ones(len(m)), m, trend])
        b1 = ols(X1[f], T[f])
        e0, e1 = T[h] - X0[h] @ ols(X0[f], T[f]), T[h] - X1[h] @ b1
        c = cut(e0, e1, G[h])
        sig.append(b1[2])
        parts.append((e0 / np.sqrt(np.mean(e0 ** 2)), e1 / np.sqrt(np.mean(e0 ** 2)), G[h]))
        # weights falling geometrically, factor chosen on the fitting games
        best = min(((np.mean((T[f] - Z[f] @ ols(Z[f], T[f])) ** 2), r) for r in (1, .95, .9, .8, .7, .6, .5, .4) for Z in [np.column_stack([np.ones(len(m)), blocks @ (r ** np.arange(7, -1, -1.0)) / sum(r ** np.arange(7, -1, -1.0))])]))[1]
        Z = np.column_stack([np.ones(len(m)), blocks @ (best ** np.arange(7, -1, -1.0)) / sum(best ** np.arange(7, -1, -1.0))])
        e2 = T[h] - Z[h] @ ols(Z[f], T[f])
        if not quiet:
            print(f"   {l:5} visits: {show(c)}, factor on the trend {b1[2]:+.3f}; mean kept x{b1[1]:.3f}; plain mean's squared error {np.mean((T[h]-m[h])**2):.5f}, after constant and factor {np.mean(e0**2):.5f}; fading weights (x{best} an eighth): {show(cut(e0, e2, G[h]))}")
    if not parts:
        return
    c = cut(*[np.concatenate([p[i] * (1 / np.sqrt(len(p[2]))) if i < 2 else p[i] for p in parts]) for i in range(3)])
    print(f"{label}: {show(c)}, factors {np.round(sig, 3)}")
    return sig


sig2 = q2(trend, T, "REAL")
sh = trend.copy()
for l in (64, 256, 1024):
    x = np.flatnonzero(L == l)
    sh[x] = trend[rng.permutation(x)]
q2(sh, T, "CONTROL (trends dealt out)", quiet=True)
pl = T.copy()
for l in (64, 256, 1024):
    x = L == l
    X = np.column_stack([np.ones(x.sum()), m[x]])
    rt, rT = trend[x] - X @ ols(X, trend[x]), T[x] - X @ ols(X, T[x])
    pl[x] += np.sqrt(0.08 / 0.92 * np.var(rT) / np.var(rt)) * rt
q2(trend, pl, "PLANTED 8%", quiet=True)
q2(trend, T, "  without proven truths", sel=R["tproven"] == 0, quiet=True)
for nme, c in JUDGES.items():
    q2(trend, R[c].astype(float), f"  judge: {nme}", quiet=True)

# ---------------------------------------------------------------- 3
print("\n== 3. The node's record")
rec = np.flatnonzero(L > 1)
r = R[rec]
l = r["level"].astype(float)
mm = m[rec]
ev = np.maximum(r["evals"], 1)
kids = r["kids"].astype(float).copy()
kn = kids[:, :, 1] > 0
C = {}
for k in range(8):
    C[f"part{k}"] = blocks[rec, k] - mm
C["m"], C["loglevel"] = mm, np.log2(l)
C["trend"], C["spread"] = mm - half[rec], np.sqrt(np.maximum(r["vsq"] / l - mm ** 2, 0))
C["v"], C["own"], C["nnue"] = r["v"] - mm, r["own"] - mm, r["nnue"] - mm
C["dis0"], C["absdis0"] = r["own"] - r["nnue"], np.abs(r["own"] - r["nnue"])
C["dis"], C["absdis"], C["sddis"] = (r["sown"] - r["snnue"]) / ev, r["sabs"] / ev, np.sqrt(np.maximum(r["ssq"] / ev - ((r["sown"] - r["snnue"]) / ev) ** 2, 0))
C["evals"] = r["evals"] / l
for k in range(5):
    C[f"prior{k}"], C[f"share{k}"] = kids[:, k, 0], kids[:, k, 1] / l
    C[f"q{k}"] = np.where(kn[:, k], kids[:, k, 2] - mm, 0)
    C[f"grow{k}"] = kids[:, k, 1] / l - 2 * kids[:, k, 3] / l
    C[f"qmove{k}"] = np.where(kids[:, k, 3] > 0, kids[:, k, 2] - kids[:, k, 4], 0)
C["bestq"] = np.where(kn, kids[:, :, 2], -9).max(1) - mm
C["bestwas"] = (kids[:, :, 3].argmax(1) != 0).astype(float)
for c in ("kl", "back", "mass", "top"):
    C[c] = r[c]
C["far"], C["meandepth"], C["depth"] = r["far"], r["sdepth"] / l, r["depth"]
C["ended"], C["lost"], C["won"] = r["ended"] / l, r["lost"], r["won"]
for c in ("moves", "seen", "check", "clock", "men", "quick"):
    C[c] = r[c]
names = list(C)
X = np.nan_to_num(np.column_stack([np.asarray(C[c], float) for c in names]))
g3, f3 = G[rec], FIT[rec]
free = [names.index("m"), names.index("loglevel")]
Tr = T[rec]


def residual(T, ok=None):
    e = np.zeros(len(T))
    for q in (64, 256, 1024):
        x = l == q
        A = np.column_stack([np.ones(len(T)), mm])
        f = x & f3 if ok is None else x & f3 & ok
        e[x] = T[x] - A[x] @ ols(A[f], T[f])
    # each size counts the same
    for q in (64, 256, 1024):
        e[l == q] /= np.sqrt(np.mean(e[(l == q) & f3 & (True if ok is None else ok)] ** 2))
    return e


class Squares:
    def fit(self, X, y):
        self.s = StandardScaler().fit(X)
        self.r = RidgeCV(np.logspace(0, 5, 11)).fit(self.f(X), y)
        return self
    def f(self, X):
        Z = np.clip(self.s.transform(X), -5, 5)
        t = [names.index(c) for c in ("trend", "bestq", "dis", "v", "q0")]
        return np.column_stack([Z, Z ** 2] + [Z * Z[:, [i]] for i in t])
    def predict(self, X):
        return self.r.predict(self.f(X))


class Net:
    def fit(self, X, y):
        self.s = StandardScaler().fit(X)
        self.n = [MLPRegressor(hidden_layer_sizes=(16,), alpha=3.0, learning_rate_init=0.002, early_stopping=True, max_iter=60, random_state=i).fit(np.clip(self.s.transform(X), -5, 5), y) for i in range(3)]
        return self
    def predict(self, X):
        return np.mean([n.predict(np.clip(self.s.transform(X), -5, 5)) for n in self.n], 0)


class Trees:
    def fit(self, X, y):
        self.m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.04, max_leaf_nodes=12, min_samples_leaf=60, l2_regularization=20, random_state=1).fit(X, y)
        return self
    def predict(self, X):
        return self.m.predict(X)


MODELS = {"ridge with squares": Squares, "16 hidden units": Net, "boosted trees": Trees}


def q3(X, T, label, ok=None, only=None):
    ok = np.ones(len(T), bool) if ok is None else ok
    e = residual(np.nan_to_num(T), ok)
    f, h = np.flatnonzero(f3 & ok), np.flatnonzero(~f3 & ok)
    cv = {}
    for k, M in MODELS.items():
        if only and k != only:
            continue
        s = 0
        for a, b in GroupKFold(4).split(f, groups=g3[f]):
            s += np.sum((e[f[b]] - M().fit(X[f[a]], e[f[a]]).predict(X[f[b]])) ** 2)
        cv[k] = 1 - s / np.sum(e[f] ** 2)
    k = max(cv, key=cv.get)
    out = {}
    for q in (MODELS if label == "REAL" else [k]):
        p = MODELS[q]().fit(X[f], e[f]).predict(X[h])
        out[q] = cut(e[h], e[h] - p, g3[h])
        if label == "REAL":
            print(f"   {q}: fitting games {100*cv[q]:.2f}%, unseen {show(out[q])}; by size " + ", ".join(f"{z}: {show(cut(e[h][l[h]==z], (e[h]-p)[l[h]==z], g3[h][l[h]==z]))}" for z in (64, 256, 1024)))
    print(f"{label}: {show(out[k])}  ({k})", flush=True)
    return k


k3 = q3(X, Tr, "REAL")
# records exchanged between nodes with nearly the same mean and size
Xs = X.copy()
for q in (64, 256, 1024):
    x = np.flatnonzero(l == q)
    x = x[np.argsort(mm[x])]
    for a in range(0, len(x), 20):
        y = x[a:a + 20]
        Xs[y] = X[rng.permutation(y)]
Xs[:, free] = X[:, free]
q3(Xs, Tr, "CONTROL (records exchanged)", only=k3)
e = residual(Tr)
fx = np.tanh(6 * C["trend"]) * (C["share0"] > 0.6) + 0.7 * np.tanh(8 * C["dis"]) * (C["spread"] > np.median(C["spread"]))
sd = {q: np.sqrt(np.mean((Tr - mm)[l == q] ** 2)) for q in (64, 256, 1024)}
fx = (fx - fx.mean()) / fx.std() * np.sqrt(0.15 / 0.85) * np.array([sd[q] for q in l])
q3(X, Tr + fx, "PLANTED 15%", only=k3)
q3(X, Tr, "  without proven truths", ok=r["tproven"] == 0, only=k3)
for nme, c in JUDGES.items():
    if np.isfinite(r[c]).sum() > 200:
        q3(X, r[c].astype(float), f"  judge: {nme}", ok=np.isfinite(r[c]), only=k3)
print("columns alone (ridge with squares would need them all; here the correlation with the remaining error):")
cc = [(abs(np.corrcoef(X[f3, i], e[f3])[0, 1]), names[i]) for i in range(X.shape[1]) if X[f3, i].std() > 0]
print("  ", ", ".join(f"{b} {a:.3f}" for a, b in sorted(cc, reverse=True)[:12]))

# ---------------------------------------------------------------- the root's move
print("\n== How often the root's move would change (exploration formula, old values against new)")
MARK = marks()[:40]


def visits(P, Q, N, c):
    lo, hi = Q.max() + 1e-9, Q.max() + c * np.sqrt(N) + 1
    for _ in range(60):
        lam = (lo + hi) / 2
        k = np.maximum(c * P * np.sqrt(N) / (lam - Q) - 1, 0)
        lo, hi = (lam, hi) if k.sum() > N else (lo, lam)
    return k


O = O[np.argsort(O["tree"], kind="stable")]
ot, ob = np.unique(O["tree"], return_index=True)
oe = np.append(ob[1:], len(O))
b2 = sig2[2]
fixo, fixb = chosen[1][0], chosen[1][1]
res = {k: [] for k in ("fading", "fading, shuffled", "error correction", "error correction, shuffled")}
for t, a, b in zip(ot, ob, oe):
    o = O[a:b]
    if len(o) < 2 or (o["proven"] != 0).any() or t % OPENINGS % 2 == 0 or t not in where:
        continue
    N, P = o["visits"].sum(), o["prior"].astype(float)
    Q = -o["vsum"].astype(float) / o["visits"]
    c = min(np.geomspace(0.3, 8, 15), key=lambda c: np.sum((np.log1p(visits(P, Q, N, c)) - np.log1p(o["visits"])) ** 2 * o["visits"]))
    old = visits(P, Q, N, c).argmax()
    tr = np.zeros(len(o))
    for k in range(len(o)):
        s = o["sums"][k]
        z = np.isfinite(s)
        if o["visits"][k] >= 16:
            tr[k] = -(o["vsum"][k] / o["visits"][k] - np.interp(o["visits"][k] / 2, np.append(MARK[z], o["visits"][k]), np.append(s[z], o["vsum"][k])) / (o["visits"][k] / 2))
    # error correction: the mean correction of the snapshot nodes below each move
    i, j = where[t]
    s = S[i:j]
    node = {int(x): q for q, x in enumerate(s["node"])}
    top = np.full(len(s), -1)
    place = {int(x): q for q, x in enumerate(o["node"])}
    for q in range(len(s)):
        top[q] = place.get(int(s["node"][q]), top[node[int(s["parent"][q])]] if int(s["parent"][q]) in node else -1)
    e = np.clip(s["v"], -1, 1) - (s["vsum"] - s["v"]) / (s["visits"] - 1.0)
    sg = np.where(s["white"] == 1, 1.0, -1.0)
    ks = [fixo[0]] if fixo[0] >= 0 else range(5)
    w = (s["visits"] - 1.0) ** POW[fixo[1]]
    corr = np.zeros(len(s))
    for n_, k in enumerate(ks):
        _, inv = np.unique(s["keys"][:, k], return_inverse=True)
        ek = e * sg if k < 2 else e
        x = (np.bincount(inv, w * ek)[inv] - w * ek) / (np.bincount(inv, w)[inv] - w + fixo[2] * 15 ** POW[fixo[1]])
        corr += fixb[4 + n_] * x * (sg if k < 2 else 1)
    rs = 1.0 if s["white"][0] else -1.0
    # own share of the leaves: visits not explained by snapshot children
    kidv = np.bincount([node.get(int(p), 0) for p in s["parent"][1:]], s["visits"][1:], len(s))
    ow = np.maximum(s["visits"] - kidv, 1)
    d = np.array([np.sum((ow * corr * sg * rs)[top == k]) / max(np.sum(ow[top == k]), 1) for k in range(len(o))])
    pm = np.random.default_rng(int(t)).permutation(len(o))
    big = o["visits"] >= 64
    def swap(z):
        z = z.copy(); y = np.flatnonzero(big); z[y] = z[y[np.argsort(pm[y])]]; return z
    for name, Q2 in (("fading", Q + b2 * tr), ("fading, shuffled", Q + b2 * swap(tr)), ("error correction", Q - d), ("error correction, shuffled", Q - swap(d))):
        new = visits(P, Q2, N, c).argmax()
        j_ = o["jvisits"].sum() > 0
        gain = (o["jmean"][new] - o["jmean"][old]) if j_ and new != old and o["jvisits"][new] >= 200 and o["jvisits"][old] >= 200 else np.nan
        to = np.nan if not j_ or new == old else float(o["jvisits"].argmax() == new) - float(o["jvisits"].argmax() == old)
        res[name].append((t % OPENINGS, new != old, gain, to, np.sqrt(np.mean((Q2 - Q)[big] ** 2)) if big.any() else 0, o["visits"].argmax() == old))
for k, v in res.items():
    v = np.array(v, float)
    u, i = np.unique(v[:, 0], return_inverse=True)
    a, b = np.bincount(i, v[:, 1]), np.bincount(i)
    z = rng.integers(0, len(u), (2000, len(u)))
    q = np.percentile(a[z].sum(1) / b[z].sum(1), [2.5, 97.5])
    gz = v[:, 3][np.isfinite(v[:, 3])]
    print(f"{k}: {100*v[:,1].mean():.1f}% [{100*q[0]:.1f}, {100*q[1]:.1f}] of {len(v)} trees (size of the shift {v[:,4].mean():.4f}); judged by the long root search: {int((gz>0).sum())} towards its move, {int((gz<0).sum())} away, {int((gz==0).sum())} neither; mean value gained {np.nanmean(v[:,2]):+.4f}; the formula alone gives the played move in {100*v[:,5].mean():.0f}%")
