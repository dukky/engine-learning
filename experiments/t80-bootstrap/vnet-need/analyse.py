"""analyse.py DATA : tables and offline scores of RULES.md. DATA holds roots.tsv, leaves, lab.out, values.tsv
(leaf_values with v1 v2 r5), and optionally set.* + kids.out for the move test."""
import sys, os, glob, numpy as np
D = sys.argv[1]; rng = np.random.default_rng(1); NB = 1000
roots = [l.rstrip("\n").split("\t") for l in open(f"{D}/roots.tsv")]
half = {r[5]: (r[2], r[1]) for r in roots}
lab = {}
for l in open(f"{D}/lab.out"):
    c = l.rstrip("\n").split("\t")
    if c[1] != "None": lab[c[0]] = float(c[1])
val = {}
for l in open(f"{D}/values.tsv"):
    c = l.rstrip("\n").split("\t"); val[c[0]] = [float(x) for x in c[1:]]
U, Sx = [], []; nu = {}
allU = []
for l in open(f"{D}/leaves"):
    tag, kind, mv, vis, q, d, fen = l.rstrip("\n").split("\t")
    if tag not in half: continue
    if kind == "U":
        nu[tag] = nu.get(tag, 0) + 1; allU.append((tag, int(d), fen))
        if nu[tag] > 10: continue
    if fen in lab and fen in val: (U if kind == "U" else Sx).append((tag, mv, int(vis), int(d), fen))
def arr(R):
    t = np.array([half[r[0]][0] == "B" for r in R]); op = np.array([half[r[0]][1] for r in R])
    V = np.array([val[r[4]] for r in R]); es = np.array([lab[r[4]] for r in R])
    return t, op, V, es
def values(V):
    n = np.tanh(V[:, 1] / 300); g = {"NNUE": n}
    for i, k in enumerate(("v1", "v2", "r5")): g[k] = V[:, 2 + 2 * i]; g[k + "res"] = V[:, 3 + 2 * i]
    o = {"NNUE": n, "v1": g["v1"], "v1res": g["v1res"], "v2": g["v2"], "v2res": g["v2res"], "r5": g["r5"]}
    for k, w in (("v1", .2), ("v1", .35), ("v1", .5), ("v1", .65), ("v2", .35), ("r5", .2), ("r5", .35), ("r5", .5), ("r5", .65), ("v1res", .35), ("v1res", .65), ("v2res", .65)):
        o[f"mix{int(w*100)} {k}"] = w * g[k] + (1 - w) * n
    return o
lg = lambda x: np.arctanh(np.clip(x, -.995, .995))
def fit(x, y):
    X = np.c_[lg(x), np.ones(len(x))]; b = np.array([1.5, 0.])
    for _ in range(40):
        p = 1 / (1 + np.exp(-X @ b)); w = p * (1 - p) + 1e-9
        b = b + np.linalg.solve((X * w[:, None]).T @ X, X.T @ (y - p))
    return b
app = lambda b, x: 1 / (1 + np.exp(-(b[0] * lg(x) + b[1])))
def groups(k): u, i = np.unique(k, return_inverse=True); return [np.flatnonzero(i == j) for j in range(len(u))]
def boot(op, f):
    g = groups(op); v = []
    for _ in range(NB): v.append(f(np.concatenate([g[j] for j in rng.integers(0, len(g), len(g))])))
    return np.nanpercentile(np.array(v), [2.5, 97.5], axis=0)
rk = lambda v: np.argsort(np.argsort(v)).astype(float)
tU, oU, VU, eU = arr(U); tS, oS, VS, eS = arr(Sx); PU, PS = values(VU), values(VS)
cal = {k: fit(PU[k][~tU], eU[~tU]) for k in PU}
print(f"leaves U {len(U)} (report {tU.sum()}), S {len(Sx)} (report {tS.sum()}), roots {len(nu)}")
R = tU; y = eU[R]; op = oU[R]; Q = {k: app(cal[k], PU[k][R]) for k in PU}
ll = lambda q: -(y * np.log(q) + (1 - y) * np.log(1 - q)); ent = np.where((y > 0) & (y < 1), -(y * np.log(np.clip(y, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - y, 1e-9, 1))), 0)
# siblings on S leaves, report half
RS = np.flatnonzero(tS); sgn = np.array([1 if Sx[i][3] % 2 == 0 else -1 for i in RS]); opS = oS[RS]
kid = np.array([Sx[i][0] + "|" + Sx[i][1] for i in RS]); G = [g for g in groups(kid) if len(g) >= 6]
rt = np.array([Sx[RS[g[0]]][0] for g in G]); ro = np.array([opS[g[0]] for g in G]); ER = {k: sgn * (app(cal[k], PS[k][RS]) - eS[RS]) for k in PS}
pairs = [(a, b) for h in groups(rt) for x, a in enumerate(h) for b in h[x + 1:]]; PA = np.array(pairs); po = ro[PA[:, 0]]
def comp(e):
    m = np.array([e[g].mean() for g in G]); s = np.array([e[g].var(ddof=1) for g in G]); n = np.array([len(g) for g in G]); return m, s, n
def sib(k):  # variance of the subtree error that siblings do not share, per pair (unbiased)
    m, s, n = comp(ER[k]); a, b = PA.T; return ((m[a] - m[b]) ** 2 - s[a] / n[a] - s[b] / n[b]) / 2
SB = {k: sib(k) for k in ER}; CO = {k: comp(ER[k]) for k in ER}
print(f"subtrees {len(G)}, sibling pairs {len(PA)}")
print("| value | rank corr. | log loss above floor | RMS error | leaf noise SD | subtree bias SD | sibling bias SD |"); print("|---|---|---|---|---|---|---|")
sq = lambda v: np.sign(v) * np.sqrt(abs(v))
for k in PU:
    x = Q[k]; m, s, n = CO[k]; tot = lambda j: sq(np.var(m[j], ddof=1) - np.mean(s[j] / n[j]))
    c1 = np.corrcoef(rk(x), rk(y))[0, 1]
    a = boot(op, lambda j: (np.corrcoef(rk(x[j]), rk(y[j]))[0, 1], (ll(x) - ent)[j].mean(), np.sqrt(((x - y)[j] ** 2).mean()))); b = boot(ro, tot); c = boot(po, lambda j: sq(SB[k][j].mean()))
    f = lambda v, z: f"{v:.3f} [{z[0]:.3f}, {z[1]:.3f}]"
    print(f"| {k} | {f(c1, a[:, 0])} | {f((ll(x) - ent).mean(), a[:, 1])} | {f(np.sqrt(((x-y)**2).mean()), a[:, 2])} | {np.sqrt(s.mean()):.3f} | {f(tot(np.arange(len(m))), b)} | {f(sq(SB[k].mean()), c)} |")
def shared(a, b):
    ma, mb = CO[a][0], CO[b][0]; cw = np.array([np.cov(ER[a][g], ER[b][g])[0, 1] / len(g) for g in G]); va, vb = [CO[k][1] / CO[k][2] for k in (a, b)]
    f = lambda j: (np.cov(ma[j], mb[j])[0, 1] - cw[j].mean()) / np.sqrt((np.var(ma[j], ddof=1) - va[j].mean()) * (np.var(mb[j], ddof=1) - vb[j].mean())); return f(np.arange(len(ma))), boot(ro, f)
for a, b in (("v1", "NNUE"), ("v1res", "NNUE"), ("v2", "v1")): c, z = shared(a, b); print(f"bias shared {a} / {b}: correlation {c:.2f} [{z[0]:.2f}, {z[1]:.2f}]; leaf errors {np.corrcoef(ER[a], ER[b])[0,1]:.2f}")
print("\nRMS error of an average over n leaves (report half):")
for k in ("NNUE", "v1", "v1res", "mix35 v1", "mix65 v1res"):
    m, s, n = CO[k]; b2 = np.mean(m ** 2) - np.mean(s / n); print(f"  {k:12}", " ".join(f"n={q}: {np.sqrt(b2 + s.mean() / q):.3f}" for q in (1, 4, 16, 64, 10**6)))
# paired differences on the known games
known = [("mix35 v1", "NNUE", "+80"), ("mix35 v1", "v1", "+349"), ("NNUE", "v1", "+269"), ("mix35 r5", "mix50 r5", "+48"), ("mix50 r5", "mix65 r5", "+70"), ("mix35 r5", "mix20 r5", "tied, +10"), ("mix35 v2", "mix35 v1", "tied, +24"), ("mix35 v1", "mix35 r5", "tied, +27"),
         ("mix35 v1res", "mix35 v1", "?"), ("mix65 v1res", "mix35 v1", "? q6b"), ("v1res", "mix35 v1", "? q6c"), ("v1res", "NNUE", "?"), ("mix65 v2res", "mix65 v1res", "?")]
print("\nPaired, first minus second; positive = the first is better on every score"); print("| first | second | games (Elo) | rank corr. | log loss | sibling bias variance x1000 |"); print("|---|---|---|---|---|---|")
for a, b, g in known:
    d = ll(Q[b]) - ll(Q[a]); z = boot(op, lambda j: (np.corrcoef(rk(Q[a][j]), rk(y[j]))[0, 1] - np.corrcoef(rk(Q[b][j]), rk(y[j]))[0, 1], d[j].mean())); r = np.corrcoef(rk(Q[a]), rk(y))[0, 1] - np.corrcoef(rk(Q[b]), rk(y))[0, 1]
    w = 1000 * (SB[b] - SB[a]); zz = boot(po, lambda j: w[j].mean())
    print(f"| {a} | {b} | {g} | {r:+.3f} [{z[0,0]:+.3f}, {z[1,0]:+.3f}] | {d.mean():+.4f} [{z[0,1]:+.4f}, {z[1,1]:+.4f}] | {w.mean():+.2f} [{zz[0]:+.2f}, {zz[1]:+.2f}] |")
# classes
def feats(fen):
    b = fen.split()[0]; w = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}; men = sum(c.isalpha() for c in b); bal = sum(w[c.lower()] * (1 if c.isupper() else -1) for c in b if c.isalpha())
    np_ = sum(w[c.lower()] for c in b if c.isalpha() and c.lower() != "p"); 
    cnt = lambda s: tuple(b.count(c) for c in s); W, B = cnt("NBRQ"), cnt("nbrq"); imb = W != B and (W[0] + W[1], W[2], W[3]) != (B[0] + B[1], B[2], B[3])
    return np_, abs(bal), imb, men
try:
    import chess; chk = lambda f: chess.Board(f).is_check()
except ImportError: chk = lambda f: False
def table(F, chks, gain, dep, w=None):
    npm, bal, imb, men = np.array(F, float).T; return {"non-pawn material > 45": npm > 45, "21-45": (npm > 20) & (npm <= 45), "<= 20": npm <= 20, "<= 7 men": men <= 7, "material level": bal == 0, "1-2 pawns up": (bal > 0) & (bal < 3), "3-5": (bal >= 3) & (bal <= 5), "> 5": bal > 5, "piece imbalance": imb > 0,
        "in check": chks, "winning capture pending": gain > 0, "gain >= 300": gain >= 300, "quiet": ~chks & (gain <= 0), "depth 1-4": dep <= 4, "5-8": (dep > 4) & (dep <= 8), "9-14": (dep > 8) & (dep <= 14), "15+": dep > 14}
FU = [feats(r[4]) for r in U]; CU = np.array([chk(r[4]) for r in U]); T = table(FU, CU, VU[:, 0], np.array([r[3] for r in U]))
T["reference 0.35-0.65"] = abs(eU - .5) <= .15; T["reference decided (<.1 or >.9)"] = abs(eU - .5) > .4
print("\n| class | share of leaves | NNUE RMS / signed | v1 | v1res | mix35 v1 | mix65 v1res | v1res minus NNUE, squared error x1000 |"); print("|---|---|---|---|---|---|---|---|")
for c, M in T.items():
    j = np.flatnonzero(M[R]); s = [f"{np.sqrt(((Q[k][j]-y[j])**2).mean()):.3f} / {(Q[k][j]-y[j]).mean():+.3f}" for k in ("NNUE", "v1", "v1res", "mix35 v1", "mix65 v1res")]
    d = 1000 * ((Q["v1res"] - y) ** 2 - (Q["NNUE"] - y) ** 2); mm = M[R]; z = boot(op, lambda i: d[i][mm[i]].mean())
    print(f"| {c} | {M.mean():.3f} | " + " | ".join(s) + f" | {d[j].mean():+.1f} [{z[0]:+.1f}, {z[1]:+.1f}] (n {len(j)}) |")
# the move test
kf = f"{D}/kids.out"
if os.path.exists(kf):
    K = {}
    for l in open(kf):
        c = l.rstrip("\n").split("\t"); K[c[0]] = 1 - float(c[1])
    mv = {}
    for l in open(f"{D}/kids.map"): i, m, f = l.rstrip("\n").split("\t"); mv[i, m] = 1.0 if f == "mate" else 0.5 if f == "draw" else K.get(f)
    sets = {}
    for f in glob.glob(f"{D}/set.*"):
        if not f.endswith(".in"):
            for l in open(f): i, m = l.split(); sets.setdefault(os.path.basename(f).split(".")[1], {})[i] = mv.get((i, m))
    oo = {r[0]: r[1] for r in roots}; print("\nMOVE TEST (8,000 simulations): expected score of the move, difference x1000, all openings")
    for a, b, g in (("mix35", "nnue", "+80"), ("mix35", "own", "+349"), ("nnue", "own", "+269"), ("r5w35", "r5w50", "+48"), ("r5w50", "r5w65", "+70"), ("r5w35", "r5w20", "tied, +10"), ("v2mix35", "mix35", "tied, +24"), ("mix35", "r5w35", "+107 (p1b/r5 policy)"), ("res35", "mix35", "?"), ("res65", "mix35", "? q6b"), ("ownres", "mix35", "? q6c"), ("ownres", "own", "?")):
        if a in sets and b in sets:
            I = [i for i in sets[a] if sets[a][i] is not None and sets[b].get(i) is not None]; d = 1000 * np.array([sets[a][i] - sets[b][i] for i in I]); z = boot(np.array([oo[i] for i in I]), lambda j: d[j].mean()); print(f"| {a} | {b} | {g} | {d.mean():+.1f} [{z[0]:+.1f}, {z[1]:+.1f}] | n {len(I)}, moves differ {np.mean(d != 0):.2f} |")
