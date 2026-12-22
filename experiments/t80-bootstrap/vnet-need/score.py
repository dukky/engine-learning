"""score.py LEAF_VALUES_BINARY OLD.mcn NEW.mcn : how a new value net compares with the old one on 21,000 search leaves labelled by
Stockfish (leafset/leaves.tsv.gz: half, opening, kind, root, root move, depth, expected score, fen). FOR SCORING ONLY, never train on it.
For each net: alone and mixed with the NNUE, at the leaf or after captures ("res"); the mix weight is chosen on half A, everything is
reported on half B, intervals resample openings. The gate is the log loss; subtree bias is the part that averaging over a tree leaves."""
import sys, os, gzip, subprocess, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); exe, old, new = sys.argv[1:4]; rng = np.random.default_rng(1)
L = [l.rstrip("\n").split("\t") for l in gzip.open(f"{H}/leafset/leaves.tsv.gz", "rt")]
o = subprocess.run([exe, old, new], input="\n".join(l[7] for l in L) + "\n", capture_output=True, text=True, check=True).stdout.splitlines()
V = np.array([[float(x) for x in l.split("\t")[1:]] for l in o]); y = np.array([float(l[6]) for l in L])
B = np.array([l[0] == "B" for l in L]); U = np.array([l[2] == "U" for l in L]); sg = np.array([1 - 2 * (int(l[5]) % 2) for l in L])
op = np.array([l[1] for l in L]); kid = np.array([l[3] + l[4] for l in L]); nn = np.tanh(V[:, 1] / 300)
lg = lambda x: np.arctanh(np.clip(x, -.995, .995))
def cal(x):
    X = np.c_[lg(x), np.ones(len(x))]; m = U & ~B; b = np.array([1.5, 0.])
    for _ in range(40):
        p = 1 / (1 + np.exp(-X[m] @ b)); w = p * (1 - p) + 1e-9; b = b + np.linalg.solve((X[m] * w[:, None]).T @ X[m], X[m].T @ (y[m] - p))
    return 1 / (1 + np.exp(-X @ b))
def ll(q): q = np.clip(q, 1e-6, 1 - 1e-6); z = np.clip(y, 1e-9, 1 - 1e-9); return -(y * np.log(q) + (1 - y) * np.log(1 - q)) + (z * np.log(z) + (1 - z) * np.log(1 - z))
Q = {"NNUE": cal(nn)}
for i, k in enumerate(("old", "new")):
    for j, r in enumerate(("", " res")):
        x = V[:, 2 + 2 * i + j]; Q[k + r] = cal(x); c = {w: cal(w * x + (1 - w) * nn) for w in (.2, .35, .5, .65, .8)}
        w = min(c, key=lambda w: ll(c[w])[U & ~B].mean()); Q[f"{k}{r} mixed"] = c[w]; print(f"{k}{r}: weight {w} chosen on half A")
        if k == "old" and not r: Q["today (0.35)"] = c[.35]
def groups(k, m): i = np.flatnonzero(m); u, v = np.unique(k[i], return_inverse=True); s = np.argsort(v, kind="stable"); return np.split(i[s], np.cumsum(np.bincount(v))[:-1])
SG = [g for g in groups(kid, ~U & B) if len(g) >= 6]
def bias(q):
    e = sg * (q - y); m = np.array([e[g].mean() for g in SG]); s = np.array([e[g].var(ddof=1) / len(g) for g in SG]); return np.sqrt(max(0, m.var(ddof=1) - s.mean()))
G = groups(op, U & B); base = ll(Q["today (0.35)"]); quiet = U & B & (V[:, 0] <= 0)
print("| value | log loss above floor | minus today | on leaves with no capture gain, minus today | subtree bias SD |\n|---|---|---|---|---|")
for k, q in Q.items():
    l = ll(q); d = l - base; bs = [np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))]) for _ in range(1000)]
    a = np.percentile([d[b].mean() for b in bs], [2.5, 97.5]); c = np.percentile([d[b][quiet[b]].mean() for b in bs], [2.5, 97.5])
    print(f"| {k} | {l[U & B].mean():.4f} | {d[U & B].mean():+.4f} [{a[0]:+.4f}, {a[1]:+.4f}] | {d[quiet].mean():+.4f} [{c[0]:+.4f}, {c[1]:+.4f}] | {bias(q):.3f} |")
