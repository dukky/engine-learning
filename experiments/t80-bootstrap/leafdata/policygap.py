"""Reads `mcts_uci policygap` output (net 3, part a, in ../vnet-RULES.md): KL from the search's visits to the policy, on game and on tree positions."""
import sys
import numpy as np

R, by, deep = [], np.zeros((4, 2)), np.zeros((3, 2))
import re
for f in sys.argv[1:]:
    for l in open(f):
        if l[0] == "T":
            x = np.array([int(v) for v in re.findall(r"\d+", l)][1:], float).reshape(-1, 2)
            by += x[:4]; deep += x[4:7]
        elif l.count("|") == 2 and l.endswith("\n"):
            h, v, p = l[2:].split("|")
            h, v, p = h.split(), np.array(v.split(), float), np.array(p.split(), float)
            if v.sum() < 5000 or abs(float(h[6])) > 0.999:  # settled by the solver
                R.append((int(h[0]), h[1], None)); continue
            R.append((int(h[0]), h[1], (v / v.sum(), p, int(h[2]), float(h[4]), abs(float(h[6])))))
print("settled by the solver, left out:", {k: f"{np.mean([r[2] is None for r in R if r[1] == k]):.1%}" for k in "gve"})
R = [r for r in R if r[2]]
root, kind = np.array([r[0] for r in R]), np.array([r[1] for r in R])
H = np.array([-(v[v > 0] * np.log(v[v > 0])).sum() for _, _, (v, *_) in R])
nl = np.array([len(r[2][0]) for r in R])


def kl(T):
    out = []
    for h, (_, _, (v, p, *_)) in zip(H, R):
        q = p / T; m = q.max(); q = q - m - np.log(np.exp(q - m).sum())
        out.append(-(v * q).sum() - h)
    return np.array(out)


g, v, e = (kind == k for k in "gve")
Ts = np.arange(0.5, 2.01, 0.05)
K = {T: kl(T) for T in Ts}
best = {k: min(Ts, key=lambda T: K[T][m].mean()) for k, m in (("g", g), ("v", v), ("e", e))}
D, top = K[best["g"]], np.array([r[2][0].argmax() == r[2][1].argmax() for r in R])
qh, qn = np.quantile(H[g], [.2, .4, .6, .8]), np.quantile(nl[g], [1 / 3, 2 / 3])
cell = np.digitize(H, qh) * 3 + np.digitize(nl, qn)


def gap(m, w):  # w: how often each row counts
    wg, wm = np.bincount(cell[g], w[g], 15), np.bincount(cell[m], w[m], 15)
    use = wm > 0
    r = np.where(use, wg / np.maximum(wm, 1e-9), 0)[cell[m]] * w[m]
    ok = use[cell[g]]
    return (r * D[m]).sum() / r.sum() - (w[g] * D[g])[ok].sum() / w[g][ok].sum()


rng, ids = np.random.default_rng(1), np.unique(root)
boot = [np.bincount(rng.choice(ids, len(ids)), minlength=ids.max() + 1)[root].astype(float) for _ in range(1000)]
print(f"{len(ids)} roots; temperature that fits best: {({k: round(float(x), 2) for k, x in best.items()})}")
for name, m in (("T80", g), ("tree, by visits", v), ("tree, evenly", e)):
    print(f"{name:16} n {m.sum()}  KL {D[m].mean():.4f} (own temperature {K[best[kind[m][0]]][m].mean():.4f})  entropy {H[m].mean():.3f}  legal {nl[m].mean():.1f}  best move {top[m].mean():.1%}")
one = np.ones(len(R))
for name, m in (("by visits", v), ("evenly", e)):
    lo, hi = np.quantile([gap(m, w) for w in boot], [.025, .975])
    print(f"gap to T80 at equal entropy and moves, {name}: {gap(m, one):+.4f} [{lo:+.4f}, {hi:+.4f}]")
least = np.array([r[2][3] for r in R]); depth = np.array([r[2][2] for r in R])
for a, b in ((0, .01), (.01, .05), (.05, .2), (.2, 1.1)):
    m = v & (least >= a) & (least < b)
    if m.sum() > 20: print(f"  smallest prior {a}-{b}: n {m.sum()} KL {D[m].mean():.4f} best move {top[m].mean():.1%} entropy {H[m].mean():.2f}")
s = lambda x: " ".join(f"{a:.0%}/{b:.0%}" for a, b in x / x.sum(0))
print("calls/visits by smallest prior on the way (<1%, <5%, <20%, rest):", s(by), "| by depth (1-2, 3-5, 6+):", s(deep))
