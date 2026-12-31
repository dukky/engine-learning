"""Idea 4 of TREELOG.md: the last layer of the policy net learning inside the search, replayed: policy.py DIR."""
import sys, glob
import numpy as np
import numba as nb
from data import *

base = sys.argv[1]
TREES = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
rng = np.random.default_rng(1231)
ROWS = 4162
D = 257                                   # 256 units and a constant
# (moves and hidden layers stay on disk, in two files for all workers: they do not fit in memory)
nh = nm = 0
evs = []
new = not os.path.exists(f"{base}/all.hid")
fh, fm = (open(f"{base}/all.{x}", "wb" if new else "rb") for x in ("hid", "mv"))
for d in sorted(x for x in glob.glob(f"{base}/w*") if os.path.isdir(x)):
    e = np.fromfile(f"{d}/ev.bin", EV)
    k, n = os.path.getsize(f"{d}/hid.bin") // 512, os.path.getsize(f"{d}/mv.bin") // 12
    e = e[(e["hid"] < k) & (e["mv"] + e["n"] <= n) & (e["tree"] < TREES)]
    if whole(d) is not None:
        e = e[np.isin(e["tree"], whole(d))]
    if os.environ.get("TL_DEBUG"):
        e["tree"] //= int(os.environ["TL_DEBUG"])
    e["mv"] += nm; e["hid"] += nh
    nm += n; nh += k
    evs.append(e)
    if new:
        for f, x, z in ((fh, "hid", 512 * k), (fm, "mv", 12 * n)):
            with open(f"{d}/{x}.bin", "rb") as g:
                while z > 0:
                    y = g.read(min(z, 1 << 24)); f.write(y); z -= len(y)
fh.close(); fm.close()
E = np.concatenate(evs)
M = np.memmap(f"{base}/all.mv", MV, "r")
# the hidden layers stay halves (as bits); HALF turns them into numbers
H = np.asarray(np.memmap(f"{base}/all.hid", np.uint16, "r", shape=(nh, 256)))
HALF = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
# in order: tree, time, targets before the teachers of the same simulation
E = E[np.lexsort((E["mark"], E["sim"], E["tree"]))]
norm = float(np.mean(np.sum(HALF[H[rng.integers(0, len(H), 20000)]] ** 2, 1)))
CONST = np.float32(np.sqrt(norm) / 4)     # the constant's share of a step
norm += float(CONST) ** 2
print(f"{len(np.unique(E['tree']))} trees, {np.sum(E['mark']>0)} lessons, {np.sum(E['mark']==0)} targets; |h|^2 {norm:.1f}")

# targets that count: not proven, position not taught before
order_tree = E["tree"]
ok = np.zeros(len(E), bool)
b = np.flatnonzero(np.r_[True, order_tree[1:] != order_tree[:-1]])
ends = np.r_[b[1:], len(E)]
for i, j in zip(b, ends):
    taught = set()
    for q in range(i, j):
        if E["mark"][q]:
            taught.add(int(E["key"][q]))
        elif int(E["key"][q]) not in taught and E["proven"][q] == 0:
            ok[q] = True
tree_of = {int(E["tree"][i]): (i, j) for i, j in zip(b, ends)}
print(f"targets that count: {ok.sum()} ({np.sum(E['mark']==0)-ok.sum()} left out)")

mv0, n0, hid0, mark0 = E["mv"].astype(np.int64), E["n"].astype(np.int64), E["hid"].astype(np.int64), E["mark"].astype(np.int64)
row, logit, share = np.empty(nm, np.uint16), np.empty(nm, np.float32), np.empty(nm, np.float32)
for i in range(0, nm, 1 << 22):
    y = M[i:i + (1 << 22)]
    row[i:i + len(y)], logit[i:i + len(y)], share[i:i + len(y)] = y["row"], y["logit"], y["share"]
del M


@nb.njit(fastmath=True)
def standing(ids, mv0, n0, hid, H, row, logit, share, temp, rate, W, A, c):
    """One pass of steps; A sums W for the average."""
    z = np.zeros(256, np.float32); h = np.zeros(257, np.float32)
    for t in range(len(ids)):
        q = ids[t]
        a, n = mv0[q], n0[q]
        for d in range(256): h[d] = HALF[H[hid[q], d]]
        h[256] = c
        top = -1e9
        for k in range(n):
            s = logit[a + k]
            w = W[row[a + k]]
            x = np.float32(0)
            for d in range(257): x += w[d] * h[d]
            z[k] = (s + x) / temp
            top = max(top, z[k])
        tot = 0.0
        for k in range(n):
            z[k] = np.exp(z[k] - top); tot += z[k]
        lr = rate * (1 - t / len(ids))
        for k in range(n):
            g = np.float32(lr * (share[a + k] - z[k] / tot))
            w = W[row[a + k]]
            for d in range(257): w[d] += g * h[d]


@nb.njit(fastmath=True, parallel=True)
def losses(ids, mv0, n0, hid, H, row, logit, share, temp, W, c):
    out = np.zeros(len(ids))
    for t in nb.prange(len(ids)):
        q = ids[t]; a, n = mv0[q], n0[q]
        z = np.zeros(n)
        for k in range(n):
            w = W[row[a + k]]; x = w[256] * c
            for d in range(256): x += w[d] * HALF[H[hid[q], d]]
            z[k] = (logit[a + k] + x) / temp
        z -= z.max(); s = np.log(np.exp(z).sum())
        for k in range(n):
            if share[a + k] > 0: out[t] -= share[a + k] * (z[k] - s)
    return out


@nb.njit(fastmath=True)
def replay(tq, lq, mark0, sim, mv0, n0, hid, H, row, base_logit, share, tshare, temp, rate, low, high, tau, okq, c, slot):
    """Targets `tq` and lessons `lq` (both in order of time) of one tree, for all settings at once: loss of each target."""
    S = len(rate)
    out = np.zeros((len(tq), S)); 
    # compact rows
    used = 0
    for x in (tq, lq):
        for q in x:
            for k in range(n0[q]):
                r = row[mv0[q] + k]
                if slot[r] < 0:
                    slot[r] = used; used += 1
    W = np.zeros((S, used, 257), np.float32)
    scale = np.ones(S); last = 0
    z = np.zeros(256, np.float32); h = np.zeros(257, np.float32)
    i = j = 0
    while i < len(tq):
        lesson = j < len(lq) and sim[lq[j]] < sim[tq[i]]
        q = lq[j] if lesson else tq[i]
        a, n = mv0[q], n0[q]
        if not lesson and not okq[q]:
            i += 1; continue
        now = sim[q]
        for s in range(S):
            if tau[s] > 0: scale[s] *= 0.5 ** ((now - last) / tau[s])
        last = now
        for d in range(256): h[d] = HALF[H[hid[q], d]]
        h[256] = c
        for s in range(S):
            if lesson and (mark0[q] < low[s] or mark0[q] > high[s]): continue
            top = -1e9
            for k in range(n):
                w = W[s, slot[row[a + k]]]; x = np.float32(0)
                for d in range(257): x += w[d] * h[d]
                z[k] = (base_logit[a + k] + x * scale[s]) / temp
                top = max(top, z[k])
            tot = 0.0
            for k in range(n): tot += np.exp(z[k] - top)
            if lesson:
                for k in range(n):
                    g = np.float32(rate[s] * (share[a + k] - np.exp(z[k] - top) / tot) / scale[s])
                    w = W[s, slot[row[a + k]]]
                    for d in range(257): w[d] += g * h[d]
            else:
                lt = np.log(tot)
                for k in range(n):
                    if tshare[a + k] > 0: out[i, s] -= tshare[a + k] * (z[k] - top - lt)
        if lesson: j += 1
        else: i += 1
    for x in (tq, lq):
        for q in x:
            for k in range(n0[q]): slot[row[mv0[q] + k]] = -1
    return out


@nb.njit(parallel=True)
def add_base(ids, mv0, n0, hid, H, row, logit, W, c, out):
    for t in nb.prange(len(ids)):
        q = ids[t]
        for k in range(n0[q]):
            w = W[row[mv0[q] + k]]; x = w[256] * c
            for d in range(256): x += w[d] * HALF[H[hid[q], d]]
            out[mv0[q] + k] = logit[mv0[q] + k] + x


opening = E["tree"] % OPENINGS
fit = opening % 2 == 0
fa = fit & (opening // 2 % 2 == 0)
fb = fit & ~fa
teach, target = mark0 > 0, ok
low = []
SET = [(r, a, b, t) for r in (0.03, 0.1, 0.3, 1.0, 3.0) for a, b in ((32, 9999), (128, 9999), (512, 9999), (32, 32)) for t in (0.0, 10000.0)]
rate = np.array([s[0] for s in SET]) / norm
lo, hi, tau = (np.array([s[i] for s in SET], float) for i in (1, 2, 3))
sim = E["sim"].astype(np.int64)
u_all = None


def boot(d, g, draws=2000):
    u, i = np.unique(g, return_inverse=True)
    a, n = np.bincount(i, d), np.bincount(i)
    k = rng.integers(0, len(u), (draws, len(u)))
    return d.mean(), *np.percentile(a[k].sum(1) / n[k].sum(1), [2.5, 97.5])


def fmt(c):
    return f"{c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}]"


def train(ids, share, temp, r, passes=2):
    W = np.zeros((ROWS, D), np.float32)
    x = np.random.default_rng(5).permutation(np.concatenate([ids] * passes))
    standing(x, mv0, n0, hid0, H, row, logit, share, temp, np.float32(r / norm), W, W, CONST)
    return W


def run(share, tshare, label, other=False):
    zero = np.zeros((ROWS, D), np.float32)
    # the best temperature alone, then the standing correction (made on one half of the fitting games, judged on the other)
    f, h = np.flatnonzero(target & fit), np.flatnonzero(target & ~fit)
    L = lambda ids, W, t: losses(ids, mv0, n0, hid0, H, row, logit, tshare, t, W, CONST)
    temps = (0.85, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0)
    plain = {t: L(f, zero, t).mean() for t in temps}
    best = None
    for t in temps:
        for r in (0.003, 0.01, 0.03):
            Wa, Wb = train(np.flatnonzero(teach & fa), share, t, r), train(np.flatnonzero(teach & fb), share, t, r)
            v = np.concatenate([L(np.flatnonzero(target & fb), Wa, t), L(np.flatnonzero(target & fa), Wb, t)]).mean()
            if best is None or v < best[0]:
                best = (v, t, r, Wa, Wb)
    v, temp, r, Wa, Wb = best
    W0 = train(np.flatnonzero(teach & fit), share, temp, r)
    t0 = min(plain, key=plain.get)
    ls = L(h, W0, temp)
    print(f"{label}: unseen targets {len(h)}; loss as played (temperature 1.75) {L(h, zero, 1.75).mean():.4f}, best temperature {t0}: {L(h, zero, t0).mean():.4f}, standing correction (temperature {temp}, rate {r}): {ls.mean():.4f}")
    bl = np.zeros(len(logit), np.float32)
    for sel, W in ((fa, Wb), (fb, Wa), (~fit, W0)):
        add_base(np.flatnonzero(sel), mv0, n0, hid0, H, row, logit, W, CONST, bl)
    out = np.zeros((len(E), len(SET)))
    slot = np.full(ROWS, -1, np.int64)
    ts = sorted(tree_of)
    for z, t in enumerate(ts):
        i, j = tree_of[t]
        q = np.arange(i, j)
        lq = q[teach[q]]
        if other:                            # the lessons of a tree of another opening of the same half
            for step in range(1, len(ts)):
                o = ts[(z + 2 * step + 3) % len(ts)]
                if o % OPENINGS != t % OPENINGS and (o - t) % 2 == 0: break
            i2, j2 = tree_of[o]
            lq = np.arange(i2, j2); lq = lq[teach[lq]]
        tq = q[~teach[q]]
        if len(tq):
            out[tq] = replay(tq, lq, mark0, sim, mv0, n0, hid0, H, row, bl, share, tshare, temp, rate, lo, hi, tau, ok, CONST, slot)
    lf = np.zeros(len(E))
    lf[np.flatnonzero(target & fb)] = L(np.flatnonzero(target & fb), Wa, temp)
    lf[np.flatnonzero(target & fa)] = L(np.flatnonzero(target & fa), Wb, temp)
    lf[h] = ls
    k = out[f].mean(0).argmin()
    d = lf[h] - out[h, k]
    print(f"   learning in the tree beats the standing correction by {fmt(boot(d, opening[h]))} on unseen games, {np.mean(lf[f]-out[f,k]):+.4f} on the fitting ones; chosen: step {SET[k][0]}, marks {SET[k][1]:.0f} to {SET[k][2]:.0f}, half-life {SET[k][3]:.0f}", flush=True)
    if label == "REAL":
        for a in range(len(SET)):
            print(f"      step {SET[a][0]:5} marks {SET[a][1]}-{SET[a][2]} half-life {SET[a][3]:.0f}: fitting {np.mean(lf[f]-out[f,a]):+.4f}, unseen {np.mean(ls-out[h,a]):+.4f}")
        s = E["sim"][h]
        for a, b_ in ((6000, 15000), (15000, 30000), (30000, 45000), (45000, 60001)):
            x = (s >= a) & (s < b_)
            print(f"      policy asked for at simulation {a} to {b_}: {fmt(boot(d[x], opening[h][x]))}")
        # a move with a tiny prior that the truth likes
        print(f"      share of targets made better: {np.mean(d>0):.3f}")
        return bl, temp, k, d


bl, TEMP, _, _ = run(share, share, "REAL")
run(share, share, "CONTROL (lessons of another game)", other=True)


# planted: each tree has its own leaning for each row of the policy layer
def leaning(s, trees):
    out = share.copy()
    gain = []
    for t in trees:
        i, j = tree_of[t]
        u = np.random.default_rng((t, 9)).normal(0, s, ROWS).astype(np.float32)
        for q in range(i, j):
            a, n = mv0[q], n0[q]
            y = share[a:a + n] * np.exp(u[row[a:a + n]])
            y /= y.sum()
            out[a:a + n] = y
            if ok[q]:
                lp = lambda l: l - l.max() - np.log(np.exp(l - l.max()).sum())
                z = bl[a:a + n] / TEMP
                gain.append((y * lp(z + u[row[a:a + n]])).sum() - (y * lp(z)).sum())
    return out, np.mean(gain)


few = [t for t in tree_of if t % OPENINGS % 2 == 0][:300]
lo_, hi_ = 0.0, 3.0
for _ in range(12):
    s = (lo_ + hi_) / 2
    lo_, hi_ = (s, hi_) if leaning(s, few)[1] < 0.06 else (lo_, s)
ps, gn = leaning(s, list(tree_of))
print(f"planted leaning of size {s:.2f}: worth {gn:.4f} to who knows it")
run(ps, ps, "PLANTED")
