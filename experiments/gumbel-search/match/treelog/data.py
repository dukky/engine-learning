"""Columns of the files of `mcts_uci treelog` (src/mcts/fast/log.rs)."""
import glob, os
import numpy as np

U, F, I = "<u4", "<f4", "<i4"
REC = np.dtype([("tree", U), ("level", U), ("node", U), ("depth", U), ("created", U), ("sim", U), ("key", U), ("white", U), ("near", U),
                ("keys", U, 5), ("v", F), ("own", F), ("nnue", F), ("sums", F, 8), ("vsq", F), ("kids", F, (5, 5)),
                ("kl", F), ("back", F), ("mass", F), ("top", F), ("evals", U), ("sown", F), ("snnue", F), ("sabs", F), ("ssq", F),
                ("far", U), ("sdepth", F), ("ended", U), ("lost", U), ("won", U), ("moves", U), ("seen", U), ("check", U), ("clock", U), ("men", U), ("quick", U),
                ("t", F), ("thalf", F), ("tbest", F), ("tproven", F), ("t_expl", F), ("p_expl", F), ("t_own", F), ("p_own", F), ("t_nnue", F), ("p_nnue", F)])
SNAP = np.dtype([("tree", U), ("node", U), ("parent", U), ("depth", U), ("visits", U), ("key", U), ("white", U), ("proven", I), ("keys", U, 5), ("v", F), ("vsum", F)])
EV = np.dtype([("tree", U), ("mark", U), ("node", U), ("sim", U), ("depth", U), ("proven", F), ("visits", U), ("key", U), ("n", U), ("mv", U), ("hid", U)])
MV = np.dtype([("row", U), ("logit", F), ("share", F)])
ROOT = np.dtype([("tree", U), ("k", U), ("node", U), ("visits", U), ("vsum", F), ("prior", F), ("proven", I), ("moves", U), ("jvisits", U), ("jmean", F), ("sums", F, 40)])
OPENINGS = 1818


def marks():
    v = {j * k for k in range(1, 9) for j in (8, 32, 128)}
    b = 1024
    while b < 1 << 20:
        v |= {b + b // 4, b + b // 2, b + b // 4 * 3, 2 * b}
        b *= 2
    return np.array(sorted(v))


def whole(d):
    """The trees that a worker finished (it writes their numbers to its log)."""
    f = d + ".log"
    return np.array([int(x) for x in open(f) if x.strip().isdigit()]) if os.path.exists(f) else None


def load(base, name, dtype):
    dirs = sorted(x for x in glob.glob(f"{base}/w*") if os.path.isdir(x))
    # (one array filled piece by piece: the snapshots do not fit in memory twice)
    out, n = np.empty(sum(os.path.getsize(f"{d}/{name}.bin") // dtype.itemsize for d in dirs), dtype), 0
    for d in dirs:
        a, w = np.fromfile(f"{d}/{name}.bin", dtype), whole(d)
        a = a if w is None else a[np.isin(a["tree"], w)]
        out[n:n + len(a)] = a
        n += len(a)
    a = out[:n]
    if os.environ.get("TL_DEBUG"):       # a trial log of a few trees: numbered from 0
        a["tree"] = a["tree"] // int(os.environ["TL_DEBUG"])
    return a


def fens(base):
    """In the order of `load(base, "rec", REC)`."""
    out = []
    for d in sorted(x for x in glob.glob(f"{base}/w*") if os.path.isdir(x)):
        a, w, f = np.fromfile(f"{d}/rec.bin", REC), whole(d), [l.rstrip("\n") for l in open(f"{d}/fen.txt")]
        out += f[:len(a)] if w is None else [f[i] for i in np.flatnonzero(np.isin(a["tree"], w))]
    return out
