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


def load(base, name, dtype):
    parts = [np.fromfile(f"{d}/{name}.bin", dtype) for d in sorted(glob.glob(f"{base}/w*"))]
    return np.concatenate(parts)


def fens(base):
    return [l.rstrip("\n") for d in sorted(glob.glob(f"{base}/w*")) for l in open(f"{d}/fen.txt")]
