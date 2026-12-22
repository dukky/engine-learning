"""Paired comparison of policy or value nets (.pt from train2.py) on the same held-out records.

  compare_nets.py --val val200k.w --device mps BASE.pt OTHER.pt ...
Per net: loss, top-1 (all, ply 20-79), and the difference to the first net with a 95% interval.
Records are in game order, so neighbours are correlated: the interval comes from means of
blocks of consecutive records (--block, default 1000), not from single records.
It covers the choice of positions only, not the training seed.
"""
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from train2 import REC, Net, decode


def load(path, device):
    sd = torch.load(path, map_location=device)
    heads = ("pol.weight" in sd) + 2 * ("v1.weight" in sd)
    net = Net({0: "plain", 4608: "threat", 13824: "fine", 27648: "finepin"}[len(sd["thr"]) if "thr" in sd else 0], heads, sd["base"].shape[1], sd["l2.weight"].shape[0]).to(device)
    net.load_state_dict(sd)
    return net.eval()


@torch.no_grad()
def scores(net, val, device):
    loss, top = [], []
    for i in range(0, len(val), 8192):
        base, thr, head, probs, vt = decode(np.array(val[i:i + 8192]), device, 1.0, net.heads & 1)
        pl, vl = net(base, thr)
        if pl is not None:
            ok = head >= 0
            g = torch.gather(pl, 1, head.clamp(min=0)).masked_fill(~ok, -1e9)
            pt = probs * ok
            pt = pt / pt.sum(1, keepdim=True).clamp(min=1e-9)
            loss.append(-(pt * F.log_softmax(g, 1)).sum(1).cpu().numpy())
            top.append((g.argmax(1) == 0).float().cpu().numpy())
        else:
            loss.append(-(vt * F.log_softmax(vl, 1)).sum(1).cpu().numpy())
            top.append(np.zeros(len(vt), np.float32))
    return np.concatenate(loss), np.concatenate(top)


def interval(d, block, mask=None):
    if mask is None:
        mask = np.ones(len(d), bool)
    n = len(d) // block
    s = np.array([d[i * block:(i + 1) * block][mask[i * block:(i + 1) * block]].sum() for i in range(n)])
    w = np.array([mask[i * block:(i + 1) * block].sum() for i in range(n)])
    m = s.sum() / w.sum()
    return m, 1.96 * np.sqrt(((s - m * w) ** 2).sum() * n / (n - 1)) / w.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--block", type=int, default=1000)
    ap.add_argument("--flags", help="output of `convert unquiet`: also give the loss on quiet and unquiet records")
    ap.add_argument("nets", nargs="+")
    a = ap.parse_args()
    val = np.memmap(a.val, dtype=np.uint8, mode="r").reshape(-1, REC)
    ply = np.array(val[:, 58:60]).copy().view(np.uint16)[:, 0]
    mid = (ply >= 20) & (ply < 80)
    uq = np.fromfile(a.flags, dtype=np.uint8) > 0 if a.flags else None
    torch.set_num_threads(1)
    ref = None
    for p in a.nets:
        l, t = scores(load(p, a.device), val, a.device)
        line = f"{p.split('/')[-1]:20} loss {l.mean():.4f} top1 {100*t.mean():.2f} mid {100*t[mid].mean():.2f}"
        if ref:
            dl, el = interval(l - ref[0], a.block)
            dm, em = interval(100 * (t - ref[1]), a.block, mid)
            line += f" | loss {dl:+.4f} +-{el:.4f}  mid {dm:+.2f} +-{em:.2f}"
        else:
            ref = (l, t)
        if uq is not None:
            for name, m in (("quiet", ~uq), ("unquiet", uq)):
                line += f" | {name} {l[m].mean():.4f}"
                if ref and ref[0] is not l:
                    line += " ({:+.4f} +-{:.4f})".format(*interval(l - ref[0], a.block, m))
        print(line, flush=True)


if __name__ == "__main__":
    main()
