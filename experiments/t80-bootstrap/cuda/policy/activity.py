"""How busy is the first layer? activity.py VAL.f CLIP NET.pt...   One line per net: held-out loss, active units per position as the engine counts them
(output * 127 / CLIP rounds to 1 or more), groups of four with an active unit after a greedy grouping (made on one half of a sample, counted on the
other; as `group_units` of mcnet.rs, the first unit's order included), units that never fire, their total and those that the first net uses."""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
from train2 import Net, decode, evaluate

val = np.memmap(sys.argv[1], dtype=np.uint8, mode="r").reshape(-1, 384)
clip, first = float(sys.argv[2]), None


@torch.no_grad()
def active(net, step):
    out = []
    v = val[::step]
    for i in range(0, len(v), 4096):
        base, thr = decode(np.array(v[i:i + 4096]), "cuda", 1.0, False)[:2]
        out.append(net.sums(base, thr) * 127 / clip >= 0.5)
    return torch.cat(out)


def groups(on):
    x = on.float().T  # units x positions
    n, left = x.sum(1), torch.ones(len(x), dtype=torch.bool, device=x.device)
    order = []
    while left.any():
        any_ = None
        for k in range(4):
            c = n.clone() if any_ is None else n - 2 * (x @ (1 - any_))  # the most active, then the one that widens the group least
            c[~left] = -1e9
            u = int(c.argmax())
            order.append(u); left[u] = False
            any_ = x[u].clone() if any_ is None else torch.maximum(any_, x[u])
    return torch.tensor(order, device=x.device)


for path in sys.argv[3:]:
    w = torch.load(path, map_location="cuda")
    net = Net("fine", 1, w["b1"].shape[0], w["l2.weight"].shape[0]).to("cuda")
    net.load_state_dict(w); net.sum_rows = True
    on = active(net, 1)
    n = on.float().sum(1).mean().item()
    rate = on.float().mean(0)
    dead = rate == 0
    first = dead if first is None else first
    s = active(net, 24)
    order = groups(s[::2])
    g = s[1::2][:, order].view(-1, len(order) // 4, 4).any(2).float().sum(1).mean().item()
    print(os.path.basename(path), evaluate(net, val, "cuda"), f"active units {n:.1f}, groups {g:.1f}, never active {int(dead.sum())} (new {int((dead & ~first).sum())}), under 1 in 1,000 {int((rate < 1e-3).sum())}", flush=True)
