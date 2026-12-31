"""Checks of train_policy.py against train3.py's reference (autograd) for nets with extra parts. Needs the card, about two minutes.

Limits, fixed before the first run (31 Dec), those of check.py: gradients within 1e-5 (relative L2) of autograd in double precision, or no further from it than 1.2
times autograd in single precision; loss within 1e-6; the changes of 20 whole steps no further from double precision than 1.5 times single precision's (the largest
of three runs with the batch in other orders).
usage: check4.py RECORDS(full, 768 B each, a training stream) L2C HEADS REL THIRD MOVES MCOLS [WEIGHTS.pt of the plain net, H1 2048]
"""
import sys
import numpy as np
import torch
from train_policy import Fast
from train3 import Net4

B, REC = 4096, 768
raw = np.fromfile(sys.argv[1], dtype=np.uint8, count=20 * B * REC).reshape(20, B, REC)
l2c, heads, rel, third, moves, mcols = map(int, sys.argv[2:8])
bad = 0


def make(dbl=False):
    torch.manual_seed(1)
    n = Net4(2048 if len(sys.argv) > 8 else 1024, 256, l2c, heads, bool(rel), bool(third), moves, mcols)
    if len(sys.argv) > 8:
        sd = torch.load(sys.argv[8], map_location="cpu", weights_only=True)
        for k, m in (("l2.weight", l2c), ("l2.bias", l2c), ("pol.weight", heads), ("pol.bias", heads)):
            sd[k] = sd[k].repeat(*([m] + [1] * (sd[k].dim() - 1)))
        n.load_state_dict(sd, strict=False)
    with torch.no_grad():  # parts that start at 0 or alike are moved apart, or a mistake in them would not show
        g = torch.Generator().manual_seed(2)
        for k, p in n.named_parameters():
            if k in ("rel", "l3.weight", "l3.bias", "l2.weight", "pol.weight", "mv"):
                p += torch.randn(p.shape, generator=g) * 0.01
    n = n.to("cuda")
    return n.double() if dbl else n


def rl2(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp(min=1e-30)).item()


def auto(n, r):
    r = torch.from_numpy(r).cuda()
    n.zero_grad()
    tot = 0.0
    for i in range(0, B, 1024):  # (double precision of a whole batch does not fit beside the rest)
        l = n.loss(r[i:i + 1024])[0].sum() / B
        l.backward(); tot += l.item()
    return tot, {k: p.grad.clone() for k, p in n.named_parameters()}


def feed(f, r):
    f.raw.copy_(torch.from_numpy((r if rel or moves else r[:, :384]).copy().reshape(-1)))


ld, gd = auto(make(True), raw[0]); ls, gs = auto(make(), raw[0])
with torch.no_grad():
    for exact in (False, True):
        f = Fast(make(), B, exact_order=exact)
        feed(f, raw[0]); f.forward_backward()
        g, l = f.grads(), f.loss.mean().item()
        print(f"exact {exact}: loss {l:.8f}, autograd {ls:.8f}, double {ld:.8f}")
        bad += not abs(l - ld) < 1e-6 * ld
        for k in gd:
            e, c = rl2(g[k], gd[k]), rl2(gs[k], gd[k])
            bad += not e < max(1e-5, 1.2 * c)
            print(f"  {k:12s} new {e:.1e}   autograd {c:.1e}")
opt = lambda n: torch.optim.AdamW(n.parameters(), lr=1e-3, weight_decay=1e-5)
f, d = Fast(make(), B), make(True)
w0 = {k: p.detach().clone() for k, p in f.net.named_parameters()}
od, cs = opt(d), [make() for _ in range(3)]
oc = [opt(c) for c in cs]
orders = [np.arange(B)] + [np.random.default_rng(i).permutation(B) for i in range(2)]
for r in raw:
    for c, o, p in zip(cs, oc, orders):
        auto(c, r[p]); o.step()
    auto(d, r); od.step()
    with torch.no_grad():
        feed(f, r); f.forward_backward(); f.step(1e-3)
with torch.no_grad():
    for k, p in d.named_parameters():
        t = p - w0[k]
        e, c = rl2(f.par[k] - w0[k], t), [rl2(dict(n.named_parameters())[k] - w0[k], t) for n in cs]
        bad += not e < 1.5 * max(c)
        print(f"  20 steps {k:12s} new {e:.1e}   autograd {min(c):.1e} to {max(c):.1e}")
print("FAIL" if bad else "PASS")
sys.exit(bad > 0)
