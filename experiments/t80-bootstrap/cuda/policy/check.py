"""Checks of train_policy.py against train2.py on the same batch. Limits fixed before the first run:
- every gradient tensor within 1e-5 (relative L2 distance) of train2's autograd in double precision, loss within 1e-6;
- 20 optimiser steps on 20 batches: every parameter's change within 1e-3 (relative) of train2 + torch.optim.AdamW,
  and the summed table M equal to base + mid + thr within 1e-6.
Usage: check.py RECORDS(fine, 384 B each; a training stream, not a validation set) [WEIGHTS.pt]
"""
import sys
import numpy as np
import torch
from train_policy import Fast, REC
from train2 import Net, decode, losses

B = 4096
raw = np.fromfile(sys.argv[1], dtype=np.uint8, count=20 * B * REC).reshape(20, B, REC)
bad = 0


def make(dbl=False):
    torch.manual_seed(1)
    n = Net("fine", 1, 1024, 256).to("cuda")
    if len(sys.argv) > 2:
        n.load_state_dict(torch.load(sys.argv[2], map_location="cuda"))
    n.sum_rows = True
    return n.double() if dbl else n


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp(min=1e-30)).item()


def auto(n, r, dt):
    b, t, h, p, v = decode(r, "cuda", 0.5)
    loss = losses(n, b, t, h, p.to(dt), v)[0]
    n.zero_grad()
    loss.backward()
    return loss.item(), {k: p.grad for k, p in n.named_parameters()}


ld, gd = auto(make(True), raw[0], torch.float64)
ls, gs = auto(make(), raw[0], torch.float32)
with torch.no_grad():
    for exact in (False, True):
        f = Fast(make(), B, exact_order=exact)
        f.raw.copy_(torch.from_numpy(raw[0].reshape(-1)))
        f.forward_backward()
        g, l = f.grads(), f.loss.mean().item()
        print(f"exact {exact}: loss {l:.8f}, train2 {ls:.8f}, double {ld:.8f}")
        bad += abs(l - ld) > 1e-6 * ld
        for k in gd:
            e = rel(g[k], gd[k])
            bad += not e < 1e-5
            print(f"  {k:12s} new {e:.1e}   train2 {rel(gs[k], gd[k]):.1e}")
n = make()
w0 = {k: p.detach().clone() for k, p in n.named_parameters()}
opt = torch.optim.AdamW(n.parameters(), lr=1e-3, weight_decay=1e-5)
f = Fast(make(), B)
for r in raw:
    auto(n, r, torch.float32); opt.step()
    with torch.no_grad():
        f.raw.copy_(torch.from_numpy(r.reshape(-1))); f.forward_backward(); f.step(1e-3)
with torch.no_grad():
    for k, p in n.named_parameters():
        e = rel(f.par[k] - w0[k], p - w0[k])
        bad += not e < 1e-3
        print(f"  20 steps {k:12s} {e:.1e}")
    M = f.M.clone(); f.merge()
    e = rel(M, f.M); bad += not e < 1e-6
    print(f"  summed table {e:.1e}")
print("FAIL" if bad else "PASS")
sys.exit(bad > 0)
