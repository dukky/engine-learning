"""Checks of train_policy.py against train2.py on the same batches.

Limits fixed before the first run (23 Dec): every gradient tensor within 1e-5 (relative L2) of train2's autograd in
double precision, loss within 1e-6; the parameter changes of 20 AdamW steps within 1e-3 of train2's.
First run: with trained weights the gradients passed (1.1e-6 at most). With fresh weights the input layer's were at 2.9e-5 to
4.7e-5, and train2's own single precision was at exactly the same distance (inputs near the ReLU's corner flip);
the 20 steps were 0.05% to 9% apart. Both limits asked for more than single precision gives, so they now have a control:
- gradients: within 1e-5 of double precision, or no further from it than 1.2 times train2's single precision;
- optimiser alone, fed the same gradients as torch.optim.AdamW: changes of 20 steps within 1e-4;
- 20 whole steps: no further from train2 in double precision than 1.5 times train2 in single precision.
  (Second run: l2.bias from fresh weights failed, 5.7e-2 against 2.5e-2. Cause: 1 - beta was computed in single precision,
  a constant error of 6.6e-6 in every step; now passed from double precision, and the new trainer is as close as train2.
  The control is the largest of five train2 runs with the batch in different orders: equal mathematics, other rounding.)
- the summed table M equal to base + mid + thr within 1e-6.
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
    return n.double() if dbl else n  # mid_of is a buffer of integers and stays so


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
            bad += not e < max(1e-5, 1.2 * rel(gs[k], gd[k]))
            print(f"  {k:12s} new {e:.1e}   train2 {rel(gs[k], gd[k]):.1e}")
def adamw(n):
    return torch.optim.AdamW(n.parameters(), lr=1e-3, weight_decay=1e-5)


# the same gradients for both optimisers
f, n = Fast(make(), B), make()
w0 = {k: p.detach().clone() for k, p in n.named_parameters()}
opt = adamw(n)
with torch.no_grad():
    for r in raw:
        f.raw.copy_(torch.from_numpy(r.reshape(-1))); f.forward_backward()
        g = f.grads()
        for k, p in n.named_parameters():
            p.grad = g[k]
        opt.step(); f.step(1e-3)
    for k, p in n.named_parameters():
        e = rel(f.par[k] - w0[k], p - w0[k])
        bad += not e < 1e-4
        print(f"  optimiser alone {k:12s} {e:.1e}")
# whole steps, each trainer with its own gradients; train2 in double precision is the truth
f, d = Fast(make(), B), make(True)
od = adamw(d)
cs = [make() for _ in range(5)]
oc = [adamw(c) for c in cs]
orders = [np.arange(B)] + [np.random.default_rng(i).permutation(B) for i in range(4)]
for r in raw:
    for c, o, p in zip(cs, oc, orders):
        auto(c, r[p], torch.float32); o.step()
    auto(d, r, torch.float64); od.step()
    with torch.no_grad():
        f.raw.copy_(torch.from_numpy(r.reshape(-1))); f.forward_backward(); f.step(1e-3)
with torch.no_grad():
    for k, p in d.named_parameters():
        t = p - w0[k]
        e, c = rel(f.par[k] - w0[k], t), [rel(dict(n.named_parameters())[k] - w0[k], t) for n in cs]
        bad += not e < 1.5 * max(c)
        print(f"  20 steps {k:12s} new {e:.1e}   train2 {min(c):.1e} to {max(c):.1e}")
    M = f.M.clone(); f.merge()
    e = rel(M, f.M); bad += not e < 1e-6
    print(f"  summed table {e:.1e}")
print("FAIL" if bad else "PASS")
sys.exit(bad > 0)
