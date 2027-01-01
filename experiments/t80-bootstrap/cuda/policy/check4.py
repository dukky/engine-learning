"""Checks of train_policy.py against train3.py's reference (autograd) for nets with extra parts. Needs the card, about two minutes.

What decides (1 January, before the kernels' first run; floors measured on a processor with the kernels' arithmetic, floor4.py, 256 to 1024 units):
- gradients on five batches, with the first weights and with those the kernels have reached after 20 steps, against autograd in double precision: within 1e-5 (relative L2;
  rounding gives 4e-7 at most). The batches hold only positions in which no unit stands within 2e-6 of the ReLU's corner: one that falls to the other side by rounding moves a
  gradient by up to 7e-4, which hides mistakes and stops right kernels; loss within 1e-6;
- the optimiser alone, 20 steps, fed the same gradients as torch.optim.AdamW: changes within 1e-5 (rounding: 2e-7);
- the table of summed rows after them equal to the sum of its parts within 1e-6.
What is only printed: 20 whole steps against double precision. Rounding differences grow from step to step there, and the kernels' arithmetic on a processor, without any
mistake, ended up to 4,600 times as far off as autograd in single precision. The earlier limit of 1.5 times would have stopped a right trainer.
usage: check4.py RECORDS(full, 768 B each, a training stream) L2C HEADS REL THIRD MOVES MCOLS [WEIGHTS.pt of the plain net, H1 2048]
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from train_policy import Fast
from train2 import decode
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


def double_of(f):
    """The kernels' present weights in a net of double precision."""
    n = make()
    with torch.no_grad():
        for k, p in n.named_parameters():
            p.copy_(f.par[k])
    return n.double()


@torch.no_grad()
def clear(truth, r):
    """The positions of r in which no unit of the first or second layer (or the third) stands at its corner."""
    ok = []
    for i in range(0, len(r), 1024):
        x = torch.from_numpy(r[i:i + 1024]).cuda()
        base, thr = decode(x[:, :384], x.device, 1.0)[:2]
        a = truth.sums(base, thr)
        keep, zs = a.abs().amin(1) > 2e-6, []
        relu = F.relu  # the later layers: what `hidden` hands to its activations
        F.relu = lambda y, *k, **kk: (zs.append(y), relu(y, *k, **kk))[1]
        try:
            truth.hidden(x, base, thr)
        finally:
            F.relu = relu
        for z in zs:
            keep &= z.abs().amin(1) > 2e-6
        ok.append(keep.cpu().numpy())
    return r[np.concatenate(ok)]


def gradients(f, what):
    global bad
    truth, far = double_of(f), {}
    for b in range(5):
        r = clear(truth, np.concatenate([raw[b], raw[b + 5]]))
        assert len(r) >= B, f"only {len(r)} positions without a unit at its corner"
        r = r[:B].copy()
        ld, gd = auto(truth, r)
        with torch.no_grad():
            f.exact = b % 2 == 1  # both ways of ordering the sums
            feed(f, r); f.forward_backward()
            g, l = f.grads(), f.loss.mean().item()
        bad += not abs(l - ld) < 1e-6 * ld
        assert set(g) == set(gd), (set(g), set(gd))
        for k in gd:
            far.setdefault(k, []).append(rl2(g[k], gd[k]))
    f.exact = False
    print(f"gradients, {what}: loss {l:.8f}, double {ld:.8f}")
    for k, e in far.items():
        ok = max(e) < 1e-5
        bad += not ok
        print(f"  {k:12s} worst {max(e):.1e}{'' if ok else '   TOO FAR'}")
    del truth
    torch.cuda.empty_cache()


opt = lambda n: torch.optim.AdamW(n.parameters(), lr=1e-3, weight_decay=1e-5)
f, t, d = Fast(make(), B), make(), make(True)
w0 = {k: p.detach().clone() for k, p in t.named_parameters()}
gradients(f, "first weights")
ot, od = opt(t), opt(d)
for r in raw:
    with torch.no_grad():
        feed(f, r); f.forward_backward(); g = f.grads()
        for k, p in t.named_parameters():
            p.grad = g[k]
        f.step(1e-3); ot.step()
    auto(d, r); od.step()
with torch.no_grad():
    print("20 steps: optimiser alone (limit 1e-5); whole steps against double precision (for information)")
    dd = dict(d.named_parameters())
    for k, p in t.named_parameters():
        e, whole = rl2(f.par[k] - w0[k], p - w0[k]), rl2(f.par[k] - w0[k], dd[k] - w0[k])
        bad += not e < 1e-5
        print(f"  {k:12s} {e:.1e}{'' if e < 1e-5 else '   TOO FAR'}   {whole:.1e}")
    M = f.M.clone(); f.merge(); e = rl2(M, f.M); bad += not e < 1e-6
    print(f"  summed table {e:.1e}")
del d, dd, od
torch.cuda.empty_cache()
gradients(f, "after 20 steps")
print("FAIL" if bad else "PASS")
sys.exit(bad > 0)
