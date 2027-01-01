"""How far does rounding alone carry 20 steps?  The arithmetic of kernels.cu in single precision on the processor (one summed table of input rows, logits of the
legal moves, sums by lists, the same AdamW formula), against autograd in single and in double precision. For the limits of check4.py. No card.
usage: floor4.py RECORDS H1 [RUNS]"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
import numpy as np, torch
from train3 import Net4
from emulated import Emulated
torch.set_num_threads(2)
B, H1, runs = 2048, int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 3
data = np.fromfile(sys.argv[1], np.uint8).reshape(-1, 768)


def net(seed, dbl=False):
    torch.manual_seed(seed)
    n = Net4(H1, 256, 1, 6, False, False, 15, 64)
    with torch.no_grad():
        g = torch.Generator().manual_seed(seed + 100)
        for k, p in n.named_parameters():
            if k in ("l2.weight", "pol.weight", "mv"): p += torch.randn(p.shape, generator=g) * 0.01
    return n.double() if dbl else n


def auto(n, r):
    n.zero_grad(); n.loss(r)[0].mean().backward(); return {k: p.grad for k, p in n.named_parameters()}


def copied(n, dbl):
    c = Net4(H1, 256, 1, 6, False, False, 15, 64); c.load_state_dict(n.state_dict()); return c.double() if dbl else c


rl2 = lambda a, b: ((a.double() - b.double()).norm() / b.double().norm().clamp(min=1e-30)).item()
opt = lambda n: torch.optim.AdamW(n.parameters(), lr=1e-3, weight_decay=1e-5)
worst = {}
def note(what, k, *x): worst[what, k] = [max(a, b) for a, b in zip(worst.get((what, k), [0] * len(x)), x)]
for run in range(runs):
    R = [torch.from_numpy(data[(run * 7 + i) % 40 * B:][:B].copy()) for i in range(20)]
    perm = [torch.arange(B)] + [torch.randperm(B, generator=torch.Generator().manual_seed(k)) for k in range(3)]
    e = Emulated(net(run)); w0 = {k: v.clone() for k, v in e.p.items()}
    d, c = net(run, True), [net(run) for _ in range(2)]; od, oc = opt(d), [opt(x) for x in c]
    t = net(run); ot = opt(t)  # torch's optimiser, fed the emulated gradients
    def gradients(what, r):
        n = e.n; truth = auto(copied(n, True), r); single = auto(copied(n, False), r); mine = e.grads(r)
        for k in truth: note(what, k, rl2(mine[k], truth[k]), rl2(mine[k], truth[k]) / max(rl2(single[k], truth[k]), 1e-30))
    gradients("gradients, first weights", R[0])
    for s, r in enumerate(R, 1):
        g = e.grads(r)
        for k, p in t.named_parameters(): p.grad = g[k].clone()
        e.step(g); ot.step()
        for x, o, q in zip([d] + c, [od] + oc, perm): auto(x, r[q]); o.step()
        if s in (1, 20):
            for k, p in d.named_parameters():
                m = p.detach() - w0[k]; mine = rl2(e.p[k] - w0[k], m)
                note(f"whole steps, {s}", k, mine, mine / max(rl2(dict(x.named_parameters())[k].detach() - w0[k], m) for x in c))
    gradients("gradients, after 20 steps", R[3])
    for k, p in t.named_parameters(): note("optimiser alone, 20 steps", k, rl2(e.p[k] - w0[k], p.detach() - w0[k]))
print(f"H1 {H1}, batch {B}, {runs} starts: the worst distance from the truth, and that over autograd's own in single precision")
for (a, k), v in worst.items(): print(f"  {a:26} {k:11} " + " ".join(f"{x:8.2g}" for x in v))
