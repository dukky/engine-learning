"""check4.py itself, run on the processor: the emulated kernels (emulated.py) stand in for the card's. It must pass as they are and fail with a planted mistake.
usage: test4.py RECORDS none|moves|rare|beta|order"""
import os, runpy, sys, types
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.join(here, "../..")]
import torch
import torch.nn as nn
from emulated import Emulated
assert not torch.cuda.is_available(), "the card should be hidden"
torch.set_num_threads(2)
fault = sys.argv[2]


class Fast(Emulated):
    def __init__(self, net, batch, exact_order=False):
        super().__init__(net)
        self.net, self.par, self.exact, self.raw = net, self.p, exact_order, torch.zeros(batch * 768, dtype=torch.uint8)
    def forward_backward(self):
        r = self.raw.view(-1, 768)
        if self.exact: r = r[torch.randperm(len(r))]
        with torch.no_grad():
            self.g = super().grads(r)
            if fault == "moves": self.g["mv"] = self.g["mv"] * 1.0001                     # one table's gradient a ten-thousandth too large
            if fault == "rare": self.g["pol.bias"][4096 * 1:4096 * 1 + 66] *= 1.01         # under-promotions, or moves near them, one in a hundred wrong
            if fault == "order": self.g["l2.weight"][0] = 0                                # one hidden unit without a gradient
            self.loss = self.net.loss(r)[0]
    def grads(self): return {k: v.clone() for k, v in self.g.items()}
    def step(self, lr): super().step({k: v * (1 if fault != "beta" else 1.0) for k, v in self.g.items()}, lr * (1.00003 if fault == "beta" else 1))  # a rate 3e-5 off


sys.modules["train_policy"] = types.SimpleNamespace(Fast=Fast)
torch.Tensor.cuda = lambda self, *a, **k: self
to = nn.Module.to
nn.Module.to = lambda self, x, *a, **k: self if x == "cuda" else to(self, x, *a, **k)
torch.cuda.empty_cache = lambda: None
sys.argv = ["check4.py", sys.argv[1], "1", "6", "0", "0", "15", "64"]
runpy.run_path(os.path.join(here, "check4.py"), run_name="__main__")
