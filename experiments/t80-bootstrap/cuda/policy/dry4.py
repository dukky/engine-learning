"""What can be tried without the card: the reference net of the trained shape learns on real records on the processor, is evaluated and exported.  dry4.py RECORDS OUT.mcn"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
import numpy as np, torch
from train3 import Net4, evaluate4, export4
assert not torch.cuda.is_available(), "the card should be hidden"
torch.set_num_threads(2); torch.manual_seed(1)
raw = np.fromfile(sys.argv[1], np.uint8).reshape(-1, 768)
n = Net4(512, 256, 1, 6, False, False, 15, 64)
o, a = torch.optim.AdamW(n.parameters(), lr=1e-3), evaluate4(n, raw[-2048:], "cpu")
for i in range(12):
    o.zero_grad(); n.loss(torch.from_numpy(raw[i * 1024:(i + 1) * 1024].copy()))[0].mean().backward(); o.step()
b = evaluate4(n, raw[-2048:], "cpu"); export4(n, sys.argv[2])
size = 48 + 4 * (13828 * 512 + 512 + 512 * 256 + 256 + 6 * 4162 * 257 + 11136 * 64)
print("held-out loss before and after 12 small steps", a["ploss"], b["ploss"], "| file", os.path.getsize(sys.argv[2]), "bytes,", size, "expected")
sys.exit(not (b["ploss"] < a["ploss"] - 0.05 and os.path.getsize(sys.argv[2]) == size))
