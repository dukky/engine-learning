"""Trainer against engine: W - L of a value net of train2.py on the same positions.

usage: check_values.py RECORDS UCI NET.pt INPUTS SIDES [N]     (records with threat bytes: threat 352, fine 384 bytes;
NET without .pt is the export the engine reads; MCTS_NET: any policy net)
The engine is quantised, so small differences are right: fails above 0.02 on average (float path: MCTS_QUANT=0, 0.0005).
"""
import os, sys
import numpy as np
import torch
from score_values import engine_values, fen_of
from train2 import Net, decode

path, uci, pt, inputs, sides = sys.argv[1:5] + [int(sys.argv[5])]
n = int(sys.argv[6]) if len(sys.argv) > 6 else 5000
size = 384 if inputs.startswith("fine") else 352
raw = np.fromfile(path, np.uint8, count=n * size).reshape(-1, size)
sd = torch.load(pt, map_location="cpu")
net = Net(inputs, 2, sd["base"].shape[1], sd["l2.weight"].shape[0], sides)
net.load_state_dict(sd)
net.sum_rows = True
with torch.no_grad():
    base, thr, *_ = decode(raw, "cpu", 1.0, False)
    p = torch.softmax(net(base, thr)[1], 1).numpy()
ours = p[:, 0] - p[:, 2]
got = np.array(engine_values(uci, pt[:-3], [fen_of(bytes(r))[0] for r in raw]))
d = np.abs(ours - got)
print(f"{len(raw)} positions: mean difference {d.mean():.5f}, largest {d.max():.5f}; spread of the values {ours.std():.3f}")
sys.exit(int(d.mean() > (0.0005 if os.environ.get("MCTS_QUANT") == "0" else 0.02)))
