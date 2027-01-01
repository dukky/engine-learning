"""Float logits of a policy net for the 64 move slots of every record, on the CPU: class_logits.py NET.pt VAL.f OUT.f32"""
import sys
import numpy as np
import torch
from compare_nets import load
from train2 import decode
torch.set_num_threads(2)
net = load(sys.argv[1], "cpu"); net.sum_rows = True
val = np.memmap(sys.argv[2], dtype=np.uint8, mode="r").reshape(-1, 384)
out = np.full((len(val), 64), -1e9, np.float32)
with torch.no_grad():
    for i in range(0, len(val), 2048):
        base, thr, head, probs, _ = decode(np.array(val[i:i+2048]), "cpu", 1.0, 1)
        pl, _ = net(base, thr)
        out[i:i+2048] = torch.gather(pl, 1, head.clamp(min=0)).masked_fill(head < 0, -1e9).numpy()
out.tofile(sys.argv[3])
