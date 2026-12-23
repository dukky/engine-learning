"""Time per part of a train2.py policy step (fine 1024/256, batch 4096), GPU waited for after each part.
Usage: profile_train2.py RECORDS [fast options as in train2.py --fast]"""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.environ.get("TRAIN2_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")))
from train2 import Net, decode, losses
B = 4096
raw = np.fromfile(sys.argv[1], dtype=np.uint8, count=20 * B * 384).reshape(20, B, 384)
fast = (sys.argv[2] if len(sys.argv) > 2 else "").split(",")
net = Net("fine", 1, 1024, 256).to("cuda")
net.sum_rows, net.legal, net.merged = True, "legal" in fast, "merged" in fast
opt = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=1e-5, fused="fused" in fast or None)
T = {}
def mark(k):
    global t0
    torch.cuda.synchronize(); t = time.perf_counter(); T[k] = T.get(k, 0) + t - t0; t0 = t
for step in range(-10, 60):
    if step == 0: T.clear()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    r = torch.from_numpy(raw[step % 20]).to("cuda"); mark("1 transfer")
    base, thr, head, probs, vt = decode(r, "cuda", .5); mark("2 decode")
    a = net.sums(base, thr); mark("3 input forward")
    a1 = a.detach().requires_grad_()
    h = F.relu(net.l2(F.relu(a1))); mark("4 dense forward")
    h1 = h.detach().requires_grad_()
    net.l2, l2 = torch.nn.Identity(), net.l2   # heads_of on h itself: relu(relu(h)) = h
    p, _ = net.heads_of(h1, head if net.legal else None)
    net.l2 = l2
    valid = head >= 0
    g = (p if net.legal else torch.gather(p, 1, head.clamp(min=0))).masked_fill(~valid, -1e9)
    pt = probs * valid; pt = pt / pt.sum(1, keepdim=True).clamp(min=1e-9)
    loss = -(pt * F.log_softmax(g, 1)).sum(1).mean(); mark("5 policy forward, loss")
    opt.zero_grad(set_to_none=True)
    loss.backward(); mark("6 policy backward")
    h.backward(h1.grad); mark("7 dense backward")
    a.backward(a1.grad); mark("8 input backward")
    opt.step(); mark("9 AdamW")
print("fast", fast, "total ms", round(sum(T.values()) / 60 * 1e3, 2), "peak GB", torch.cuda.max_memory_allocated() / 1e9)
for k, v in T.items(): print(f"  {k:24s} {v / 60 * 1e3:6.2f} ms")
