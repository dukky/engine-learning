"""Policy nets that only a GPU could run in the search, trained like train2.py (same data, steps,
schedule and held-out set), to see what their size buys. Policy only.

--arch att:  64 square tokens of width D (piece with threat state + square), L layers
             (8 heads with a learned bias per pair of squares, feed-forward 2 D)
--arch conv: the same input as D planes, L residual blocks of two 3x3 convolutions
--arch mlp:  train2.py's net with --h1/--h2
Moves are scored from the "from" and "to" tokens; under-promotions from the mean token.
"""
import argparse, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from train2 import REC, Net, Stream, decode, evaluate, losses


class Attention(nn.Module):
    def __init__(self, d, heads=8):
        super().__init__()
        self.h, self.n1, self.n2 = heads, nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.bias = nn.Parameter(torch.zeros(heads, 64, 64))
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2) / math.sqrt(D // self.h) + self.bias).softmax(-1)
        x = x + self.out((a @ v).transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.n2(x))


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.a, self.b = nn.Conv2d(d, d, 3, padding=1), nn.Conv2d(d, d, 3, padding=1)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        y = x.transpose(1, 2).reshape(-1, x.shape[2], 8, 8)
        y = F.relu(y + self.b(F.relu(self.a(y))))
        return y.flatten(2).transpose(1, 2)


class BoardNet(nn.Module):
    def __init__(self, arch, d, layers):
        super().__init__()
        self.heads = 1  # train2: policy only
        self.piece = nn.Embedding(73, d)  # 0 empty, else 1 + state * 12 + piece
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        self.castle = nn.Parameter(torch.zeros(4, d))
        self.body = nn.Sequential(*[Attention(d) if arch == "att" else Residual(d) for _ in range(layers)])
        self.norm = nn.RMSNorm(d)
        self.src, self.dst, self.under = nn.Linear(d, 64), nn.Linear(d, 64), nn.Linear(d, 66)
        self.pair = nn.Parameter(torch.zeros(4096))

    def forward(self, base, thr):
        B = base.shape[0]
        p, t, on = base[:, :32], thr[:, :32], base[:, :32] < 768
        code = torch.where(on, 1 + t // 768 * 12 + p // 64, torch.zeros_like(p))
        grid = torch.zeros(B, 65, dtype=torch.long, device=base.device).scatter_(1, torch.where(on, p % 64, torch.full_like(p, 64)), code)[:, :64]
        c = torch.zeros(B, 5, device=base.device).scatter_(1, (base[:, 32:] - 768).clamp(max=4), 1.0)[:, :4]
        x = self.norm(self.body(self.piece(grid) + self.square + (c @ self.castle).unsqueeze(1)))
        ft = (self.src(x) @ self.dst(x).transpose(1, 2) / 8).reshape(B, 4096) + self.pair
        return torch.cat([ft, self.under(x.mean(1))], 1), None


def main():
    ap = argparse.ArgumentParser()
    for a in ("--pack", "--val", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--arch", choices=["att", "conv", "mlp"], required=True)
    for a, d in (("--d", 64), ("--layers", 2), ("--h1", 4096), ("--h2", 1024), ("--batch", 4096), ("--micro", 1024), ("--steps", 10000), ("--seed", 1), ("--eval-every", 5000)):
        ap.add_argument(a, type=int, default=d)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    val = np.memmap(args.val, dtype=np.uint8, mode="r").reshape(-1, REC)
    tr = Stream(args.pack, args.seed)
    net = (Net("threat", 1, args.h1, args.h2) if args.arch == "mlp" else BoardNet(args.arch, args.d, args.layers)).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    print(vars(args), "params", sum(p.numel() for p in net.parameters()), flush=True)
    t0, tot, n = time.time(), 0.0, 0
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        raw, loss = tr.batch(args.batch), 0.0
        for i in range(0, args.batch, args.micro):  # same gradient, less memory
            part = losses(net, *decode(raw[i:i + args.micro], args.device, 0.5))[0] * args.micro / args.batch
            part.backward()
            loss = loss + part.detach()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        tot = tot + loss
        n += 1
        if step % 500 == 0 or step == 50:
            print(f"step {step} ploss {float(tot) / n:.4f} {n * args.batch / (time.time() - t0):.0f} pos/s", flush=True)
            t0, tot, n = time.time(), 0.0, 0
        if step % args.eval_every == 0 or step == args.steps:
            print("eval", step, evaluate(net, val, args.device), flush=True)
            torch.save(net.state_dict(), args.out + ".pt")
            t0 = time.time()
    tr.p.kill()
    print("done", flush=True)


if __name__ == "__main__":
    main()
