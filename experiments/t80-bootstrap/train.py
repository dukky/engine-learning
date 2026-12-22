"""Train a policy + W/D/L value net on T80P records (our design; see PLAN.md).

Input: 768 piece-square bits (side-to-move frame) + 4 castling bits.
Trunk: 772 -> H1 -> H2 (ReLU). Policy: H2 -> 4096 (from*64+to; queen promotion
and every non-promotion) + 66 under-promotions (22 file pairs x knight/rook/bishop),
softmax over the record's legal moves only. Value: H2 -> 32 -> 3 (win/draw/loss
for the side to move), target = lam * game result + (1 - lam) * root Q/D.

Export (.mcn): magic b"MCNET1\\0\\0", u32 H1, H2, then f32 tensors in order
W1[772,H1] b1 W2[H1,H2] b2 Wp[H2,4162] bp Wv1[H2,32] bv1 Wv2[32,3] bv2.
"""
import argparse, math, os, struct, subprocess, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REC = 320
NPOL = 4096 + 66


def up_table():
    # code (from, to, promo 1..3) -> head index for under-promotions
    t = {}
    k = 0
    for ff in range(8):
        for tf in (ff - 1, ff, ff + 1):
            if 0 <= tf < 8:
                t[(ff, tf)] = k
                k += 1
    return t


UP = up_table()


def code_to_head(codes):
    """codes uint16 array (0xFFFF = empty) -> head index int64, -1 for empty."""
    codes = codes.astype(np.int64)
    empty = codes == 0xFFFF
    fr, to, pr = codes & 63, (codes >> 6) & 63, (codes >> 12) & 3
    idx = fr * 64 + to
    upm = (pr > 0) & ~empty
    if upm.any():
        pairs = np.array([UP.get((int(f) % 8, int(t) % 8), 0) for f, t in zip(fr[upm], to[upm])])
        idx[upm] = 4096 + pairs * 3 + (pr[upm] - 1)
    idx[empty] = -1
    return idx


class Data:
    def __init__(self, paths):
        self.arrs = [np.memmap(p, dtype=np.uint8, mode="r").reshape(-1, REC) for p in paths]
        self.sizes = np.array([len(a) for a in self.arrs])
        self.n = int(self.sizes.sum())

    def rows(self, idx):
        idx = np.sort(idx)
        out = np.empty((len(idx), REC), np.uint8)
        start = 0
        o = 0
        for a, s in zip(self.arrs, self.sizes):
            m = (idx >= start) & (idx < start + s)
            k = int(m.sum())
            if k:
                out[o:o + k] = a[idx[m] - start]
                o += k
            start += s
        return out


class Stream:
    """Packed buckets (src/pack.rs) read through `convert unpack` as shuffled T80P rows."""

    def __init__(self, pack_dir, seed=1, epochs=1000):
        exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "target/release/convert")
        self.p = subprocess.Popen([exe, "unpack", pack_dir, str(seed), str(epochs)], stdout=subprocess.PIPE, bufsize=0)

    def batch(self, b):
        buf = bytearray(b * REC)
        v, o = memoryview(buf), 0
        while o < len(buf):
            k = self.p.stdout.readinto(v[o:])
            if not k:
                raise RuntimeError("unpack ended")
            o += k
        return np.frombuffer(buf, dtype=np.uint8).reshape(b, REC)


_UPT = {}


def _up_lut(device):
    if device not in _UPT:
        lut = torch.zeros(64, dtype=torch.long)
        for (ff, tf), k in UP.items():
            lut[ff * 8 + tf] = k
        _UPT[device] = lut.to(device)
    return _UPT[device]


def decode(raw, device, lam):
    """Raw T80P rows (numpy uint8 [B,320]) -> tensors, decoded on the device."""
    r = torch.from_numpy(raw).to(device)
    B = r.shape[0]
    nib = r[:, :32].long()
    sq = torch.stack([nib & 15, nib >> 4], 2).reshape(B, 64)  # piece code per square
    x = torch.zeros(B, 13 * 64, device=device)
    x.scatter_(1, sq * 64 + torch.arange(64, device=device), 1.0)
    c = r[:, 32].long()
    cast = torch.stack([((c >> i) & 1).float() for i in range(4)], 1)
    x = torch.cat([x[:, 64:], cast], 1)
    fl = r[:, 36:56].contiguous().view(torch.float32)  # result_q, result_d, root_q, root_d, best_q
    def wdl(q, d):
        return torch.stack([(1 + q - d) / 2, d, (1 - q - d) / 2], 1).clamp(0, 1)
    vt = lam * wdl(fl[:, 0], fl[:, 1]) + (1 - lam) * wdl(fl[:, 2], fl[:, 3])
    codes = r[:, 64:192].contiguous().view(torch.int16).long() & 0xFFFF
    probs = r[:, 192:320].contiguous().view(torch.int16).long() & 0xFFFF
    probs = probs.float() / 65535.0
    empty = codes == 0xFFFF
    fr, to, pr = codes & 63, (codes >> 6) & 63, (codes >> 12) & 3
    head = torch.where(pr > 0, 4096 + _up_lut(device)[(fr % 8) * 8 + (to % 8)] * 3 + (pr - 1), fr * 64 + to)
    head = torch.where(empty, torch.full_like(head, -1), head)
    ply = raw[:, 58:60].copy().view(np.uint16)[:, 0].astype(np.int64)
    res = raw[:, 36:40].copy().view(np.float32)[:, 0]
    return x, head, probs, vt, ply, res


class Net(nn.Module):
    def __init__(self, h1, h2):
        super().__init__()
        self.l1 = nn.Linear(772, h1)
        self.l2 = nn.Linear(h1, h2)
        self.pol = nn.Linear(h2, NPOL)
        self.v1 = nn.Linear(h2, 32)
        self.v2 = nn.Linear(32, 3)

    def forward(self, x):
        h = F.relu(self.l2(F.relu(self.l1(x))))
        return self.pol(h), self.v2(F.relu(self.v1(h)))


def losses(net, x, head, probs, vt):
    pl, vl = net(x)
    valid = head >= 0
    g = torch.gather(pl, 1, head.clamp(min=0))
    g = g.masked_fill(~valid, -1e9)
    logp = F.log_softmax(g, 1)
    pt = probs * valid
    pt = pt / pt.sum(1, keepdim=True).clamp(min=1e-9)
    ploss = -(pt * logp).sum(1).mean()
    vloss = -(vt * F.log_softmax(vl, 1)).sum(1).mean()
    return ploss, vloss, g, vl


def auc(score, y):
    o = np.argsort(score)
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0)


@torch.no_grad()
def evaluate(net, val, device, lam, n=200000):
    net.eval()
    idx = np.arange(min(n, val.n))
    tops, plies, sc, res, vlos = [], [], [], [], []
    for i in range(0, len(idx), 8192):
        raw = val.rows(idx[i:i + 8192])
        x, head, probs, vt, ply, r = decode(raw, device, 1.0)
        _, vloss, g, vl = losses(net, x, head, probs, vt)
        top = (g.argmax(1) == 0).float().cpu().numpy()  # slot 0 = most visited
        p = F.softmax(vl, 1).cpu().numpy()
        tops.append(top); plies.append(ply); sc.append(p[:, 0] + 0.5 * p[:, 1]); res.append(r)
        vlos.append(-(vt.cpu().numpy() * np.log(p + 1e-9)).sum(1))
    top, ply, s, r, vl = map(np.concatenate, (tops, plies, sc, res, vlos))
    dec = r != 0
    out = {
        "top1": top.mean(), "top1_0_20": top[ply < 20].mean(), "top1_20_80": top[(ply >= 20) & (ply < 80)].mean(),
        "top1_80+": top[ply >= 80].mean(), "v_logloss_result": vl.mean(), "v_auc_decisive": auc(s[dec], (r[dec] > 0).astype(int)),
        "n": len(top),
    }
    net.train()
    return out


def export(net, path):
    sd = {k: v.detach().cpu().float().numpy() for k, v in net.state_dict().items()}
    h1, h2 = sd["l1.weight"].shape[0], sd["l2.weight"].shape[0]
    with open(path, "wb") as f:
        f.write(b"MCNET1\0\0" + struct.pack("<II", h1, h2))
        for name in ["l1", "l2", "pol", "v1", "v2"]:
            f.write(np.ascontiguousarray(sd[name + ".weight"].T).astype("<f4").tobytes())
            f.write(sd[name + ".bias"].astype("<f4").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=[])
    ap.add_argument("--pack", help="directory of packed buckets instead of --train")
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--h1", type=int, default=512)
    ap.add_argument("--h2", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--vweight", type=float, default=1.0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--ckpt-min", type=float, default=0, help="checkpoint (net + optimiser + step) every N minutes")
    ap.add_argument("--seq", action="store_true", help="train file is pre-shuffled (shuffle.py): read batches in order")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    val = Data([args.val])
    if args.pack:
        tr = Stream(args.pack)
        print(f"train {args.pack} val {val.n}", flush=True)
    else:
        tr = Data(args.train)
        print(f"train {tr.n} val {val.n}", flush=True)
    net = Net(args.h1, args.h2).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    t0 = time.time()
    pls = vls = 0.0
    tload = 0.0
    tck = time.time()
    for step in range(1, args.steps + 1):
        ta = time.time()
        if args.pack:
            raw = tr.batch(args.batch)
        elif args.seq:
            # pre-shuffled single file: contiguous batches (sequential reads)
            s0 = ((step - 1) * args.batch) % max(1, tr.n - args.batch)
            raw = np.array(tr.arrs[0][s0:s0 + args.batch])
        else:
            raw = tr.rows(rng.integers(0, tr.n, args.batch))
        tload += time.time() - ta
        x, head, probs, vt, _, _ = decode(raw, args.device, args.lam)
        ploss, vloss, _, _ = losses(net, x, head, probs, vt)
        loss = ploss + args.vweight * vloss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        pls += ploss.item(); vls += vloss.item()
        if step % 200 == 0:
            dt = time.time() - t0
            print(f"step {step} ploss {pls/200:.4f} vloss {vls/200:.4f} {200*args.batch/dt:.0f} pos/s load {tload/dt:.0%}", flush=True)
            pls = vls = 0.0; t0 = time.time(); tload = 0.0
        if args.ckpt_min > 0 and time.time() - tck > 60 * args.ckpt_min:
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step}, args.out + ".ckpt")
            tck = time.time()
        if step % args.eval_every == 0 or step == args.steps:
            print("eval", step, {k: round(float(v), 4) for k, v in evaluate(net, val, args.device, args.lam).items()}, flush=True)
            torch.save(net.state_dict(), args.out + ".pt")
            export(net, args.out)
    print("done", flush=True)


if __name__ == "__main__":
    main()
