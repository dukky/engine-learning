"""Train a policy net, a value net or both on packed T80 buckets (stage 1: separate nets).

Input (--inputs threat): per piece (threat state 0..5, piece 12, square 64), side-to-move
frame, + 4 castling bits = 4612, at most 36 active. State: 0 not attacked, 1 attacked,
2 attacked by a lesser piece; +3 if defended (chesscore::threat_states). --inputs plain:
the 768 + 4 of train.py. In training each threat weight is a shared piece-square weight
plus a per-state one; the export holds the sums.
Net: inputs -> H1 -> H2 (ReLU); policy head H2 -> 4162 (move indexing of train.py),
value head H2 -> 32 -> 3 (W/D/L).

--sides 2 (value nets): layer 1 runs twice with the same weights, on the mover's view and on the
other side's (ranks mirrored, ours and theirs swapped); H2 reads both halves, ours first.

Export (.mcn): b"MCNET2\\0\\0" (MCNET3 with two sides: W2 is [2 H1, H2]), u32 inputs (index in STATES), u32 heads (1 policy, 2 value,
3 both), u32 H1, H2, then f32 W1[in,H1] b1 W2[H1,H2] b2, [Wp[H2,4162] bp], [Wv1[H2,32] bv1
Wv2[32,3] bv2].
"""
import argparse, math, os, queue, struct, subprocess, threading, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from train import NPOL, _up_lut, auc

REC = 352  # record size with coarse threat states; "fine" ones take 384
STATES = {"plain": 0, "threat": 6, "fine": 18, "finepin": 36}  # chesscore::threat_states, threat_states_fine (without and with the pin)
MAXF = 36


class Stream:
    def __init__(self, pack_dir, seed, fine, quiet=False):
        self.rec = 384 if fine else REC
        exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "target/release/convert")
        self.p = subprocess.Popen([exe, "unpack", pack_dir, str(seed), "1000", "fine" if fine else "wide"] + ["quiet"] * quiet, stdout=subprocess.PIPE, bufsize=0)

    def batch(self, b):
        buf = bytearray(b * self.rec)
        v, o = memoryview(buf), 0
        while o < len(buf):
            k = self.p.stdout.readinto(v[o:])
            if not k:
                raise RuntimeError("unpack ended")
            o += k
        return np.frombuffer(buf, dtype=np.uint8).reshape(b, self.rec)


class Ahead:
    """Batches of a Stream read ahead by a thread into pinned memory (CUDA); `batch` returns them on the GPU."""

    def __init__(self, stream, b, depth=4):
        self.p, self.q, self.shape = stream.p, queue.Queue(depth), (b, stream.rec)
        threading.Thread(target=self.run, args=(stream, b), daemon=True).start()

    def run(self, stream, b):
        try:
            while True:
                self.q.put(torch.from_numpy(stream.batch(b)).pin_memory())
        except Exception as e:
            self.q.put(e)

    def batch(self, b):
        x = self.q.get()
        if isinstance(x, Exception):
            raise x
        assert x.shape == self.shape
        return x.to("cuda", non_blocking=True)  # PyTorch keeps pinned memory alive until the copy has run


def decode(raw, device, lam, want_policy=True):
    r = raw if isinstance(raw, torch.Tensor) else torch.from_numpy(raw).to(device)
    B = r.shape[0]
    nib = r[:, :32].long()
    pc = torch.stack([nib & 15, nib >> 4], 2).reshape(B, 64)
    if r.shape[1] == 384:
        st, nst = r[:, 320:384].long(), 36
    else:
        tn = r[:, 320:352].long()
        st, nst = torch.stack([tn & 15, tn >> 4], 2).reshape(B, 64), 6
    sq = torch.arange(64, device=device)
    base = torch.where(pc > 0, (pc - 1) * 64 + sq, torch.full_like(pc, 772))  # 772 = padding
    # occupied squares first, at most 32
    order = torch.argsort((pc == 0).to(torch.int32) * 64 + sq.to(torch.int32), dim=1)[:, :32]
    base = torch.gather(base, 1, order)
    st = torch.gather(st, 1, order)
    c = r[:, 32].long()
    cast = torch.stack([torch.where((c >> i) & 1 > 0, 768 + i, 772) for i in range(4)], 1)
    base = torch.cat([base, cast], 1)
    # state index: threat rows 0..nst*768-1, castling and padding -> the row after them
    thr = torch.where(base[:, :32] < 768, st * 768 + base[:, :32], torch.full_like(st, nst * 768))
    fl = r[:, 36:52].contiguous().view(torch.float32)
    def wdl(q, d):
        return torch.stack([(1 + q - d) / 2, d, (1 - q - d) / 2], 1).clamp(0, 1)
    vt = lam * wdl(fl[:, 0], fl[:, 1]) + (1 - lam) * wdl(fl[:, 2], fl[:, 3])
    head = probs = None
    if want_policy:
        codes = r[:, 64:192].contiguous().view(torch.int16).long() & 0xFFFF
        probs = (r[:, 192:320].contiguous().view(torch.int16).long() & 0xFFFF).float() / 65535.0
        fr, to, pr = codes & 63, (codes >> 6) & 63, (codes >> 12) & 3
        head = torch.where(pr > 0, 4096 + _up_lut(device)[(fr % 8) * 8 + (to % 8)] * 3 + (pr - 1), fr * 64 + to)
        head = torch.where(codes == 0xFFFF, torch.full_like(head, -1), head)
    return base, thr, head, probs, vt


def mid_rows(n):
    """Row of threat_states (6 per piece-square) for each fine row; the last entry is the padding row."""
    row = torch.arange(n * 768)
    st, kind = row // 768, row % 768 // 64 % 6  # kind: pawn, knight, bishop, rook, queen, king
    att, dfd = st % 6, st // 6 % 3
    limit = torch.tensor([0, 1, 1, 2, 3, 0])[kind]  # cheapest attacker up to this class is a lesser piece
    coarse = (att > 0).long() + ((att > 0) & (att <= limit)).long() + 3 * (dfd > 0).long()
    return torch.cat([coarse * 768 + row % 768, torch.tensor([4608])])


def other_side(rows, first):
    """Input rows as the other side sees them; piece rows below `first`, then castling, then padding."""
    piece = rows // 768 * 768 + ((rows % 768 + 384) % 768 ^ 56)
    castling = first + ((rows - first) ^ 2)
    return torch.where(rows < first, piece, torch.where(rows < first + 4, castling, rows))


class Net(nn.Module):
    def __init__(self, inputs, heads, h1, h2, sides=1):
        super().__init__()
        assert sides == 1 or heads == 2, "two sides: value nets only"
        self.sides = sides
        self.inputs, self.heads, self.h1, self.h2 = inputs, heads, h1, h2
        self.legal = self.merged = False  # speed options (--fast)
        self.sum_rows = False  # input layer: False multi-hot matmul (Metal), True sum of rows (CUDA); same result
        s = 1 / math.sqrt(772)
        self.base = nn.Parameter(torch.empty(772, h1).uniform_(-s, s))
        self.b1 = nn.Parameter(torch.empty(h1).uniform_(-s, s))
        self.nthr = STATES[inputs] * 768
        if self.nthr:
            self.thr = nn.Parameter(torch.zeros(self.nthr, h1))
        if self.nthr > 4608:  # middle level: a rare fine state falls back on its coarse state
            self.mid = nn.Parameter(torch.zeros(4608, h1))
            self.register_buffer("mid_of", mid_rows(self.nthr // 768), persistent=False)
        self.l2 = nn.Linear(sides * h1, h2)
        if heads & 1:
            self.pol = nn.Linear(h2, NPOL)
        if heads & 2:
            self.v1 = nn.Linear(h2, 32)
            self.v2 = nn.Linear(32, 3)

    def forward(self, base, thr, head=None):
        a = self.sums(base, thr)
        if self.sides == 2:
            # threat rows (pieces only; rows of pinned pieces lie above nthr until `sums` folds them)
            t = torch.where(base[:, :32] < 768, other_side(thr, 1 << 30), thr)
            a = torch.cat([a, self.sums(other_side(base, 768), t)], 1)
        return self.heads_of(a, head)

    def sums(self, base, thr):
        B = base.shape[0]
        if self.nthr > 4608:
            n, pad = self.nthr // 768, base[:, :32] == 772
            thr = (thr // 768 % n * 768 + thr % 768).masked_fill(pad, self.nthr)
            mid = self.mid_of[thr]
        if self.sum_rows and self.merged and self.nthr > 4608:
            # one table for all three levels: a sum of one row per piece instead of three
            w = torch.cat([self.base[:768].repeat(self.nthr // 768, 1) + self.mid[self.mid_of[:-1]] + self.thr, self.base[768:], self.base.new_zeros(1, self.h1)])
            cast = torch.where(base[:, 32:] < 772, base[:, 32:] - 768 + self.nthr, self.nthr + 4)
            return F.embedding_bag(torch.cat([thr.masked_fill(pad, self.nthr + 4), cast], 1), w, mode="sum") + self.b1
        if self.sum_rows:
            def rows(w, idx):  # the last row (padding) is zero
                w = torch.cat([w, w.new_zeros(1, w.shape[1])])
                return F.embedding_bag(idx, w, mode="sum")
            a = rows(self.base, base) + self.b1
            if self.nthr:
                a = a + rows(self.thr, thr)
            if self.nthr > 4608:
                a = a + rows(self.mid, mid)
            return a
        assert self.nthr <= 4608, "fine inputs need --input-layer rows"
        # multi-hot x weights: scatter the active inputs, then one matmul
        x = torch.zeros(B, 773, device=base.device).scatter_(1, base, 1.0)[:, :772]
        a = x @ self.base + self.b1
        if self.nthr:
            t = torch.zeros(B, self.nthr + 1, device=base.device).scatter_(1, thr, 1.0)[:, :-1]
            a = a + t @ self.thr
        return a

    def heads_of(self, a, head=None):
        h = F.relu(self.l2(F.relu(a)))
        if head is not None:  # logits of the listed moves only
            m = head.clamp(min=0)
            p = torch.bmm(F.embedding(m, self.pol.weight), h[:, :, None])[:, :, 0] + self.pol.bias[m]
        else:
            p = self.pol(h) if self.heads & 1 else None
        v = self.v2(F.relu(self.v1(h))) if self.heads & 2 else None
        return p, v


def losses(net, base, thr, head, probs, vt):
    legal = net.legal and net.heads & 1
    pl, vl = net(base, thr, head if legal else None)
    ploss = vloss = torch.zeros((), device=base.device)
    g = None
    if pl is not None:
        valid = head >= 0
        g = (pl if legal else torch.gather(pl, 1, head.clamp(min=0))).masked_fill(~valid, -1e9)
        pt = probs * valid
        pt = pt / pt.sum(1, keepdim=True).clamp(min=1e-9)
        ploss = -(pt * F.log_softmax(g, 1)).sum(1).mean()
    if vl is not None:
        vloss = -(vt * F.log_softmax(vl, 1)).sum(1).mean()
    return ploss, vloss, g, vl


@torch.no_grad()
def evaluate(net, val, device):
    net.eval()
    tops, sc, vlos, pls = [], [], [], []
    for i in range(0, len(val), 8192):
        raw = np.array(val[i:i + 8192])
        d = decode(raw, device, 1.0, net.heads & 1)
        ploss, _, g, vl = losses(net, *d)
        if g is not None:
            tops.append((g.argmax(1) == 0).float().cpu().numpy()); pls.append(ploss.item() * len(raw))
        if vl is not None:
            p = F.softmax(vl, 1).cpu().numpy()
            sc.append(p[:, 0] + 0.5 * p[:, 1])
            vlos.append(-(d[4].cpu().numpy() * np.log(p + 1e-9)).sum(1))
    ply = np.array(val[:, 58:60]).copy().view(np.uint16)[:, 0]
    res = np.array(val[:, 36:40]).copy().view(np.float32)[:, 0]
    out = {}
    if tops:
        t = np.concatenate(tops)
        out.update(top1=t.mean(), top1_20_80=t[(ply >= 20) & (ply < 80)].mean(), ploss=sum(pls) / len(val))
    if sc:
        s, dec = np.concatenate(sc), res != 0
        out.update(v_logloss=np.concatenate(vlos).mean(), v_auc=auc(s[dec], (res[dec] > 0).astype(int)))
    net.train()
    return {k: round(float(v), 4) for k, v in out.items()}


def export(net, path):
    n = lambda t: t.detach().cpu().float().numpy().astype("<f4").tobytes()
    with open(path + ".tmp", "wb") as f:
        thr = net.nthr > 0
        f.write((b"MCNET3\0\0" if net.sides == 2 else b"MCNET2\0\0") + struct.pack("<IIII", list(STATES).index(net.inputs), net.heads, net.h1, net.h2))
        if thr:
            w = net.base[:768].repeat(net.nthr // 768, 1) + net.thr
            if net.nthr > 4608:
                w = w + net.mid[net.mid_of[:-1]]
            f.write(n(torch.cat([w, net.base[768:]])))
        else:
            f.write(n(net.base))
        f.write(n(net.b1))
        for name in ["l2"] + ["pol"] * (net.heads & 1) + ["v1", "v2"] * (net.heads >> 1):
            l = getattr(net, name)
            f.write(n(l.weight.T.contiguous())); f.write(n(l.bias))
    os.replace(path + ".tmp", path)


def bench(net, tr, args):
    raws = [tr.batch(args.batch).copy() for _ in range(16)]
    opt = torch.optim.AdamW(net.parameters(), lr=1e-5)
    for rep in range(2):
        for mode in (False, True) if net.nthr <= 4608 else (True,):
            net.sum_rows = mode
            for step in range(-20, args.steps):  # 20 steps to warm up
                if step == 0:
                    float(p.detach()); t0 = time.time()
                p, v, _, _ = losses(net, *decode(raws[step % 16], args.device, args.lam, net.heads & 1))
                opt.zero_grad(set_to_none=True)
                (p + v).backward()
                opt.step()
            float(p.detach() + v.detach())
            print(f"bench {args.device} heads {net.heads} {net.h1}/{net.h2} {'rows' if mode else 'matmul'}: {args.steps * args.batch / (time.time() - t0):.0f} pos/s", flush=True)
    tr.p.kill()
    if args.device == "cuda":
        print(f"peak memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--val", required=True, help="wide records (convert widen)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", choices=list(STATES), default="threat")
    ap.add_argument("--heads", type=int, default=3)
    ap.add_argument("--h1", type=int, default=512)
    ap.add_argument("--h2", type=int, default=256)
    ap.add_argument("--sides", type=int, choices=[1, 2], default=1)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--init", help="start from the weights in this .pt (same shape); not a resume: schedule and optimiser start again, and the same --seed replays the same data")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--input-layer", choices=["matmul", "rows"], default="matmul", help="rows: sum the active weight rows")
    ap.add_argument("--fast", default="", help="CUDA speed options, comma-separated: ahead (read ahead), fused (AdamW), legal (logits of legal moves only), merged (one table of summed rows); 'all'")
    ap.add_argument("--quiet", action="store_true", help="train only on quiet positions (not in check, no winning capture)")
    ap.add_argument("--bench", action="store_true", help="time --steps steps on 16 batches held in memory, both input layers, then stop")
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    val = np.memmap(args.val, dtype=np.uint8, mode="r").reshape(-1, 384 if args.inputs.startswith("fine") else REC)
    tr = Stream(args.pack, args.seed, args.inputs.startswith("fine"), args.quiet)
    net = Net(args.inputs, args.heads, args.h1, args.h2, args.sides).to(args.device)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=args.device))
    net.sum_rows = args.input_layer == "rows" or net.nthr > 4608
    fast = {"ahead", "fused", "legal", "merged"} if args.fast == "all" else set(filter(None, args.fast.split(",")))
    assert fast <= {"ahead", "fused", "legal", "merged"}, args.fast
    net.legal, net.merged = "legal" in fast, "merged" in fast
    if args.bench:
        return bench(net, tr, args)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5, fused="fused" in fast or None)
    if "ahead" in fast:
        tr = Ahead(tr, args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    print(vars(args), "params", sum(p.numel() for p in net.parameters()), flush=True)
    t0, tl, tot = time.time(), 0.0, None
    for step in range(1, args.steps + 1):
        ta = time.time()
        raw = tr.batch(args.batch)
        tl += time.time() - ta
        ploss, vloss, _, _ = losses(net, *decode(raw, args.device, args.lam, net.heads & 1))
        opt.zero_grad(set_to_none=True)
        (ploss + vloss).backward()
        opt.step(); sched.step()
        cur = torch.stack([ploss.detach(), vloss.detach()])
        tot = cur if tot is None else tot + cur
        if step % 500 == 0:
            a, b = (tot / 500).tolist()
            dt = time.time() - t0
            print(f"step {step} ploss {a:.4f} vloss {b:.4f} {500*args.batch/dt:.0f} pos/s load {tl/dt:.0%}", flush=True)
            t0, tl, tot = time.time(), 0.0, None
        if step % args.eval_every == 0 or step == args.steps:
            print("eval", step, evaluate(net, val, args.device), flush=True)
            torch.save(net.state_dict(), args.out + ".pt")
            export(net, args.out)
            t0 = time.time()
    tr.p.kill()
    print("done", flush=True)


if __name__ == "__main__":
    main()
