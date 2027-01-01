"""Policy nets on an NVIDIA card, fast: the same net, loss, optimiser, schedule, data stream and files as
`train2.py --heads 1 --inputs fine|finepin` (its Net, evaluate and export are used as they are), with
hand-written kernels (kernels.cu) for the input layer, the policy output and AdamW.

What is different is only how the numbers are computed: one summed row per piece instead of three, logits and
gradients of the legal moves only, records read and uploaded while the GPU works. Rounding differs, so nets are
equal to train2.py's in quality, not bit for bit. Checks: check.py.
"""
import argparse, ctypes, fcntl, math, os, queue, sys, threading, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("TRAIN2_DIR", os.path.join(HERE, "../..")))
from train import NPOL, _up_lut
from train2 import STATES, Net, Stream, evaluate, export
from train3 import MOVE_ROWS, RELS, REL_MAX, Net4, evaluate4, export4

REC, MF, MM, L = 384, 36, 64, 64  # record bytes (768 with relations or move rows), input rows and moves per position, list entries per work item


class AdamC(ctypes.Structure):
    _fields_ = [(k, ctypes.c_float) for k in ("decay", "step", "r2", "c1", "b2", "c2", "eps")]


LIB = ctypes.CDLL(os.path.join(HERE, "libpolicy.so"))


def call(name, *args):
    a = [ctypes.c_void_p(x.data_ptr()) if isinstance(x, torch.Tensor) else ctypes.c_void_p(None) if x is None else x if isinstance(x, (ctypes.Structure, ctypes.Array)) else ctypes.c_int(x) for x in args]
    a = [ctypes.byref(x) if isinstance(x, AdamC) else x for x in a]
    if getattr(LIB, name)(*a):
        raise RuntimeError(name)


class Feed:
    """Batches of the unpack stream in pinned memory, read ahead by a thread; `next` returns them on the GPU."""

    def __init__(self, stream, batch, depth=6, rec=REC):
        self.s, self.err = stream, None
        try:
            fcntl.fcntl(stream.p.stdout, 1031, 1 << 20)  # F_SETPIPE_SZ
        except OSError:
            pass
        self.free, self.full = queue.Queue(), queue.Queue()
        for _ in range(depth):
            t = torch.empty(batch * rec, dtype=torch.uint8, pin_memory=True)
            self.free.put((t, memoryview(t.numpy()), None))
        self.up = torch.cuda.Stream()
        self.waited = 0.0
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        try:
            while True:
                t, v, ev = self.free.get()
                if ev:
                    ev.synchronize()
                o = 0
                while o < len(v):
                    k = self.s.p.stdout.readinto(v[o:])
                    if not k:
                        raise RuntimeError("unpack ended")
                    o += k
                self.full.put((t, v))
        except Exception as e:
            self.err = e
            self.full.put(None)

    def next(self, into):
        t0 = time.time()
        x = self.full.get()
        self.waited += time.time() - t0
        if x is None:
            raise self.err
        into.copy_(x[0], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.free.put((x[0], x[1], ev))


class Fast:
    def __init__(self, net, batch, wd=1e-5, betas=(0.9, 0.999), eps=1e-8, exact_order=False):
        assert net.heads == 1 and net.nthr > 4608 and getattr(net, "sides", 1) == 1
        self.net, self.B, self.S, self.t = net, batch, net.nthr // 768, 0
        self.wd, self.betas, self.eps, self.exact = wd, betas, eps, exact_order
        B, H1, H2, R = batch, net.h1, net.h2, net.nthr + 4
        self.R = R
        # the parts of train3.py
        self.l2c, self.heads, self.rel, self.third, self.moves = (getattr(net, k, d) for k, d in (("l2c", 1), ("heads_n", 1), ("rel_on", False), ("third", False), ("moves", 0)))
        self.mcols = getattr(net, "mcols", 0)
        self.parts = bin(self.moves).count("1")
        self.rec = 768 if self.rel or self.moves else REC
        z = lambda *s, t=torch.float32: torch.zeros(*s, dtype=t, device="cuda")
        i32, u16 = torch.int32, torch.int16
        self.raw = z(B * self.rec, t=torch.uint8)
        self.cls = z(B, t=i32)
        self.uplut = _up_lut("cuda").to(torch.uint8)
        self.rows, self.nrow, self.head, self.tgt, self.nmv = z(B, MF, t=u16), z(B, t=i32), z(B, MM, t=u16), z(B, MM), z(B, t=i32)
        self.a, self.z2, self.h, self.dz, self.g, self.loss, self.da = z(B, H1), z(B, H2), z(B, H2), z(B, H2), z(B, MM), z(B), z(B, H1)
        self.lists = []
        for rows, width, h in ((R, MF, H1), (NPOL * self.heads, MM, H2)) + (((RELS, REL_MAX, H2),) if self.rel else ()) + (((MOVE_ROWS, MM * self.parts, self.mcols),) if self.moves else ()):
            n = B * width
            items = min(n, rows) + n // L + 1
            self.lists.append(dict(R=rows, W=width, H=h, cnt=z(rows, t=i32), start=z(rows + 1, t=i32), ri=z(rows + 1, t=i32), pos=z(rows, t=i32), per=z(rows, t=i32),
                                   list=z(n, t=i32), items=items, item=z(items, t=i32), iend=z(items, t=i32), P=z(items, h), Pb=z(items)))
        self.midof = net.mid_of[:-1].to(i32)
        self.par = {k: v.data for k, v in net.named_parameters()}
        self.mom = {k: (torch.zeros_like(v), torch.zeros_like(v)) for k, v in self.par.items()}
        self.gw2, self.gb2, self.gb1 = z(self.l2c * H2, H1), z(self.l2c * H2), z(H1)
        if self.rel:
            self.rrows, self.nrel = z(B, REL_MAX, t=i32), z(B, t=i32)
        if self.moves:
            self.mrow, self.gm, self.nmrow = z(B, MM * self.parts, t=u16), z(B, MM * self.parts), z(B, t=i32)
        if self.third:
            self.gw3, self.gb3 = z(H2, H2), z(H2)
        self.M = z(R, H1)
        self.merge()

    def merge(self):
        n = self.net
        self.M[:n.nthr] = n.base.data[:768].repeat(self.S, 1) + n.mid.data[n.mid_of[:-1]] + n.thr.data
        self.M[n.nthr:] = n.base.data[768:]

    def plan(self, d, key, n):
        call("k_ceil", d["cnt"], d["R"], L, d["per"])
        torch.cumsum(d["cnt"], 0, dtype=torch.int32, out=d["start"][1:])
        torch.cumsum(d["per"], 0, dtype=torch.int32, out=d["ri"][1:])
        if self.exact:
            k = key.view(-1).to(torch.int32) & (0xFFFF if key.dtype == torch.int16 else -1)
            k[(torch.arange(d["W"], device="cuda") >= n[:, None]).view(-1)] = 1 << 30
            d["list"].copy_(torch.sort(k, stable=True)[1])
        else:
            d["pos"].zero_()
            call("k_fill" if key.dtype == torch.int16 else "k_fill_int", key, n, d["W"], self.B, d["start"], d["pos"], d["list"])
        d["iend"].zero_()
        call("k_plan", d["cnt"], d["start"], d["ri"], d["R"], L, d["item"], d["iend"])

    def forward_backward(self):
        """Gradients of the batch in self.raw; loss per position in self.loss."""
        p, B, H2, (F, P) = self.par, self.B, self.net.h2, self.lists[:2]
        mark = self.mark
        F["cnt"].zero_(); P["cnt"].zero_()
        call("k_decode", self.raw, self.rec, B, self.S, self.heads, self.uplut, self.rows, self.nrow, self.head, self.tgt, self.nmv, F["cnt"], P["cnt"], self.cls)
        self.plan(F, self.rows, self.nrow); self.plan(P, self.head, self.nmv)
        if self.rel:
            Q = self.lists[2]
            Q["cnt"].zero_()
            call("k_relations", self.raw, self.rec, B, self.rrows, self.nrel, Q["cnt"])
            self.plan(Q, self.rrows, self.nrel)
        if self.moves:
            V = self.lists[-1]
            V["cnt"].zero_()
            call("k_moves", self.raw, B, self.moves, self.parts, self.nmv, self.mrow, V["cnt"])
            torch.mul(self.nmv, self.parts, out=self.nmrow)
            self.plan(V, self.mrow, self.nmrow)
        mark("decode+lists")
        call("k_forward", self.M, p["b1"], self.rows, self.nrow, self.net.h1, B, self.a)
        mark("input forward")
        W2, b2 = p["l2.weight"], p["l2.bias"]
        if self.l2c > 1:  # the positions of each class, their first layer, and the class's part of the weights
            at = [(self.cls == c).nonzero()[:, 0] for c in range(self.l2c)]
            part = [slice(c * H2, (c + 1) * H2) for c in range(self.l2c)]
            act = [self.a[i] for i in at]
            for i, x, c in zip(at, act, part):
                self.z2[i] = torch.addmm(b2[c], x, W2[c].T)
        else:
            torch.addmm(b2, self.a, W2.T, out=self.z2)
        if self.rel:
            call("k_add_rows", p["rel"], self.rrows, self.nrel, H2, B, self.z2)
        zlast = self.z2
        if self.third:
            h = self.z2.clamp(min=0)
            zlast = torch.addmm(p["l3.bias"], h, p["l3.weight"].T)
        mark("dense")
        call("k_policy", zlast, p["pol.weight"], p["pol.bias"], self.head, p.get("mv"), self.mrow if self.moves else None, self.parts, self.mcols, self.tgt, self.nmv, H2, B, self.h, self.dz, self.g, self.loss)
        call("k_rows", self.h, self.g, P["list"], P["item"], P["iend"], P["items"], MM, H2, H2, P["P"], P["Pb"])
        if self.moves:
            call("k_spread", self.g, self.nmv, B, self.parts, self.gm)
            call("k_rows", self.h, self.gm, V["list"], V["item"], V["iend"], V["items"], MM * self.parts, self.mcols, H2, V["P"], V["Pb"])
        mark("policy")
        if self.third:
            torch.mm(self.dz.T, h, out=self.gw3)
            torch.sum(self.dz, 0, out=self.gb3)
            self.dz.copy_(torch.mm(self.dz, p["l3.weight"]) * (self.z2 > 0))
        if self.rel:
            call("k_rows", self.dz, None, Q["list"], Q["item"], Q["iend"], Q["items"], REL_MAX, H2, H2, Q["P"], None)
        if self.l2c > 1:
            for i, x, c in zip(at, act, part):
                d = self.dz[i]
                self.gw2[c], self.gb2[c] = d.T @ x, d.sum(0)
                self.da[i] = d @ W2[c]
        else:
            torch.mm(self.dz.T, self.a, out=self.gw2)
            torch.sum(self.dz, 0, out=self.gb2)
            torch.mm(self.dz, W2, out=self.da)
        if self.l1:  # gradient of l1 * (sum of the active units, mean over positions); k_bias clears it where a unit is off
            self.da += self.l1 / B
        mark("dense")
        call("k_bias", self.da, self.a, B, self.net.h1, self.gb1)
        call("k_rows", self.da, None, F["list"], F["item"], F["iend"], F["items"], MF, self.net.h1, self.net.h1, F["P"], None)
        mark("input backward")

    def grads(self):
        """Dense gradients by parameter name (for the checks)."""
        out = {"b1": self.gb1.clone(), "l2.weight": self.gw2.clone(), "l2.bias": self.gb2.clone()}
        def full(d, x):
            ri = d["ri"].long()
            row = torch.repeat_interleave(torch.arange(d["R"], device="cuda"), ri[1:] - ri[:-1])
            return torch.zeros((d["R"],) + x.shape[1:], device="cuda").index_add_(0, row, x[:len(row)])
        F, P = self.lists[:2]
        if self.rel:
            out["rel"] = full(self.lists[2], self.lists[2]["P"])
        if self.moves:
            out["mv"] = full(self.lists[-1], self.lists[-1]["P"])
        if self.third:
            out["l3.weight"], out["l3.bias"] = self.gw3.clone(), self.gb3.clone()
        G, n = full(F, F["P"]), self.net
        out["thr"] = G[:n.nthr]
        out["mid"] = torch.zeros_like(n.mid).index_add_(0, n.mid_of[:-1], G[:n.nthr])
        out["base"] = torch.cat([G[:n.nthr].view(self.S, 768, -1).sum(0), G[n.nthr:]])
        out["pol.weight"], out["pol.bias"] = full(P, P["P"]), full(P, P["Pb"])
        return out

    def step(self, lr):
        self.t += 1
        (b1, b2), p, m, (F, P) = self.betas, self.par, self.mom, self.lists[:2]
        a = AdamC(1 - lr * self.wd, lr / (1 - b1 ** self.t), 1 / math.sqrt(1 - b2 ** self.t), 1 - b1, b2, 1 - b2, self.eps)
        n = self.net
        tabs = (ctypes.c_void_p * 9)(*[x.data_ptr() for k in ("base", "mid", "thr") for x in (p[k], *m[k])])
        call("k_adam_ft", tabs, F["P"], F["ri"], self.midof, self.S, n.h1, a, self.M)
        call("k_adam_rows", *[x[768:] for x in (p["base"], *m["base"])], F["P"], F["ri"][n.nthr:], 4, n.h1, a, self.M[n.nthr:])
        self.mark("AdamW input")
        call("k_adam_rows", p["pol.weight"], *m["pol.weight"], P["P"], P["ri"], P["R"], n.h2, a, None)
        call("k_adam_bias", p["pol.bias"], *m["pol.bias"], P["Pb"], P["ri"], P["R"], a)
        if self.rel:
            Q = self.lists[2]
            call("k_adam_rows", p["rel"], *m["rel"], Q["P"], Q["ri"], RELS, n.h2, a, None)
        if self.moves:
            V = self.lists[-1]
            call("k_adam_rows", p["mv"], *m["mv"], V["P"], V["ri"], MOVE_ROWS, self.mcols, a, None)
        for k, g in (("b1", self.gb1), ("l2.weight", self.gw2), ("l2.bias", self.gb2)) + ((("l3.weight", self.gw3), ("l3.bias", self.gb3)) if self.third else ()):
            call("k_adam_flat", p[k], *m[k], g, g.numel(), a)
        self.mark("AdamW rest")

    prof, l1 = None, 0.0

    def mark(self, name):
        if self.prof is not None:
            torch.cuda.synchronize()
            t = time.time()
            self.prof[name] = self.prof.get(name, 0.0) + t - self.t0
            self.t0 = t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--val", required=True, help="fine records (convert widen)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", choices=["fine", "finepin", "finemirror"], default="fine")
    # taken so that a train2.py command line works as it is; nothing else is possible here
    ap.add_argument("--heads", type=int, choices=[1], default=1)
    ap.add_argument("--device", choices=["cuda"], default="cuda")
    ap.add_argument("--input-layer", choices=["rows"], default="rows")
    ap.add_argument("--h1", type=int, default=1024)
    ap.add_argument("--h2", type=int, default=256)
    ap.add_argument("--l2c", type=int, choices=[1, 4], default=1, help="train3.py: second layers by number of men")
    ap.add_argument("--heads-n", type=int, choices=[1, 4, 6], default=1, help="train3.py: heads, 4 by number of men, 6 by kind of the moving piece")
    ap.add_argument("--rel", action="store_true", help="train3.py: relation rows into the second layer (--val: a file of `convert fullfile`)")
    ap.add_argument("--moves", type=int, choices=range(16), default=0, metavar="BITS", help="train3.py: further rows for each move, 15 for all four (--val: a file of `convert fullfile`)")
    ap.add_argument("--third", action="store_true", help="train3.py: a third layer")
    ap.add_argument("--mcols", type=int, choices=[64, 128, 256], default=64, help="train3.py: hidden units that the rows of --moves see")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--l1", type=float, default=0.0, help="weight of a penalty on the first layer's outputs: fewer active units, a cheaper second layer")
    ap.add_argument("--init", help="start from the weights in this .pt (as in train2.py: schedule and optimiser start again)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--save-every", type=int, default=20000, help="steps between saves of the whole state (OUT.state)")
    ap.add_argument("--minutes", type=float, help="save the state and end after this many minutes; the same command line goes on from there")
    ap.add_argument("--exact-order", action="store_true", help="sum in a fixed order: the same run gives the same bytes")
    ap.add_argument("--stop", type=int, help="stop after this many steps of the schedule (speed tests)")
    ap.add_argument("--profile", action="store_true", help="time per part, waiting for the GPU after each (slower)")
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    val = np.memmap(args.val, dtype=np.uint8, mode="r").reshape(-1, 768 if args.rel or args.moves else REC)
    more = args.l2c > 1 or args.heads_n > 1 or args.rel or args.third or args.moves
    assert not more or args.inputs == "fine", "the parts of train3.py go with --inputs fine"
    born, spath = time.time(), args.out + ".state"
    same = {k: v for k, v in vars(args).items() if k not in ("minutes", "stop", "profile", "save_every", "out")}
    state = torch.load(spath, map_location="cpu", weights_only=False) if os.path.exists(spath) else None
    done = 0
    if state:
        if state["args"] != same:
            raise SystemExit(f"{spath} belongs to another run: {state['args']}")
        done = state["step"]
        os.environ["UNPACK_SKIP"] = str(done * args.batch)
    tr = Stream(args.pack, args.seed, "full" if args.rel else "moves" if args.moves else "finemirror" if args.inputs == "finemirror" else True)
    os.environ.pop("UNPACK_SKIP", None)
    net = (Net4(args.h1, args.h2, args.l2c, args.heads_n, args.rel, args.third, args.moves, args.mcols) if more else Net(args.inputs, 1, args.h1, args.h2)).to("cuda")
    if state:
        net.load_state_dict(state["net"])
    elif args.init:
        net.load_state_dict(torch.load(args.init, map_location="cuda"))
    net.sum_rows = True
    print(vars(args), "params", sum(p.numel() for p in net.parameters()), flush=True)
    with torch.no_grad():
        f, feed = Fast(net, args.batch, exact_order=args.exact_order), Feed(tr, args.batch, rec=768 if args.rel or args.moves else REC)
        f.l1, act = args.l1, torch.zeros(2, device="cuda")
        if state:
            f.t = done
            for k, m in state["mom"].items():
                for x, y in zip(f.mom[k], m):
                    x.copy_(y)
            if state["table"] is not None:
                f.M.copy_(state["table"])
            del state
            print(f"goes on after step {done}", flush=True)

        def save(step):
            """All that the next step reads. (The table of sums is kept as it is: made anew it could differ in the last bits.)"""
            torch.save({"args": same, "step": step, "net": net.state_dict(), "mom": f.mom, "table": f.M}, spath + ".part")
            os.replace(spath + ".part", spath)

        tot, last = torch.zeros((), device="cuda"), args.stop or args.steps
        t0 = time.time()
        if args.profile:
            f.prof, f.t0 = {}, t0
        for step in range(done + 1, last + 1):
            feed.next(f.raw)
            f.mark("wait+upload")
            f.forward_backward()
            f.step(args.lr * min(1.0, step / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - 1) / args.steps))))
            tot += f.loss.mean()
            if args.l1 and step % 50 == 0:
                act += torch.stack([(f.a > 0).float().sum(1).mean(), f.a.clamp(min=0).sum(1).mean()])
            if step % 500 == 0:
                x = tot.item() / 500
                dt = time.time() - t0
                if not math.isfinite(x):
                    raise SystemExit(f"step {step}: loss {x}")
                print(f"step {step} ploss {x:.4f} {500 * args.batch / dt:.0f} pos/s wait {feed.waited / dt:.0%}", flush=True)
                if args.l1:
                    print(f"active units {act[0].item() / 10:.1f}, their sum {act[1].item() / 10:.2f}", flush=True)
                    act.zero_()
                if f.prof is not None:
                    print("ms/step", {k: round(v * 2, 3) for k, v in f.prof.items()}, flush=True)
                    f.prof = {}
                tot.zero_(); feed.waited = 0.0
                t0 = f.t0 = time.time()
            if step % args.eval_every == 0 or step == last:
                print("eval", step, (evaluate4 if more else evaluate)(net, val, "cuda"), flush=True)
                print(f"card memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB at most in tensors, {torch.cuda.max_memory_reserved() / 1e9:.2f} GB held", flush=True)
                torch.save(net.state_dict(), args.out + ".pt")
                (export4 if more else export)(net, args.out)
                t0 = f.t0 = time.time()
            late = args.minutes and time.time() - born > 60 * args.minutes
            if step < last and (late or step % args.save_every == 0) or step == last and args.stop:
                save(step)
                t0 = f.t0 = time.time()
                if late:
                    print(f"paused after step {step}", flush=True)
                    tr.p.kill()
                    os._exit(0)
    tr.p.kill()
    print("done", flush=True)


if __name__ == "__main__":
    main()
