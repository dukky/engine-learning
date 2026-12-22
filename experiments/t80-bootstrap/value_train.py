"""Value head trained on the positions our MCTS actually evaluates (lever 5, 22 Dec 2026).

Input: leaf FENs dumped by mcts_uci (MCTS_DUMP) and labelled by Rustduck (our own engine)
at a fixed node count, lines "fen<TAB>cp" (side to move). Target: expected score
(tanh(cp / 300) + 1) / 2, the scale the NNUE half of the mixed value already uses.
Modes: --mode head (trunk frozen, value layers only) or --mode trunk (value layers +
trunk, policy layer frozen; the policy shifts through the shared trunk, measured).
"""
import argparse, math, sys, time
import numpy as np, torch, torch.nn.functional as F
import chess
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import train as T

KIND = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5}


def features(fen):
    """772 inputs in the side-to-move frame, as mcnet.rs `features`."""
    b = chess.Board(fen)
    black = b.turn == chess.BLACK
    idx = []
    for sq, p in b.piece_map().items():
        them = p.color != b.turn
        s = sq ^ 56 if black else sq
        idx.append((int(them) * 6 + KIND[p.piece_type]) * 64 + s)
    us, th = b.turn, not b.turn
    cast = [b.has_kingside_castling_rights(us), b.has_queenside_castling_rights(us), b.has_kingside_castling_rights(th), b.has_queenside_castling_rights(th)]
    idx += [768 + i for i, c in enumerate(cast) if c]
    return idx


def load(path, limit=None):
    X, Y = [], []
    for l in open(path):
        fen, cp = l.rstrip("\n").split("\t")[:2]
        if cp == "None":
            continue
        X.append(features(fen)); Y.append((math.tanh(max(-3000, min(3000, int(cp))) / 300) + 1) / 2)
        if limit and len(X) >= limit:
            break
    x = torch.zeros(len(X), 772)
    for i, f in enumerate(X):
        x[i, f] = 1.0
    return x, torch.tensor(Y)


def score(net, x):
    _, vl = net(x)
    p = F.softmax(vl, 1)
    return p[:, 0] + 0.5 * p[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="state dict .pt of the policy/value net")
    ap.add_argument("--h1", type=int, default=512); ap.add_argument("--h2", type=int, default=256)
    ap.add_argument("--train", nargs="+", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--mode", default="head")
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--device", default="mps")
    ap.add_argument("--fresh-head", action="store_true", help="re-initialise the value layers")
    ap.add_argument("--policy-anchor", default=None, help="t80p file: keep the policy loss on it in trunk mode")
    a = ap.parse_args()
    torch.manual_seed(1)
    net = T.Net(a.h1, a.h2)
    net.load_state_dict(torch.load(a.init, map_location="cpu"))
    if a.fresh_head:
        net.v1.reset_parameters(); net.v2.reset_parameters()
    net = net.to(a.device)
    xs, ys = zip(*[load(p) for p in a.train])
    x, y = torch.cat(xs), torch.cat(ys)
    xv, yv = load(a.val)
    print(f"train {len(y)} val {len(yv)}", flush=True)
    params = list(net.v1.parameters()) + list(net.v2.parameters())
    if a.mode == "trunk":
        params += list(net.l1.parameters()) + list(net.l2.parameters())
    for p in net.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-5)
    anchor = T.Data([a.policy_anchor]) if a.policy_anchor else None
    rng = np.random.default_rng(1)
    steps = a.epochs * (len(y) // a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    xv_d, yv_d = xv.to(a.device), yv.to(a.device)

    def val():
        with torch.no_grad():
            q = score(net, xv_d).clamp(1e-6, 1 - 1e-6)
            return float(-(yv_d * q.log() + (1 - yv_d) * (1 - q).log()).mean()), float(((q - yv_d) ** 2).mean())

    print("val before", val(), flush=True)
    t0 = time.time()
    for s in range(steps):
        i = torch.from_numpy(rng.integers(0, len(y), a.batch))
        xb, yb = x[i].to(a.device), y[i].to(a.device)
        q = score(net, xb).clamp(1e-6, 1 - 1e-6)
        loss = -(yb * q.log() + (1 - yb) * (1 - q).log()).mean()
        if anchor is not None:
            raw = anchor.rows(rng.integers(0, anchor.n, a.batch))
            xa, head, probs, vt, _, _ = T.decode(raw, a.device, 0.5)
            ploss, _, _, _ = T.losses(net, xa, head, probs, vt)
            loss = loss + ploss
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if (s + 1) % 500 == 0:
            print(f"step {s+1}/{steps} loss {loss.item():.4f} val {val()} {time.time()-t0:.0f}s", flush=True)
    print("val after", val(), flush=True)
    torch.save(net.state_dict(), a.out + ".pt")
    T.export(net, a.out)


if __name__ == "__main__":
    main()
