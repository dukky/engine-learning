#!/usr/bin/env python3
"""Step 4: policy trained on root visit distributions (soft targets).

Targets: for each self-play position, pi(move) = visits / total over the root's
legal moves (all legal moves appear in the record). Model: the policy-net
architecture (768 -> 256 -> 128, from/to logits; move score = out[from] + out[64+to]).
Loss: cross-entropy between pi and the softmax over legal moves.
Held-out: the same 10% of games as value_head.py. Ply-cap games dropped.
Compare with the current policy (p579k, trained on single alpha-beta moves) on the
same held-out positions: top-1 against the visit argmax, mean rank of that move,
and the mean cross-entropy to pi.

usage: policy_visits.py --data 'data/sp800_s*.jsonl' --base ../policy-net/out/p579k-e6.rdpol.npz
"""
import argparse
import glob
import json
import os
import random
import sys

import chess
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "policy-net"))
import features  # noqa: E402


def uci_to_fromto(uci):
    f = chess.parse_square(uci[0:2])
    t = chess.parse_square(uci[2:4])
    return f, t


def build(recs):
    """Dense features, and per-position padded move arrays (from, to, pi)."""
    n = len(recs)
    X = np.zeros((n, 768), dtype=np.float32)
    maxm = max(len(r["visits"]) for r in recs)
    FR = np.zeros((n, maxm), dtype=np.int64)
    TO = np.zeros((n, maxm), dtype=np.int64)
    PI = np.zeros((n, maxm), dtype=np.float32)
    MK = np.zeros((n, maxm), dtype=np.bool_)
    for i, r in enumerate(recs):
        X[i] = features.dense_features(chess.Board(r["fen"]))
        tot = sum(v for _, v in r["visits"]) or 1
        for j, (uci, v) in enumerate(r["visits"]):
            f, t = uci_to_fromto(uci)
            FR[i, j], TO[i, j], PI[i, j], MK[i, j] = f, t, v / tot, True
    return X, FR, TO, PI, MK


def scores(out, FR, TO):
    """out: (B,128) logits -> (B,maxm) move scores."""
    rows = torch.arange(out.shape[0]).unsqueeze(1)
    return out[rows, FR] + out[rows, 64 + TO]


def masked_logsoftmax(s, MK):
    s = s.masked_fill(~MK, -1e9)
    return torch.log_softmax(s, dim=1)


def metrics(logits_fn, X, FR, TO, PI, MK):
    """Top-1 vs visit argmax, mean rank of that move, mean cross-entropy to pi."""
    top1 = rank_sum = ce = 0.0
    n = X.shape[0]
    with torch.no_grad():
        for i in range(0, n, 4096):
            sl = slice(i, min(n, i + 4096))
            s = logits_fn(torch.from_numpy(X[sl]), torch.from_numpy(FR[sl]), torch.from_numpy(TO[sl]))
            s = s.masked_fill(~torch.from_numpy(MK[sl]), -1e9)
            pi = torch.from_numpy(PI[sl])
            lp = torch.log_softmax(s, dim=1)
            ce += float(-(pi * lp).sum(dim=1).sum())
            tgt = pi.argmax(dim=1)
            order = s.argsort(dim=1, descending=True)
            pos = (order == tgt.unsqueeze(1)).float().argmax(dim=1)
            top1 += float((pos == 0).sum())
            rank_sum += float((pos + 1).sum())
    return top1 / n, rank_sum / n, ce / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True, help="current policy .npz (W1,b1,W2,b2)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.manual_seed(0)

    recs = []
    for p in sorted(glob.glob(args.data)):
        for line in open(p):
            r = json.loads(line)
            if r["end"] != "ply cap":
                r["_file"] = os.path.basename(p)
                recs.append(r)
    games = {}
    for r in recs:
        games.setdefault((r["_file"], r["game"]), []).append(r)
    keys = sorted(games)
    random.Random(0).shuffle(keys)
    held = set(keys[: len(keys) // 10])
    train = [r for k in keys if k not in held for r in games[k]]
    test = [r for k in keys if k in held for r in games[k]]
    print(f"train {len(train)} positions, held-out {len(test)}")

    Xtr, FRtr, TOtr, PItr, MKtr = build(train)
    Xte, FRte, TOte, PIte, MKte = build(test)
    nv = len(Xtr) // 10  # validation: first tenth of the training positions

    model = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 128))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def logits(x, fr, to):
        return scores(model(x), fr, to)

    best = (float("inf"), None)
    for ep in range(args.epochs):
        model.train()
        perm = np.random.default_rng(ep).permutation(np.arange(nv, len(Xtr)))
        for i in range(0, len(perm), 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            lp = masked_logsoftmax(logits(torch.from_numpy(Xtr[idx]), torch.from_numpy(FRtr[idx]),
                                          torch.from_numpy(TOtr[idx])), torch.from_numpy(MKtr[idx]))
            loss = -(torch.from_numpy(PItr[idx]) * lp).sum(dim=1).mean()
            loss.backward()
            opt.step()
        model.eval()
        _, _, vce = metrics(logits, Xtr[:nv], FRtr[:nv], TOtr[:nv], PItr[:nv], MKtr[:nv])
        print(f"epoch {ep + 1}: validation cross-entropy {vce:.4f}")
        if vce < best[0]:
            best = (vce, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    model.eval()

    t1, mr, ce = metrics(logits, Xte, FRte, TOte, PIte, MKte)
    print(f"held-out, visit-trained policy : top-1 {100*t1:.1f}%  mean rank {mr:.2f}  cross-entropy {ce:.4f}")

    # Baseline: the current policy (float weights), same positions.
    w = np.load(args.base)
    W1, b1, W2, b2 = (torch.from_numpy(w[k]) for k in ["W1", "b1", "W2", "b2"])

    def base_logits(x, fr, to):
        h = torch.relu(x @ W1.T + b1)
        return scores(h @ W2.T + b2, fr, to)

    b1t, mrb, ceb = metrics(base_logits, Xte, FRte, TOte, PIte, MKte)
    print(f"held-out, current policy       : top-1 {100*b1t:.1f}%  mean rank {mrb:.2f}  cross-entropy {ceb:.4f}")
    if args.out:
        torch.save(model.state_dict(), args.out)


if __name__ == "__main__":
    main()
