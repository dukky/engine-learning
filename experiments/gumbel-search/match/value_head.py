#!/usr/bin/env python3
"""Step 3: a value head trained on search-generated targets, gated against the NNUE value.

Data: self-play records (selfplay_targets). Target z = result from the side to
move's view (win 1, draw 0.5, loss 0). Games that ended at the ply cap are
dropped (adjudication, not a result). Held-out games: 10% by game hash.

Model: policy-net features (768 piece-square) -> 256 ReLU -> 1 sigmoid, BCE on z.
Baseline: NNUE evaluation (chesscore-nnue eval_fens, side to move cp), mapped to
a probability by a logistic fit on the training games (one scale, one offset).
Gate: head beats NNUE on held-out AUC (wins vs losses) and on log loss.

usage: value_head.py --data 'data/sp800_s*.jsonl' --eval ../chesscore-nnue/target/release/eval_fens --out value_head.pt
"""
import argparse
import glob
import json
import math
import os
import random
import subprocess
import sys

import chess
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "policy-net"))
sys.path.insert(0, os.path.dirname(__file__))
import features  # noqa: E402
from value_check import auc  # noqa: E402


def load(paths):
    recs = []
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if r["end"] == "ply cap":
                continue
            recs.append(r)
    return recs


def split(recs):
    games = {}
    for r in recs:
        games.setdefault((r.get("_file", ""), r["game"]), []).append(r)
    keys = sorted(games)
    rng = random.Random(0)
    rng.shuffle(keys)
    held = set(keys[: len(keys) // 10])
    train, test = [], []
    for k in keys:
        (test if k in held else train).extend(games[k])
    return train, test


def feats(recs):
    X = np.zeros((len(recs), 768), dtype=np.float32)
    for i, r in enumerate(recs):
        X[i] = features.dense_features(chess.Board(r["fen"]))
    return X


def nnue_cp(eval_bin, recs):
    out = subprocess.run([eval_bin], input="\n".join(r["fen"] for r in recs) + "\n",
                         capture_output=True, text=True, check=True).stdout.split("\n")
    return np.array([float(v) for v in out[: len(recs)]])


def bce(p, z):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(z * np.log(p) + (1 - z) * np.log(1 - p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.manual_seed(0)

    paths = sorted(glob.glob(args.data))
    recs = []
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            r["_file"] = os.path.basename(p)
            if r["end"] != "ply cap":
                recs.append(r)
    train, test = split(recs)
    print(f"train {len(train)} positions, held-out {len(test)} (ply-cap games dropped)")

    Xtr, Xte = feats(train), feats(test)
    ztr = np.array([r["z"] for r in train], dtype=np.float32)
    zte = np.array([r["z"] for r in test], dtype=np.float32)

    # Residual variant: the NNUE value (cp/400, side to move) is an extra input, so the
    # head only has to learn a correction on top of it.
    cp_all_tr = nnue_cp(args.eval, train)
    cp_all_te = nnue_cp(args.eval, test)
    Xtr = np.concatenate([Xtr, (cp_all_tr / 400.0)[:, None].astype(np.float32)], axis=1)
    Xte = np.concatenate([Xte, (cp_all_te / 400.0)[:, None].astype(np.float32)], axis=1)
    model = nn.Sequential(nn.Linear(769, 256), nn.ReLU(), nn.Linear(256, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    # Early stopping on a validation slice of the TRAINING games (test is untouched).
    nv = len(Xtr) // 10
    Xv_np, zv_np = Xtr[:nv], ztr[:nv]
    Xt, zt = torch.from_numpy(Xtr[nv:]), torch.from_numpy(ztr[nv:])
    Xv = torch.from_numpy(Xv_np)
    best = (float("inf"), None)
    for ep in range(args.epochs):
        perm = torch.randperm(len(Xt))
        tot = 0.0
        model.train()
        for i in range(0, len(Xt), 1024):
            idx = perm[i:i + 1024]
            opt.zero_grad()
            loss = lossf(model(Xt[idx]).squeeze(1), zt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            vb = bce(torch.sigmoid(model(Xv).squeeze(1)).numpy(), zv_np)
        print(f"epoch {ep + 1}: train bce {tot / len(Xt):.4f}  validation bce {vb:.4f}")
        if vb < best[0]:
            best = (vb, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    print(f"kept the epoch with validation bce {best[0]:.4f}")

    with torch.no_grad():
        head_te = torch.sigmoid(model(torch.from_numpy(Xte)).squeeze(1)).numpy()
        head_tr = torch.sigmoid(model(Xt).squeeze(1)).numpy()
    model.eval()

    # NNUE baseline: logistic map cp -> p, fitted on the training games.
    cp_tr = nnue_cp(args.eval, train)
    cp_te = nnue_cp(args.eval, test)
    a, b = 0.0, 0.0
    for _ in range(3000):  # gradient descent on BCE over draws as soft labels
        p = 1 / (1 + np.exp(-(a * cp_tr / 400 + b)))
        g = p - ztr
        a -= 0.5 * np.mean(g * cp_tr / 400)
        b -= 0.5 * np.mean(g)
    nnue_te = 1 / (1 + np.exp(-(a * cp_te / 400 + b)))

    mask = (zte != 0.5)
    lab = (zte[mask] == 1.0).astype(int)
    print("held-out (wins vs losses, draws excluded for AUC):")
    print(f"  head (with NNUE input): AUC {auc(head_te[mask].tolist(), lab.tolist()):.4f}  bce(all) {bce(head_te, zte):.4f}")
    print(f"  nnue : AUC {auc(nnue_te[mask].tolist(), lab.tolist()):.4f}  bce(all) {bce(nnue_te, zte):.4f}  (calibrated a={a:.2f} b={b:.2f})")
    print(f"  train-set head bce {bce(head_tr, ztr[nv:]):.4f}")
    if args.out:
        torch.save(model.state_dict(), args.out)


if __name__ == "__main__":
    main()
