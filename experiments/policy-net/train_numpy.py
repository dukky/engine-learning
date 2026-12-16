"""Pure-numpy trainer for the tiny factorised policy net (smoke / reference).

The PyTorch script (`train_torch.py`) is the one to use on the desktop GPU;
this script has no dependency beyond numpy + python-chess and exists so the
whole pipeline (labels -> training -> quantised export -> Rust inference) can
be verified anywhere.

Loss: cross-entropy over the legal (from, to) moves, where
    logit(from, to) = from_head[from] + to_head[to].
Promotion variants share a from/to pair; the label is the labelled move's
from/to.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

import dataset
import features
import model_io

N_IN = features.N_IN
N_OUT = features.N_OUT
H = model_io.N_HIDDEN
OUT_HALF = features.N_OUT_HALF


def load_dataset(path: str, limit: int | None = None):
    xs, masks, labels = [], [], []
    skipped = 0
    for i, rec in enumerate(dataset.read_shard(path)):
        if limit is not None and i >= limit:
            break
        board = rec.board()
        mv = rec.move
        if mv not in board.legal_moves:
            skipped += 1
            continue
        xs.append(features.dense_features(board))
        masks.append(features.legal_mask(board))
        labels.append((mv.from_square, mv.to_square))
    if skipped:
        print(f"skipped {skipped} records with illegal label moves for reconstructed board")
    return np.stack(xs), np.stack(masks), np.array(labels, dtype=np.int64)


def init_params(seed: int):
    rng = np.random.default_rng(seed)
    W1 = (rng.standard_normal((H, N_IN)) * np.sqrt(2.0 / N_IN)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.standard_normal((N_OUT, H)) * np.sqrt(2.0 / H)).astype(np.float32)
    b2 = np.zeros(N_OUT, dtype=np.float32)
    return [W1, b1, W2, b2]


def forward(params, X):
    W1, b1, W2, b2 = params
    h_pre = X @ W1.T + b1  # [B,H]
    h = np.maximum(h_pre, 0.0)
    out = h @ W2.T + b2  # [B,128]
    return h_pre, h, out


def masked_move_logits(out, mask):
    """[B,64,64] logits masked to -1e9 off legal moves, plus per-sample max."""
    from_l = out[:, :OUT_HALF][:, :, None]  # [B,64,1]
    to_l = out[:, OUT_HALF:][:, None, :]  # [B,1,64]
    logits = from_l + to_l
    neg = np.where(mask, 0.0, -1e9).astype(np.float32)
    return logits + neg


def evaluate(params, X, masks, labels, quantized: model_io.NetArrays | None = None):
    """Return (loss, top1 accuracy) on a dataset."""
    N = X.shape[0]
    total_loss = 0.0
    correct = 0
    bs = 512
    for start in range(0, N, bs):
        xb = X[start:start + bs]
        mb = masks[start:start + bs]
        lb = labels[start:start + bs]
        if quantized is None:
            _, _, out = forward(params, xb)
        else:
            outs = []
            for row in xb:
                active = np.nonzero(row)[0].tolist()
                outs.append(model_io.forward_arrays(quantized, active))
            out = np.stack(outs)
        logits = masked_move_logits(out, mb)  # [B,64,64]
        flat = logits.reshape(len(xb), -1)
        mx = flat.max(axis=1, keepdims=True)
        ex = np.exp(flat - mx)
        denom = ex.sum(axis=1, keepdims=True)
        lf, lt = lb[:, 0], lb[:, 1]
        idx = lf * 64 + lt
        logp = (flat[np.arange(len(xb)), idx] - mx[:, 0]) - np.log(denom[:, 0])
        total_loss += float(-logp.sum())
        pred = flat.argmax(axis=1)
        correct += int((pred == idx).sum())
    return total_loss / N, correct / N


def train(args):
    X, masks, labels = load_dataset(args.data, args.limit)
    N = X.shape[0]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(N)
    n_val = max(1, int(N * args.val_fraction))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    Xtr, Mtr, Ltr = X[train_idx], masks[train_idx], labels[train_idx]
    Xva, Mva, Lva = X[val_idx], masks[val_idx], labels[val_idx]
    print(f"dataset: {N} positions ({len(train_idx)} train, {len(val_idx)} val), features {X.shape[1]}")

    params = init_params(args.seed)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    for epoch in range(args.epochs):
        order = rng.permutation(len(train_idx))
        t0 = time.time()
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            xb, mb, lb = Xtr[idx], Mtr[idx], Ltr[idx]
            B = len(idx)
            h_pre, h, out = forward(params, xb)
            logits = masked_move_logits(out, mb)
            flat = logits.reshape(B, -1)
            mx = flat.max(axis=1, keepdims=True)
            ex = np.exp(flat - mx)
            p = ex / ex.sum(axis=1, keepdims=True)
            # gradient of mean cross-entropy wrt masked move logits
            dflat = p
            dflat[np.arange(B), lb[:, 0] * 64 + lb[:, 1]] -= 1.0
            dflat /= B
            dlog = dflat.reshape(B, 64, 64)
            d_from = dlog.sum(axis=2)
            d_to = dlog.sum(axis=1)
            d_out = np.concatenate([d_from, d_to], axis=1)

            W1, b1, W2, b2 = params
            gW2 = d_out.T @ h
            gb2 = d_out.sum(axis=0)
            dh = d_out @ W2
            dh_pre = dh * (h_pre > 0)
            gW1 = dh_pre.T @ xb
            gb1 = dh_pre.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]

            step += 1
            for i in range(4):
                m[i] = beta1 * m[i] + (1 - beta1) * grads[i]
                v[i] = beta2 * v[i] + (1 - beta2) * (grads[i] * grads[i])
                mhat = m[i] / (1 - beta1 ** step)
                vhat = v[i] / (1 - beta2 ** step)
                params[i] -= args.lr * mhat / (np.sqrt(vhat) + eps)

        tr_loss, tr_acc = evaluate(params, Xtr, Mtr, Ltr)
        va_loss, va_acc = evaluate(params, Xva, Mva, Lva)
        print(
            f"epoch {epoch + 1}: train loss {tr_loss:.4f} top1 {tr_acc * 100:.1f}% | "
            f"val loss {va_loss:.4f} top1 {va_acc * 100:.1f}% | {time.time() - t0:.1f}s"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out + ".npz", W1=params[0], b1=params[1], W2=params[2], b2=params[3])
    net = model_io.quantize_weights(*params)
    model_io.save_rdpol(args.out, net)

    # Evaluate the quantised net (exactly what Rust loads).
    q_loss, q_acc = evaluate(params, Xva, Mva, Lva, quantized=net)
    print(f"saved {args.out} ({os.path.getsize(args.out)} bytes); quantised val loss {q_loss:.4f} top1 {q_acc * 100:.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description="numpy smoke trainer for the tiny policy net")
    ap.add_argument("--data", required=True, help=".rdpol label shard")
    ap.add_argument("--out", required=True, help="output .rdpol model path")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
