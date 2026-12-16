"""PyTorch trainer for the tiny factorised policy net (desktop GPU path).

Run on the machine that has the label shards and (optionally) a GPU:

    python train_torch.py --data out/labels-*.rdpol --out out/policy.rdpol \
        --epochs 3 --batch-size 1024 --device cuda

It reads `.rdpol` label shards (see dataset.py), trains the 768 -> 256 ->
(64 from + 64 to) MLP with cross-entropy over legal moves, and exports the
quantised `.rdpol` weight file that the Rust Gumbel-MCTS crate loads.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

import dataset
import features
import model_io
from features import N_IN, N_OUT

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "train_torch.py needs PyTorch (pip install torch). "
        "For a no-dependency smoke trainer use train_numpy.py."
    ) from e


class TorchPolicyNet(nn.Module):
    def __init__(self, hidden: int = model_io.N_HIDDEN):
        super().__init__()
        self.fc1 = nn.Linear(N_IN, hidden)
        self.fc2 = nn.Linear(hidden, N_OUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.fc1(x))
        return self.fc2(h)


class ShardDataset(Dataset):
    """Random access over one or more `.rdpol` shards without loading them."""

    def __init__(self, paths: list[str], limit: int | None = None):
        self.shards = []
        total = 0
        for p in paths:
            n = (os.path.getsize(p) - len(dataset.MAGIC)) // dataset.RECORD_SIZE
            assert n >= 0, f"{p}: too short"
            self.shards.append((p, n))
            total += n
        if limit is not None:
            total = min(total, limit)
        self.total = total
        self._fh = None
        self._fh_path = None
        self._pid = None

    def __len__(self) -> int:
        return self.total

    def _read(self, shard_idx: int, index: int) -> bytes:
        path = self.shards[shard_idx][0]
        if self._fh is None or self._fh_path != path or self._pid != os.getpid():
            if self._fh is not None:
                self._fh.close()
            self._fh = open(path, "rb")
            magic = self._fh.read(len(dataset.MAGIC))
            assert magic == dataset.MAGIC
            self._fh_path = path
            self._pid = os.getpid()
        self._fh.seek(len(dataset.MAGIC) + index * dataset.RECORD_SIZE)
        return self._fh.read(dataset.RECORD_SIZE)

    def __getitem__(self, idx: int):
        remaining = idx
        shard_idx = 0
        for shard_idx, (_, n) in enumerate(self.shards):
            if remaining < n:
                break
            remaining -= n
        rec = dataset.decode_record(self._read(shard_idx, remaining))
        board = rec.board()
        mv = rec.move
        # Fall back to the first legal move if the label is impossible in the
        # reconstructed position (rare; castling ep edge cases).
        if mv not in board.legal_moves:
            legal = list(board.legal_moves)
            if not legal:
                raise ValueError("record has no legal moves")
            mv = legal[0]
        x = features.dense_features(board)
        mask = features.legal_mask(board).reshape(-1)
        label = mv.from_square * 64 + mv.to_square
        return (
            torch.from_numpy(x),
            torch.from_numpy(mask),
            torch.tensor(label, dtype=torch.long),
        )


def move_logits_from_out(out: torch.Tensor) -> torch.Tensor:
    """[B,128] -> [B,4096] from+to move logits."""
    from_l = out[:, : features.N_OUT_HALF].unsqueeze(2)  # [B,64,1]
    to_l = out[:, features.N_OUT_HALF :].unsqueeze(1)  # [B,1,64]
    return (from_l + to_l).reshape(out.shape[0], -1)


def loss_and_acc(model, x, mask, label):
    out = model(x)
    ml = move_logits_from_out(out).masked_fill(~mask, -1e9)
    loss = F.cross_entropy(ml, label)
    acc = (ml.argmax(dim=1) == label).float().mean()
    return loss, acc


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    n = 0
    for x, mask, label in loader:
        x, mask, label = x.to(device), mask.to(device), label.to(device)
        loss, _ = loss_and_acc(model, x, mask, label)
        out = model(x)
        ml = move_logits_from_out(out).masked_fill(~mask, -1e9)
        correct += int((ml.argmax(dim=1) == label).sum().item())
        total_loss += float(loss.item()) * len(label)
        n += len(label)
    model.train()
    return total_loss / max(n, 1), correct / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description="PyTorch trainer for the tiny policy net")
    ap.add_argument("--data", nargs="+", required=True, help=".rdpol label shards")
    ap.add_argument("--out", required=True, help="output .rdpol model + .pt checkpoint")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    full = ShardDataset(args.data, limit=args.limit)
    n_total = len(full)
    n_val = max(1, int(n_total * args.val_fraction))
    n_train = n_total - n_val

    # Split by index (shards are game-ordered, so a tail split is a weak
    # generalisation check; shuffle within the DataLoader for training).
    from torch.utils.data import random_split

    train_ds, val_ds = random_split(
        full, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed)
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=False
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    print(f"dataset: {n_total} positions ({n_train} train, {n_val} val) device={device}")

    model = TorchPolicyNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        t0 = time.time()
        running_loss = 0.0
        running_acc = 0.0
        nb = 0
        for x, mask, label in train_loader:
            x, mask, label = x.to(device), mask.to(device), label.to(device)
            loss, acc = loss_and_acc(model, x, mask, label)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running_loss += float(loss.item())
            running_acc += float(acc.item())
            nb += 1
        va_loss, va_acc = evaluate(model, val_loader, device)
        print(
            f"epoch {epoch + 1}: train loss {running_loss / max(nb, 1):.4f} "
            f"top1 {100 * running_acc / max(nb, 1):.1f}% | val loss {va_loss:.4f} "
            f"top1 {100 * va_acc:.1f}% | {time.time() - t0:.1f}s"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"model": model.state_dict()}, args.out + ".pt")
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    net = model_io.quantize_weights(state["fc1.weight"], state["fc1.bias"], state["fc2.weight"], state["fc2.bias"])
    model_io.save_rdpol(args.out, net)
    print(f"saved {args.out}.pt and quantised {args.out} ({os.path.getsize(args.out)} bytes)")


if __name__ == "__main__":
    main()
