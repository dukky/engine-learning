"""Check that the Rust policy-net inference matches the numpy reference.

Usage:
    python tests/rust_parity.py --net out/policy.rdpol \
        --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

Needs the Rust binary built:
    (cd ../gumbel-mcts && cargo build --release)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import chess
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # policy-net/
sys.path.insert(0, HERE)
import model_io  # noqa: E402

RUST_BIN = os.path.join(HERE, "..", "gumbel-mcts", "target", "release", "policy_check")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--fen", required=True)
    ap.add_argument("--tol", type=float, default=2e-4)
    args = ap.parse_args()

    if not os.path.exists(RUST_BIN):
        raise SystemExit(f"missing Rust binary {RUST_BIN}; run cargo build --release in experiments/gumbel-mcts")

    out = subprocess.run(
        [RUST_BIN, "--net", args.net, "--fen", args.fen],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.splitlines()
    rust_from = np.array([float(x) for x in out[1].split()[1:]])
    rust_to = np.array([float(x) for x in out[2].split()[1:]])

    net = model_io.load_rdpol(args.net)
    board = chess.Board(args.fen)
    py_out = model_io.logits_for_board(net, board)
    py_from, py_to = py_out[:64], py_out[64:]

    diff = max(np.abs(rust_from - py_from).max(), np.abs(rust_to - py_to).max())
    print(f"max |rust - python| logit difference: {diff:.3e} (tol {args.tol})")
    ok = diff <= args.tol
    if not ok:
        for name, r, p in [("from", rust_from, py_from), ("to", rust_to, py_to)]:
            i = int(np.argmax(np.abs(r - p)))
            print(f"  {name}[{i}]: rust {r[i]:.6f} python {p[i]:.6f}")
        raise SystemExit(1)
    print("parity ok")


if __name__ == "__main__":
    main()
