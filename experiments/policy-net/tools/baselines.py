"""Top-1 baselines on the same validation split train_numpy.py uses.

Reports, on the held-out positions of a .rdpol shard:
  uniform  - expected top-1 of picking a random legal move
  mvv-lva  - expected top-1 of a capture-first ordering (victim value
             minus attacker value, promotions first), ties broken uniformly
Usage: python tools/baselines.py --data out/lab200k.rdpol [--seed 1 --val-fraction 0.1]
"""
import argparse
import os
import sys

import numpy as np
import chess

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import dataset  # noqa: E402

VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def score(board: chess.Board, mv: chess.Move) -> int:
    s = 0
    if board.is_capture(mv):
        if board.is_en_passant(mv):
            victim = chess.PAWN
        else:
            victim = board.piece_type_at(mv.to_square) or chess.PAWN
        attacker = board.piece_type_at(mv.from_square) or chess.PAWN
        s += 10 * VAL[victim] - VAL[attacker] + 100
    if mv.promotion:
        s += 200 + VAL.get(mv.promotion, 0)
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    args = ap.parse_args()

    recs = []
    for rec in dataset.read_shard(args.data):
        board = rec.board()
        if rec.move in board.legal_moves:
            recs.append((board, rec.move))
    n = len(recs)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    n_val = max(1, int(n * args.val_fraction))
    val = [recs[i] for i in perm[:n_val]]

    uni = 0.0
    heur = 0.0
    for board, mv in val:
        legal = list(board.legal_moves)
        uni += 1.0 / len(legal)
        scores = {m: score(board, m) for m in legal}
        best = max(scores.values())
        top = [m for m, s in scores.items() if s == best]
        if mv in top:
            heur += 1.0 / len(top)
    print(f"val positions {len(val)}")
    print(f"uniform legal   top1 {100 * uni / len(val):.1f}%")
    print(f"mvv-lva ordering top1 {100 * heur / len(val):.1f}%")


if __name__ == "__main__":
    main()
