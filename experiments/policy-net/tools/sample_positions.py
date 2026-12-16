"""Generate sample positions for policy-net smoke tests.

Plays short random-legal games and prints one FEN per position:

    python tools/sample_positions.py --games 50 --out out/positions.txt

These positions are only for pipeline smoke tests (random play is not good
training data for a strong policy).  On the desktop, use Rustduck datagen text
(`<FEN> | score | result` lines) with the real data.
"""

from __future__ import annotations

import argparse
import random

import chess


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="-")
    ap.add_argument("--min-ply", type=int, default=4)
    ap.add_argument("--max-ply", type=int, default=60)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    fens = []
    for _ in range(args.games):
        board = chess.Board()
        plies = rng.randint(args.min_ply, args.max_ply)
        for _ in range(plies):
            moves = list(board.legal_moves)
            if not moves or board.is_game_over():
                break
            board.push(rng.choice(moves))
        if not board.is_game_over() and board.piece_map():
            fens.append(board.fen())
    text = "\n".join(fens) + "\n"
    if args.out == "-":
        print(text, end="")
    else:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"wrote {len(fens)} FENs to {args.out}")


if __name__ == "__main__":
    main()
