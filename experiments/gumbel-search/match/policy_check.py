#!/usr/bin/env python3
"""Does the policy's top move match the move the eventual winner played?

For each logged position (the side to move won or lost; draws skipped) the
policy (float weights from policy-net) gives a score for every legal move;
we check whether its argmax is the move actually played, by ply, and compare
with the chance rate (1 / legal moves). Also reports how the winner's moves
rank under the policy (mean rank, top-3 rate).

usage: policy_check.py --npz ../policy-net/out/p579k-e6.rdpol.npz LOG.jsonl [...]
"""
import argparse
import json
import os
import sys

import chess
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "policy-net"))
import features  # noqa: E402


def policy_scores(W1, b1, W2, b2, board, moves):
    x = features.dense_features(board).astype(np.float32)
    h = np.maximum(W1 @ x + b1, 0.0)
    out = W2 @ h + b2
    return np.array([out[m.from_square] + out[64 + m.to_square] for m in moves])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("logs", nargs="+")
    args = ap.parse_args()
    w = np.load(args.npz)
    W1, b1, W2, b2 = w["W1"], w["b1"], w["W2"], w["b2"]

    buckets = [(0, 20), (20, 40), (40, 80), (80, 10_000)]
    stats = {b: {"n": 0, "top1": 0, "chance": 0.0, "rank": 0.0, "top3": 0} for b in buckets}
    for path in args.logs:
        for line in open(path):
            g = json.loads(line)
            res_w = g["res_a"] if g["a_white"] else 1.0 - g["res_a"]
            if res_w == 0.5:
                continue
            start = g["start"]
            board = chess.Board() if start == "startpos" else chess.Board(start[4:])
            for ply, uci in enumerate(g["moves"]):
                stm_white = board.turn == chess.WHITE
                won = (res_w == 1.0) == stm_white
                if won:  # only the winner's choices: is the policy agreeing with a winning move?
                    moves = list(board.legal_moves)
                    played = chess.Move.from_uci(uci)
                    s = policy_scores(W1, b1, W2, b2, board, moves)
                    order = np.argsort(-s)
                    rank = int(np.where(np.array([m == played for m in moves])[order])[0][0]) + 1
                    for lo, hi in buckets:
                        if lo <= ply < hi:
                            st = stats[(lo, hi)]
                            st["n"] += 1
                            st["top1"] += rank == 1
                            st["top3"] += rank <= 3
                            st["rank"] += rank
                            st["chance"] += 1.0 / len(moves)
                board.push_uci(uci)

    print("winner's moves: policy top-1 agreement, top-3, mean rank, vs chance (1/legal)")
    for lo, hi in buckets:
        st = stats[(lo, hi)]
        if st["n"] == 0:
            continue
        n = st["n"]
        print(f"  plies {lo:3d}-{hi if hi < 10_000 else '+':>3}: n={n:5d}  top1 {100*st['top1']/n:5.1f}%  "
              f"top3 {100*st['top3']/n:5.1f}%  mean rank {st['rank']/n:5.1f}  chance {100*st['chance']/n:5.1f}%")


if __name__ == "__main__":
    main()
