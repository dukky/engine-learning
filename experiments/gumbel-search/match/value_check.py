#!/usr/bin/env python3
"""How well does the NNUE value predict the game result?

Replays the match logs (jsonl from match.py), evaluates every position with
chesscore-nnue (side to move, cp), and measures the AUC of the value for
predicting the side to move's result (wins vs losses; draws are skipped),
split by game phase (ply).

usage: value_check.py --eval ../chesscore-nnue/target/release/eval_fens LOG.jsonl [LOG2.jsonl ...]
"""
import argparse
import json
import subprocess

import chess


def auc(scores, labels):
    """Mann-Whitney AUC: P(score of a win > score of a loss)."""
    pairs = sorted(zip(scores, labels))
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg = (i + j + 1) / 2  # 1-based average rank of the tie group
        rank_sum += avg * sum(lab for _, lab in pairs[i:j])
        i = j
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("logs", nargs="+")
    args = ap.parse_args()

    rows = []  # (fen, ply, win_for_stm: 1/0)
    for path in args.logs:
        for line in open(path):
            g = json.loads(line)
            res_w = g["res_a"] if g["a_white"] else 1.0 - g["res_a"]
            if res_w == 0.5:
                continue  # draws carry no win/loss label
            start = g["start"]
            board = chess.Board() if start == "startpos" else chess.Board(start[4:])
            for ply, uci in enumerate(g["moves"]):
                stm_white = board.turn == chess.WHITE
                won = (res_w == 1.0) == stm_white
                rows.append((board.fen(), ply, int(won)))
                board.push_uci(uci)

    out = subprocess.run([args.eval], input="\n".join(r[0] for r in rows) + "\n",
                         capture_output=True, text=True, check=True).stdout.split("\n")
    vals = [float(v) for v in out[: len(rows)]]
    labels = [r[2] for r in rows]
    plies = [r[1] for r in rows]
    print(f"positions {len(rows)} (wins {sum(labels)}, losses {len(labels) - sum(labels)}), overall AUC {auc(vals, labels):.3f}")
    for lo, hi in [(0, 20), (20, 40), (40, 80), (80, 10_000)]:
        idx = [i for i, p in enumerate(plies) if lo <= p < hi]
        if idx:
            a = auc([vals[i] for i in idx], [labels[i] for i in idx])
            print(f"  plies {lo:3d}-{hi if hi < 10_000 else '+':>3}: n={len(idx):5d} AUC {a:.3f}")


if __name__ == "__main__":
    main()
