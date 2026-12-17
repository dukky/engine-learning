#!/usr/bin/env python3
"""UCI engine that plays a uniformly random legal move (sanity opponent)."""
import random
import sys

import chess

board = chess.Board()
rng = random.Random(7)
for line in sys.stdin:
    t = line.split()
    if not t:
        continue
    if t[0] == "uci":
        print("id name random", flush=True)
        print("uciok", flush=True)
    elif t[0] == "isready":
        print("readyok", flush=True)
    elif t[0] == "position":
        if t[1] == "fen":
            end = t.index("moves") if "moves" in t else len(t)
            board = chess.Board(" ".join(t[2:end]))
        else:
            board = chess.Board()
        if "moves" in t:
            for u in t[t.index("moves") + 1:]:
                board.push_uci(u)
    elif t[0] == "go":
        moves = list(board.legal_moves)
        print("bestmove " + (rng.choice(moves).uci() if moves else "0000"), flush=True)
    elif t[0] == "quit":
        break
