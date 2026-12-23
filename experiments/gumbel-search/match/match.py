#!/usr/bin/env python3
"""Match two UCI engines at the same node budget (both get `go nodes N`).

Rules come from python-chess (checkmate, stalemate, insufficient material,
50-move and threefold repetition, a ply cap). An illegal or missing move loses.
Each opening is played twice with colours swapped. Output: W/D/L, score and an
Elo estimate with a 95% interval.

usage: match.py --a "cmd A" --b "cmd B" --nodes-a 800 --nodes-b 800 --pairs 50 \
                --openings ../../../tools/openings.txt [--plies 300] [--jsonl out.jsonl]
"""
import argparse
import json
import math
import random
import shlex
import subprocess

import chess


class Uci:
    def __init__(self, cmd):
        self.p = subprocess.Popen(shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci")
        self.wait("uciok")
        self.send("isready")
        self.wait("readyok")

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def wait(self, prefix):
        for line in self.p.stdout:
            if line.startswith(prefix):
                return line
        raise RuntimeError("engine exited")

    def bestmove(self, start, moves_uci, nodes):
        pos = "position " + start + (" moves " + " ".join(moves_uci) if moves_uci else "")
        self.send(pos)
        self.send(f"go nodes {nodes}")
        for line in self.p.stdout:
            if line.startswith("bestmove"):
                return line.split()[1]
        raise RuntimeError("engine exited during search")

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def load_openings(path):
    """Each opening is (start, moves): start is 'startpos' or 'fen <FEN>'."""
    out = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.replace("position ", "", 1).split()
        if toks[0] == "fen":
            if "moves" in toks:
                i = toks.index("moves")
                start, moves = " ".join(toks[: i]), toks[i + 1:]
            else:
                start, moves = " ".join(toks), []
        else:
            start, moves = "startpos", toks[2:] if len(toks) > 1 and toks[1] == "moves" else []
        out.append((start, moves))
    return out


def drawn(board):
    """A draw on the board (after the mate test). Not `can_claim_draw`: that is also true when the side to
    move could repeat for the third time or reach the hundredth ply, and so ended games it was winning."""
    return board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100 or board.is_repetition(3)


def play_game(eng_w, eng_b, nodes_w, nodes_b, opening, max_plies):
    """Returns (result for white: 1, 0.5, 0, reason, moves)."""
    start, opening_moves = opening
    board = chess.Board() if start == "startpos" else chess.Board(start[4:])
    moves = []
    for uci in opening_moves:
        mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            raise ValueError(f"illegal opening move {uci}")
        board.push(mv)
        moves.append(uci)
    while True:
        if board.is_checkmate():
            return (0.0 if board.turn == chess.WHITE else 1.0), "checkmate", moves
        if drawn(board):
            return 0.5, "draw", moves
        if len(moves) >= max_plies:
            return 0.5, "ply cap", moves
        eng, nodes = (eng_w, nodes_w) if board.turn == chess.WHITE else (eng_b, nodes_b)
        bm = eng.bestmove(start, moves, nodes)
        try:
            mv = chess.Move.from_uci(bm)
        except ValueError:
            mv = None
        if mv is None or mv not in board.legal_moves:
            side = "white" if board.turn == chess.WHITE else "black"
            return (0.0 if side == "white" else 1.0), f"illegal move {bm} by {side}", moves
        board.push(mv)
        moves.append(bm)


def elo(score, n):
    """Score in [0,1] over n games -> Elo difference and 95% half-width (normal approx)."""
    if n == 0 or score <= 0 or score >= 1:
        return float("nan"), float("nan")
    p = score
    diff = -400 * math.log10(1 / p - 1)
    var = p * (1 - p) / n
    lo = -400 * math.log10(1 / min(max(p - 1.96 * math.sqrt(var), 1e-6), 1 - 1e-6) - 1)
    hi = -400 * math.log10(1 / min(max(p + 1.96 * math.sqrt(var), 1e-6), 1 - 1e-6) - 1)
    return diff, (hi - lo) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="engine A command (its score is reported)")
    ap.add_argument("--b", required=True, help="engine B command")
    ap.add_argument("--nodes-a", type=int, required=True)
    ap.add_argument("--nodes-b", type=int, required=True)
    ap.add_argument("--pairs", type=int, default=20, help="openings; each played twice")
    ap.add_argument("--openings", required=True)
    ap.add_argument("--plies", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jsonl", default=None)
    args = ap.parse_args()

    openings = load_openings(args.openings)
    random.Random(args.seed).shuffle(openings)
    openings = openings[: args.pairs]
    ea, eb = Uci(args.a), Uci(args.b)
    score = 0.0
    games = wins = draws = losses = 0
    log = open(args.jsonl, "w") if args.jsonl else None
    try:
        for i, op in enumerate(openings):
            for a_white in (True, False):
                if a_white:
                    res_w, reason, moves = play_game(ea, eb, args.nodes_a, args.nodes_b, op, args.plies)
                    res_a = res_w
                else:
                    res_w, reason, moves = play_game(eb, ea, args.nodes_b, args.nodes_a, op, args.plies)
                    res_a = 1.0 - res_w
                score += res_a
                games += 1
                wins += res_a == 1.0
                draws += res_a == 0.5
                losses += res_a == 0.0
                if log:
                    log.write(json.dumps({"game": games, "opening": i, "a_white": a_white,
                                          "start": op[0], "res_a": res_a, "reason": reason,
                                          "moves": moves}) + "\n")
                    log.flush()
            s = score / games
            d, h = elo(s, games)
            print(f"{games:4d} games  A {wins}W {draws}D {losses}L  score {s:.3f}  Elo {d:+.0f} +- {h:.0f}", flush=True)
    finally:
        ea.close()
        eb.close()
    s = score / games
    d, h = elo(s, games)
    print(f"FINAL {games} games: A {wins}W {draws}D {losses}L, score {s:.3f}, Elo A-B {d:+.1f} +- {h:.1f}")


if __name__ == "__main__":
    main()
