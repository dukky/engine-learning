"""Decision quality vs the T80 most-visited move on held-out positions.

For each sampled held-out T80 position (plies 20-79 by default), ask several
UCI engines for a move at a fixed budget (`go nodes N`, deterministic) and
report agreement with the T80 move (Lc0 test80, a strong MCTS with a large net)
with a 95% interval, plus pairwise complementarity: of the positions where
engine X disagrees with T80, how often engine Y agrees.

usage: decision_check.py VAL.t80p N "name=cmd@nodes" ... [--every K] [--out jsonl]
"""
import json, math, shlex, subprocess, sys
import numpy as np
import chess

REC = 320
PT = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def board_and_move(r):
    black = r[35] == 1
    flip = 56 if black else 0
    b = chess.Board(None)
    for s in range(64):
        p = (r[s // 2] >> (4 * (s % 2))) & 15
        if p:
            b.set_piece_at(s ^ flip, chess.Piece(PT[(p - 1) % 6], chess.WHITE if (p <= 6) != black else chess.BLACK))
    b.turn = chess.BLACK if black else chess.WHITE
    c = int(r[32])
    us_oo, us_ooo, th_oo, th_ooo = c & 1, c & 2, c & 4, c & 8
    w_oo, w_ooo, b_oo, b_ooo = (th_oo, th_ooo, us_oo, us_ooo) if black else (us_oo, us_ooo, th_oo, th_ooo)
    b.castling_rights = (chess.BB_H1 if w_oo else 0) | (chess.BB_A1 if w_ooo else 0) | (chess.BB_H8 if b_oo else 0) | (chess.BB_A8 if b_ooo else 0)
    b.halfmove_clock = int(r[33])
    code = int(r[64]) | int(r[65]) << 8
    f, t, pr = (code & 63) ^ flip, ((code >> 6) & 63) ^ flip, (code >> 12) & 3
    promo = None
    if b.piece_type_at(f) == chess.PAWN and chess.square_rank(t) in (0, 7):
        promo = [chess.QUEEN, chess.KNIGHT, chess.ROOK, chess.BISHOP][pr]
    return b, chess.Move(f, t, promo)


class Uci:
    def __init__(self, cmd):
        self.p = subprocess.Popen(shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci"); self.wait("uciok"); self.send("isready"); self.wait("readyok")

    def send(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def wait(self, pre):
        for line in self.p.stdout:
            if line.startswith(pre):
                return line
        raise RuntimeError("engine exited")

    def move(self, fen, nodes):
        self.send("ucinewgame"); self.send("position fen " + fen); self.send(f"go nodes {nodes}")
        return self.wait("bestmove").split()[1]


def main():
    args = sys.argv[1:]
    every = int(args[args.index("--every") + 1]) if "--every" in args else 97
    out = args[args.index("--out") + 1] if "--out" in args else None
    pos_args = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or not args[i - 1].startswith("--"))]
    raw = np.memmap(pos_args[0], dtype=np.uint8, mode="r").reshape(-1, REC)
    n = int(pos_args[1])
    engines = []
    for spec in pos_args[2:]:
        name, rest = spec.split("=", 1)
        cmd, nodes = rest.rsplit("@", 1)
        engines.append((name, Uci(cmd), int(nodes)))
    ply = raw[:, 58:60].copy().view(np.uint16)[:, 0]
    rows = [i for i in range(0, len(raw), every) if 20 <= ply[i] < 80][:n]
    agree = {e[0]: [] for e in engines}
    log = open(out, "w") if out else None
    for k, i in enumerate(rows):
        b, ref = board_and_move(raw[i])
        if ref not in b.legal_moves:
            continue
        rec = {"fen": b.fen(), "t80": ref.uci()}
        for name, eng, nodes in engines:
            mv = eng.move(b.fen(), nodes)
            rec[name] = mv
            agree[name].append(mv == ref.uci())
        if log:
            log.write(json.dumps(rec) + "\n")
        if (k + 1) % 200 == 0:
            print(k + 1, {nm: round(sum(v) / len(v), 3) for nm, v in agree.items()}, flush=True)
    m = len(next(iter(agree.values())))
    print(f"positions {m} (plies 20-79, every {every}th record)")
    for nm, v in agree.items():
        p = sum(v) / m
        h = 1.96 * math.sqrt(p * (1 - p) / m)
        print(f"{nm:16s} agrees with T80: {p:.3f} +- {h:.3f}")
    names = list(agree)
    for x in names:
        for y in names:
            if x != y:
                miss = [j for j in range(m) if not agree[x][j]]
                if miss:
                    print(f"where {x} misses ({len(miss)}), {y} agrees: {sum(agree[y][j] for j in miss) / len(miss):.3f}")


if __name__ == "__main__":
    main()
