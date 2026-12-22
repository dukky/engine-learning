"""Opening suite: ply-16 positions of held-out T80 games that began from the standard start.

usage: make_openings.py VAL.t80p N OUT [EXCLUDE ...]  -> lines "fen <FEN>" (for match.py / tc_match.py)
Keeps positions whose |root Q| < 0.3 (roughly balanced), skips duplicates and every position in
the EXCLUDE files (earlier opening sets; the move counters are ignored).
"""
import sys
import numpy as np
import chess

REC = 320
raw = np.memmap(sys.argv[1], dtype=np.uint8, mode="r").reshape(-1, REC)
n, out = int(sys.argv[2]), sys.argv[3]
PT = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
key = lambda fen: " ".join(fen.split()[:4])
seen, lines = set(), []
for p in sys.argv[4:]:
    seen |= {key(l[4:]) for l in open(p) if l.startswith("fen ")}
print(len(seen), "positions excluded")


def decode_fen(r):
    black = r[35] == 1
    b = chess.Board(None)
    for s in range(64):
        p = (r[s // 2] >> (4 * (s % 2))) & 15
        if p:
            b.set_piece_at(s ^ (56 if black else 0), chess.Piece(PT[(p - 1) % 6], chess.WHITE if (p <= 6) != black else chess.BLACK))
    return b.board_fen()


ply = raw[:, 58:60].copy().view(np.uint16)[:, 0]
std = False
for i in range(len(raw)):
    r = raw[i]
    if ply[i] == 0:
        std = decode_fen(r) == chess.STARTING_BOARD_FEN
    if ply[i] != 16 or not std:
        continue
    black = r[35] == 1
    rq = r[44:48].copy().view(np.float32)[0]
    if abs(rq) > 0.3:
        continue
    b = chess.Board(None)
    for s in range(64):
        p = (r[s // 2] >> (4 * (s % 2))) & 15
        if p:
            ours = p <= 6
            white = ours != black
            b.set_piece_at(s ^ (56 if black else 0), chess.Piece(PT[(p - 1) % 6], chess.WHITE if white else chess.BLACK))
    b.turn = chess.BLACK if black else chess.WHITE
    c = int(r[32])
    us_oo, us_ooo, th_oo, th_ooo = c & 1, c & 2, c & 4, c & 8
    w_oo, w_ooo, b_oo, b_ooo = (th_oo, th_ooo, us_oo, us_ooo) if black else (us_oo, us_ooo, th_oo, th_ooo)
    b.castling_rights = (chess.BB_H1 if w_oo else 0) | (chess.BB_A1 if w_ooo else 0) | (chess.BB_H8 if b_oo else 0) | (chess.BB_A8 if b_ooo else 0)
    fen = b.fen()
    if b.is_valid() and key(fen) not in seen:
        seen.add(key(fen))
        lines.append("fen " + fen)
    if len(lines) >= n:
        break
open(out, "w").write("# held-out T80 game starts (Lc0 test80, ODbL 1.0 / DbCL 1.0; see CREDITS.md)\n" + "\n".join(lines) + "\n")
print(len(lines), "openings")
