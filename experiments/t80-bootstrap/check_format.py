"""Verify v6format.INDEX and the board decoding on real data.

For every record: the entries with probability >= 0 must be exactly the legal
moves (python-chess), and every played promotion must produce the promoted
piece in the next record. Prints the match counts; any mismatch is a bug.
"""
import glob, gzip, sys
import numpy as np
import chess
from v6format import V6, INDEX, piece_boards

PT = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

def board_from(rec):
    b = chess.Board(None)
    for i, bb in enumerate(piece_boards(rec)):
        colour = chess.WHITE if i < 6 else chess.BLACK
        while bb:
            s = (bb & -bb).bit_length() - 1
            bb &= bb - 1
            b.set_piece_at(s, chess.Piece(PT[i % 6], colour))
    b.turn = chess.WHITE
    cr = 0
    if rec["us_oo"]: cr |= chess.BB_H1
    if rec["us_ooo"]: cr |= chess.BB_A1
    if rec["them_oo"]: cr |= chess.BB_H8
    if rec["them_ooo"]: cr |= chess.BB_A8
    b.castling_rights = cr
    return b

def to_uci_key(b, f, t, p):
    if b.piece_type_at(f) == chess.KING and abs((t % 8) - (f % 8)) > 1 and f // 8 == t // 8:
        t = f + 2 if t > f else f - 2  # king-takes-rook -> standard castling
    if p == 0 and b.piece_type_at(f) == chess.PAWN and t >= 56:
        p = "n"
    return (f, t, p or None)

def legal_keys(b):
    return set((m.from_square, m.to_square, chess.piece_symbol(m.promotion) if m.promotion else None) for m in b.legal_moves)

files = sorted(glob.glob(sys.argv[1]))[: int(sys.argv[2])]
ok = bad = pok = pbad = 0
for fn in files:
    recs = np.frombuffer(gzip.open(fn).read(), dtype=V6)
    boards = [board_from(r) for r in recs]
    for i, (r, b) in enumerate(zip(recs, boards)):
        data = set(to_uci_key(b, *INDEX[j]) for j in np.nonzero(r["probs"] >= 0)[0])
        if data == legal_keys(b):
            ok += 1
        else:
            bad += 1
            if bad <= 3:
                print("MISMATCH", b.fen(), sorted(data - legal_keys(b), key=str)[:4], sorted(legal_keys(b) - data, key=str)[:4])
        f, t, p = to_uci_key(b, *INDEX[int(r["played_idx"])])
        if p and i + 1 < len(recs):
            got = boards[i + 1].piece_at(chess.square_mirror(t))
            if got and got.symbol() == p:
                pok += 1
            else:
                pbad += 1
                print("PROMO MISMATCH", b.fen(), f, t, p, got)
print(f"legal sets: {ok} match, {bad} mismatch; promotions: {pok} match, {pbad} mismatch")
