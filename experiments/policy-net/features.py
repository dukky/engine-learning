"""Feature encoding shared by the policy-net training code and the Rust engine.

The policy net sees a 768-dim binary vector:

    index = rel * 384 + kind * 64 + sq

    rel  = 0 if the piece belongs to the side to move, 1 otherwise
    kind = 0 Pawn, 1 Knight, 2 Bishop, 3 Rook, 4 Queen, 5 King
    sq   = 0 (a1) .. 63 (h8)

The same layout is implemented in Rust in
`experiments/gumbel-mcts/src/policy.rs` (`features`).
"""

from __future__ import annotations

import chess
import numpy as np

N_IN = 768
N_OUT_HALF = 64
N_OUT = 128

# python-chess piece type -> our kind index
_KIND = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}

PROMO_CODE = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}
PROMO_FROM_CODE = {v: k for k, v in PROMO_CODE.items()}


def feature_index(piece, sq: int, turn: bool) -> int:
    """Active feature index for one piece. `turn` is chess.WHITE / chess.BLACK."""
    rel = 0 if piece.color == turn else 1
    return rel * 384 + _KIND[piece.piece_type] * 64 + sq


def active_features(board: chess.Board) -> list[int]:
    """Sorted list of active feature indices for a position."""
    out = []
    for sq in range(64):
        piece = board.piece_at(sq)
        if piece is not None:
            out.append(feature_index(piece, sq, board.turn))
    return out


def dense_features(board: chess.Board) -> np.ndarray:
    """float32 vector of shape (768,) with 1.0 at active features."""
    x = np.zeros(N_IN, dtype=np.float32)
    for i in active_features(board):
        x[i] = 1.0
    return x


def legal_mask(board: chess.Board) -> np.ndarray:
    """Boolean array [64, 64] indexed [from, to] of legal (from, to) pairs.

    Promotion variants share one (from, to) slot: the policy head scores a
    move only by its from and to squares and does not choose the promotion
    piece (labels usually use queen; the mask stays unique per from/to).
    """
    mask = np.zeros((N_OUT_HALF, N_OUT_HALF), dtype=bool)
    for mv in board.legal_moves:
        mask[mv.from_square, mv.to_square] = True
    return mask


def move_from_to(move: chess.Move) -> tuple[int, int]:
    return move.from_square, move.to_square
