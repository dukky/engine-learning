"""Label-shard dataset format for the tiny policy net.

A shard is a file of fixed 32-byte records after an 8-byte magic header
``b"RDPOLD1\\0"``.  Little-endian record layout:

==========  ======  =====================================================
offset      size    field
==========  ======  =====================================================
0           8       occupancy bitboard (bit i = square i occupied, a1=0)
8           16      four-bit piece codes for occupied squares in ascending
                    square order, low nibble first.  code = colour*6 + kind
                    (colour 0 white / 1 black; kind 0 P,1 N,2 B,3 R,4 Q,5 K)
24          2       move: bits 0-5 from, 6-11 to, 12-14 promotion
                    (0 none, 1 N, 2 B, 3 R, 4 Q), bit 15 zero
26          1       meta: bit 0 side to move (0 white, 1 black);
                    bits 1-4 castling K,Q,k,q; bits 5-7 zero
27          1       en-passant file 0..7 (a..h) or 0xFF = none.  The rank is
                    implied by the side to move (rank 6 if white to move,
                    rank 3 if black to move), matching FEN en-passant targets
28          2       engine score in centipawns from the side to move's
                    point of view (i16; clamped, 0 if unknown)
30          2       zero padding
==========  ======  =====================================================

Castling rights, en passant and the side to move are kept even though the
policy features ignore them: they are needed to generate legal moves when
training (the softmax mask).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Iterator

import chess

from features import PROMO_CODE, PROMO_FROM_CODE

MAGIC = b"RDPOLD1\0"
RECORD_SIZE = 32
_HEADER = struct.Struct("<Q16sHBBh2x")


@dataclass
class Record:
    occ: int
    pieces: list[int]  # piece codes for occupied squares, ascending square order
    move: chess.Move
    turn: bool
    castling_rights: int
    ep_file: int | None
    score: int

    def board(self) -> chess.Board:
        """Reconstruct a python-chess board (enough for legal move generation)."""
        b = chess.Board(None)
        sqs = []
        occ = self.occ
        while occ:
            lsb = occ & -occ
            sqs.append(lsb.bit_length() - 1)
            occ ^= lsb
        if len(sqs) != len(self.pieces):
            raise ValueError("occupancy and piece nibble count disagree")
        for sq, code in zip(sqs, self.pieces):
            colour = chess.WHITE if code // 6 == 0 else chess.BLACK
            kind = code % 6 + 1  # python-chess PAWN=1 .. KING=6
            b.set_piece_at(sq, chess.Piece(kind, colour))
        b.turn = chess.WHITE if self.turn else chess.BLACK
        b.castling_rights = self.castling_rights
        if self.ep_file is not None:
            rank = 5 if self.turn == chess.WHITE else 2  # rank 6 / rank 3
            b.ep_square = rank * 8 + self.ep_file
        return b


def encode_record(board: chess.Board, move: chess.Move, score_cp: int = 0) -> bytes:
    occ = 0
    codes: list[int] = []
    for sq in range(64):
        piece = board.piece_at(sq)
        if piece is not None:
            occ |= 1 << sq
            colour = 0 if piece.color == chess.WHITE else 1
            kind = (piece.piece_type - 1)  # PAWN=1..KING=6 -> 0..5
            codes.append(colour * 6 + kind)
    if len(codes) > 32:
        raise ValueError("more than 32 pieces")
    packed = bytearray(16)
    for i, code in enumerate(codes):
        if i % 2 == 0:
            packed[i // 2] |= code & 0xF
        else:
            packed[i // 2] |= (code & 0xF) << 4

    promo = PROMO_CODE[move.promotion]
    mv = move.from_square | (move.to_square << 6) | (promo << 12)
    meta = (0 if board.turn == chess.WHITE else 1)
    if board.has_kingside_castling_rights(chess.WHITE):
        meta |= 1 << 1
    if board.has_queenside_castling_rights(chess.WHITE):
        meta |= 1 << 2
    if board.has_kingside_castling_rights(chess.BLACK):
        meta |= 1 << 3
    if board.has_queenside_castling_rights(chess.BLACK):
        meta |= 1 << 4
    ep_file = 0xFF if board.ep_square is None else (board.ep_square % 8)
    score = max(-32768, min(32767, int(score_cp)))
    return _HEADER.pack(occ, bytes(packed), mv, meta, ep_file, score)


def decode_record(data: bytes, offset: int = 0) -> Record:
    occ, packed, mv, meta, ep_file, score = _HEADER.unpack_from(data, offset)
    n_pieces = bin(occ).count("1")
    codes: list[int] = []
    for i in range(n_pieces):
        byte = packed[i // 2]
        code = byte & 0xF if i % 2 == 0 else byte >> 4
        codes.append(code)
    frm = mv & 63
    to = (mv >> 6) & 63
    promo = PROMO_FROM_CODE.get((mv >> 12) & 0x7, None)
    if (mv >> 12) & 0x7 > 4:
        raise ValueError("invalid promotion code")
    move = chess.Move(frm, to, promotion=promo)
    turn = (meta & 1) == 0  # True = white
    # python-chess castling rights are the rook squares (BB_H1, BB_A1, BB_H8, BB_A8).
    castling = 0
    if meta & (1 << 1):
        castling |= chess.BB_H1  # white kingside
    if meta & (1 << 2):
        castling |= chess.BB_A1  # white queenside
    if meta & (1 << 3):
        castling |= chess.BB_H8  # black kingside
    if meta & (1 << 4):
        castling |= chess.BB_A8  # black queenside
    ep = None if ep_file == 0xFF else ep_file
    return Record(occ, codes, move, turn, castling, ep, score)


def read_shard(path: str) -> Iterator[Record]:
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"{path}: bad magic {magic!r}; expected {MAGIC!r}")
        while True:
            chunk = f.read(RECORD_SIZE)
            if not chunk:
                break
            if len(chunk) != RECORD_SIZE:
                raise ValueError(f"{path}: truncated record at end of file")
            yield decode_record(chunk)


def write_shard(path: str, records) -> int:
    n = 0
    with open(path, "wb") as f:
        f.write(MAGIC)
        for rec in records:
            f.write(rec)  # bytes already
            n += 1
    return n
