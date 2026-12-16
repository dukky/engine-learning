"""Small self-checks for the policy-net data path (no external test runner).

Run with the experiment venv:
    python tests/test_pipeline.py
"""

from __future__ import annotations

import os
import sys
import tempfile

import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dataset  # noqa: E402
import features  # noqa: E402
import model_io  # noqa: E402


def test_features():
    b = chess.Board()
    feats = set(features.active_features(b))
    # White rook a1: rel 0, kind R=3 -> 3*64 + 0 = 192
    assert 192 in feats
    # White pawn a2: sq 8 -> kind 0 -> 8
    assert 8 in feats
    # White king e1: sq 4, kind 5 -> 5*64 + 4 = 324
    assert 324 in feats
    # Black king e8: sq 60, rel 1 -> 384 + 5*64 + 60 = 764
    assert 764 in feats
    assert len(feats) == 32


def test_record_roundtrip():
    # A position with castling rights open on both sides and a promotion move.
    board = chess.Board()
    for uci in ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"]:
        board.push_uci(uci)
    mv = chess.Move.from_uci("e1g1")  # white castles
    rec_bytes = dataset.encode_record(board, mv, score_cp=37)
    assert len(rec_bytes) == dataset.RECORD_SIZE
    rec = dataset.decode_record(rec_bytes)
    b2 = rec.board()
    assert b2.board_fen() == board.board_fen(), (b2.board_fen(), board.board_fen())
    assert b2.turn == board.turn
    assert b2.castling_xfen() == board.castling_xfen()
    assert b2.ep_square == board.ep_square
    assert rec.move == mv
    assert rec.score == 37
    assert mv in b2.legal_moves


def test_record_promotion_and_ep():
    board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    mv = chess.Move.from_uci("a7a8q")
    rec = dataset.decode_record(dataset.encode_record(board, mv))
    assert rec.move == mv
    assert rec.move in rec.board().legal_moves

    board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    mv = chess.Move.from_uci("e5d6")
    rec = dataset.decode_record(dataset.encode_record(board, mv))
    b2 = rec.board()
    assert b2.ep_square == board.ep_square
    assert mv in b2.legal_moves


def test_rdpol_roundtrip_and_forward():
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "net.rdpol")
        net = model_io.make_random_net(path, seed=5)
        loaded = model_io.load_rdpol(path)
        assert (loaded.w1 == net.w1).all() and (loaded.s1 == net.s1).all()
        board = chess.Board()
        out = model_io.logits_for_board(loaded, board)
        assert out.shape == (128,)

        # Check against a plain float loop independent of matrix helpers.
        active = features.active_features(board)
        sums = [sum(int(loaded.w1[j, i]) for i in active) for j in range(model_io.N_HIDDEN)]
        hidden = [max(0.0, float(loaded.b1[j]) + float(loaded.s1[j]) * sums[j]) for j in range(model_io.N_HIDDEN)]
        expect = [
            float(loaded.b2[o]) + float(loaded.s2[o]) * sum(float(loaded.w2[o, j]) * hidden[j] for j in range(model_io.N_HIDDEN))
            for o in range(model_io.N_OUT_HALF * 2)
        ]
        for o in range(128):
            assert abs(out[o] - expect[o]) < 1e-5, (o, out[o], expect[o])


def test_dense_and_mask():
    board = chess.Board()
    x = features.dense_features(board)
    assert x.shape == (768,) and x.sum() == 32
    mask = features.legal_mask(board)
    assert mask.sum() == 20  # 16 pawn pushes + 4 knight moves (from/to pairs)
    assert mask[12, 28]  # e2 -> e4


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"{len(fns)} checks passed")
