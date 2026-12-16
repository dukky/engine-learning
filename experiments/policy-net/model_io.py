"""Read/write/quantise the tiny policy net (`.rdpol` format) and forward it in
pure numpy, matching the Rust inference in
`experiments/gumbel-mcts/src/policy.rs`.

Architecture (factorised move policy):

    input  768 binary piece-square features (see features.py)
    hidden 256, ReLU
    output 128 = 64 "from" logits + 64 "to" logits
    logit(move from -> to) = out[from] + out[64 + to]

File layout (little-endian, `.rdpol`):

    0   8   magic b"RDPOL1\\0\\0"
    8   4   u32 n_in = 768
    12  4   u32 n_hidden = 256
    16  4   u32 n_out = 128
    20      f32 s1[n_hidden]   per-hidden-row scale for W1
            f32 b1[n_hidden]
            f32 s2[n_out]      per-output-row scale for W2
            f32 b2[n_out]
            i8  w1[n_hidden * n_in]   row-major [j][i]
            i8  w2[n_out * n_hidden]  row-major [o][j]

Quantisation: symmetric per-row int8 (`q = round(w / s)`, `s = max|row|/127`).
Forward: `h = relu(b1 + s1 * sum_active(w1[j][i]))`,
`out = b2 + s2 * (w2 @ h)`.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import chess
import numpy as np

from features import N_IN, N_OUT, N_OUT_HALF, active_features

MAGIC = b"RDPOL1\0\0"
N_HIDDEN = 256
_HEADER = struct.Struct("<8sIII")


@dataclass
class NetArrays:
    s1: np.ndarray  # f32 [H]
    b1: np.ndarray  # f32 [H]
    s2: np.ndarray  # f32 [N_OUT]
    b2: np.ndarray  # f32 [N_OUT]
    w1: np.ndarray  # i8 [H, N_IN]
    w2: np.ndarray  # i8 [N_OUT, H]


def _quantize_rows(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    W = np.asarray(W, dtype=np.float32)
    maxabs = np.abs(W).max(axis=1)
    scales = np.where(maxabs > 0, maxabs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(W / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def quantize_weights(
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> NetArrays:
    """Quantise float weights (W1 [H,768], b1 [H], W2 [128,H], b2 [128])."""
    w1, s1 = _quantize_rows(W1)
    w2, s2 = _quantize_rows(W2)
    return NetArrays(
        s1=s1.astype(np.float32),
        b1=np.asarray(b1, dtype=np.float32),
        s2=s2.astype(np.float32),
        b2=np.asarray(b2, dtype=np.float32),
        w1=w1,
        w2=w2,
    )


def save_rdpol(path: str, net: NetArrays | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> None:
    """Write a `.rdpol` file from quantised arrays or float weights."""
    if not isinstance(net, NetArrays):
        net = quantize_weights(*net)
    assert net.w1.shape == (N_HIDDEN, N_IN)
    assert net.w2.shape == (N_OUT, N_HIDDEN)
    with open(path, "wb") as f:
        f.write(_HEADER.pack(MAGIC, N_IN, N_HIDDEN, N_OUT))
        f.write(np.asarray(net.s1, dtype="<f4").tobytes())
        f.write(np.asarray(net.b1, dtype="<f4").tobytes())
        f.write(np.asarray(net.s2, dtype="<f4").tobytes())
        f.write(np.asarray(net.b2, dtype="<f4").tobytes())
        f.write(np.asarray(net.w1, dtype=np.int8).tobytes())
        f.write(np.asarray(net.w2, dtype=np.int8).tobytes())


def load_rdpol(path: str) -> NetArrays:
    with open(path, "rb") as f:
        data = f.read()
    magic, n_in, n_hidden, n_out = _HEADER.unpack_from(data, 0)
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic!r}")
    if (n_in, n_hidden, n_out) != (N_IN, N_HIDDEN, N_OUT):
        raise ValueError(f"unsupported shape {(n_in, n_hidden, n_out)}")
    off = _HEADER.size
    s1 = np.frombuffer(data, dtype="<f4", count=n_hidden, offset=off).astype(np.float32)
    off += n_hidden * 4
    b1 = np.frombuffer(data, dtype="<f4", count=n_hidden, offset=off).astype(np.float32)
    off += n_hidden * 4
    s2 = np.frombuffer(data, dtype="<f4", count=n_out, offset=off).astype(np.float32)
    off += n_out * 4
    b2 = np.frombuffer(data, dtype="<f4", count=n_out, offset=off).astype(np.float32)
    off += n_out * 4
    w1 = np.frombuffer(data, dtype=np.int8, count=n_hidden * n_in, offset=off).reshape(n_hidden, n_in)
    off += n_hidden * n_in
    w2 = np.frombuffer(data, dtype=np.int8, count=n_out * n_hidden, offset=off).reshape(n_out, n_hidden)
    off += n_out * n_hidden
    if off != len(data):
        raise ValueError(f"size mismatch: parsed {off} bytes, file has {len(data)}")
    return NetArrays(s1=s1, b1=b1, s2=s2, b2=b2, w1=w1.copy(), w2=w2.copy())


def forward_arrays(net: NetArrays, active: list[int]) -> np.ndarray:
    """128 logits for the active features; mirrors the Rust forward pass."""
    if not active:
        sums = np.zeros(N_HIDDEN, dtype=np.int32)
    else:
        sums = net.w1[:, active].astype(np.int32).sum(axis=1)
    hidden = np.maximum(net.b1 + net.s1 * sums.astype(np.float32), 0.0).astype(np.float32)
    out = net.b2 + net.s2 * (net.w2.astype(np.float32) @ hidden)
    return out.astype(np.float32)


def logits_for_board(net: NetArrays, board: chess.Board) -> np.ndarray:
    return forward_arrays(net, active_features(board))


def move_scores_from_out(out: np.ndarray, board: chess.Board) -> dict[str, float]:
    """Scores for legal moves: from_logit[from] + to_logit[to]."""
    scores: dict[str, float] = {}
    for mv in board.legal_moves:
        scores[mv.uci()] = float(out[mv.from_square] + out[N_OUT_HALF + mv.to_square])
    return scores


def make_random_net(path: str, seed: int = 1) -> NetArrays:
    """Write a deterministic random-weight net (for parity tests / smoke)."""
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, 0.05, size=(N_HIDDEN, N_IN)).astype(np.float32)
    b1 = rng.normal(0.0, 0.05, size=(N_HIDDEN,)).astype(np.float32)
    W2 = rng.normal(0.0, 0.10, size=(N_OUT, N_HIDDEN)).astype(np.float32)
    b2 = rng.normal(0.0, 0.05, size=(N_OUT,)).astype(np.float32)
    net = quantize_weights(W1, b1, W2, b2)
    save_rdpol(path, net)
    return net
