"""Reader for Lc0 'v6' training records (8356 bytes each, little-endian).

Written from the public description of the training-data layout (field names
and order), and checked against real test80 data in check_format.py: no Lc0
code is used or ported. Data: Lc0 test80 training games, Open Database
License 1.0 / Database Contents License 1.0 (see CREDITS in this directory).
"""
import gzip
import io
import tarfile

import numpy as np

RECORD = 8356
V6 = np.dtype([
    ("version", "<u4"), ("input_format", "<u4"),
    ("probs", "<f4", (1858,)),
    ("planes", "<u8", (104,)),
    ("us_ooo", "u1"), ("us_oo", "u1"), ("them_ooo", "u1"), ("them_oo", "u1"),
    ("stm", "u1"), ("rule50", "u1"), ("invariance", "u1"), ("dummy", "u1"),
    ("root_q", "<f4"), ("best_q", "<f4"), ("root_d", "<f4"), ("best_d", "<f4"),
    ("root_m", "<f4"), ("best_m", "<f4"), ("plies_left", "<f4"),
    ("result_q", "<f4"), ("result_d", "<f4"),
    ("played_q", "<f4"), ("played_d", "<f4"), ("played_m", "<f4"),
    ("orig_q", "<f4"), ("orig_d", "<f4"), ("orig_m", "<f4"),
    ("visits", "<u4"), ("played_idx", "<u2"), ("best_idx", "<u2"),
    ("policy_kld", "<f4"), ("reserved", "<u4"),
])
assert V6.itemsize == RECORD


def games_from_tar(fileobj):
    """Yield (name, records ndarray) per game from a (streamed) tar of .gz games."""
    with tarfile.open(fileobj=fileobj, mode="r|") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".gz"):
                continue
            raw = tf.extractfile(m).read()
            try:
                data = gzip.decompress(raw)
            except Exception:
                continue
            if len(data) % RECORD:
                continue
            recs = np.frombuffer(data, dtype=V6)
            if len(recs) and recs[0]["version"] == 6:
                yield m.name, recs


def _build_index():
    """Index -> (from, to, promo) in the side-to-move frame, a1=0 .. h8=63.

    Derived and verified on data by check_format.py: 0..1791 are the queen- and
    knight-shaped (from, to) pairs ordered by from then to; a pawn reaching the
    last rank through one of these is a knight promotion. 1792..1857 are the 22
    (from-file, to-file) promotion pairs on the 7th -> 8th rank, ordered by
    from then to, three entries each: queen, rook, bishop. Castling is stored
    as king-takes-own-rook (e1a1 / e1h1).
    """
    idx = []
    for f in range(64):
        fr, ff = divmod(f, 8)
        for t in range(64):
            if t == f:
                continue
            tr, tf = divmod(t, 8)
            dr, df = abs(tr - fr), abs(tf - ff)
            if dr == 0 or df == 0 or dr == df or (dr, df) in ((1, 2), (2, 1)):
                idx.append((f, t, 0))
    for ff in range(8):
        for tf in (ff - 1, ff, ff + 1):
            if 0 <= tf < 8:
                for p in ("q", "r", "b"):
                    idx.append((48 + ff, 56 + tf, p))
    assert len(idx) == 1858
    return idx


INDEX = _build_index()


def piece_boards(rec):
    """12 bitboards (ours P N B R Q K, theirs P N B R Q K), a1=0, side-to-move frame."""
    out = []
    for i in range(12):
        bb = int(rec["planes"][i])
        # the data stores each rank with bit 0 = h-file: mirror the files
        x = 0
        for r in range(8):
            byte = (bb >> (8 * r)) & 0xFF
            rev = int(f"{byte:08b}"[::-1], 2)
            x |= rev << (8 * r)
        out.append(x)
    return out


def mirror_files_u64(a):
    """Vectorised file mirror of uint64 bitboards (numpy array)."""
    a = a.astype(np.uint64)
    m1, m2, m4 = np.uint64(0x5555555555555555), np.uint64(0x3333333333333333), np.uint64(0x0F0F0F0F0F0F0F0F)
    a = ((a >> np.uint64(1)) & m1) | ((a & m1) << np.uint64(1))
    a = ((a >> np.uint64(2)) & m2) | ((a & m2) << np.uint64(2))
    a = ((a >> np.uint64(4)) & m4) | ((a & m4) << np.uint64(4))
    return a
