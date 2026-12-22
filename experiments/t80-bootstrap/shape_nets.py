"""Stand-in nets for timing a shape before it is trained: a random part of the units of a trained net,
so that the share of zero activations, which sets the cost of the second layer, is a real one.

usage: shape_nets.py RUSTDUCK_NNUE.bin V1.mcn OUT_DIR
A (1024 a side), B (512): pairs of units of Rustduck's net (H 1536, kb16m-s4, 8-bit rows).
C512, C768: v1's threat layer seen from both sides (MCNET3), 512 or 512 + 256 of its units, 32 outputs.
Timing only: never play them.
"""
import struct, sys
import numpy as np

KB, B, H1, H2, H = 64, 8, 32, 32, 1536


def rustduck(raw, half, rng):
    assert raw[:4] == b"RDN8" and raw[4] in (0, 2)
    n = KB * 768 * H
    ft = np.frombuffer(raw, np.int8, n, 8).reshape(-1, 2, H // 2)
    t = np.frombuffer(raw, "<i2", offset=8 + n)
    pick = np.sort(rng.choice(H // 2, half, replace=False))
    cut = lambda a: a.reshape(-1, 2, H // 2)[:, :, pick].tobytes()
    out, o = [raw[:8], cut(ft)], 0
    def take(k):
        nonlocal o
        o += k
        return t[o - k:o]
    out += [cut(take(H)), cut(take(B * 2 * H)), take(B).tobytes()]
    for _ in range(B):
        out += [cut(take(H1 * H)), take(H1 + H2 * H1 + H2 + H2 + 1).tobytes()]
    assert o == len(t)
    return b"".join(out)


def two_sided(raw, extra, rng):
    kind, heads, h1, h2 = struct.unpack("<4I", raw[8:24])
    assert raw[:6] == b"MCNET2" and (kind, heads) == (1, 2)
    t, o = np.frombuffer(raw, "<f4", offset=24), 0
    def take(*shape):
        nonlocal o
        k = int(np.prod(shape)); o += k
        return t[o - k:o].reshape(shape)
    w1, b1, w2, b2 = take(4612, h1), take(h1), take(h1, h2), take(h2)
    rest = t[o:]
    u = np.concatenate([np.arange(h1), rng.choice(h1, extra, replace=False)])
    ours = w2[u] * 0.5
    theirs = -ours[:, rng.permutation(h2)]
    head = b"MCNET3\0\0" + struct.pack("<4I", kind, heads, len(u), h2)
    return head + b"".join(a.astype("<f4").tobytes() for a in (w1[:, u], b1[u], ours, theirs, b2, rest))


if __name__ == "__main__":
    nnue, v1 = open(sys.argv[1], "rb").read(), open(sys.argv[2], "rb").read()
    rng = np.random.default_rng(1)
    for name, data in {"A.bin": rustduck(nnue, 512, rng), "B.bin": rustduck(nnue, 256, rng), "C512.mcn": two_sided(v1, 0, rng), "C768.mcn": two_sided(v1, 256, rng)}.items():
        open(f"{sys.argv[3]}/{name}", "wb").write(data)
        print(name, len(data))
