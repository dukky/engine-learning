"""Held-out loss of value nets, computed by the engine itself. Only for finding broken nets: games choose.

usage: score_values.py CONVERT RECORDS SIZE UCI NET [UCI NET ...]      (MCTS_NET: any policy net)
RECORDS: T80P records of SIZE bytes from the held-out hour (val200k.f, 384). Each NET is read by the mcts_uci before it
(its own-net width must fit). Loss: mean squared error of the expected score against 0.5 result + 0.5 Lc0's Q, the
trainer's own measure; also with the best single stretch of the net's values, and by kind of position.
"""
import math, os, struct, subprocess, sys


def fen_of(r):
    """FEN (White to move) and number of men of a T80P record."""
    rows, men = [], 0
    for rank in range(7, -1, -1):
        row, gap = "", 0
        for s in range(rank * 8, rank * 8 + 8):
            p = r[s // 2] >> 4 * (s % 2) & 15
            if p == 0:
                gap += 1
                continue
            row += (str(gap) if gap else "") + ".PNBRQKpnbrqk"[p]
            gap, men = 0, men + 1
        rows.append(row + (str(gap) if gap else ""))
    cas = "".join(c for k, c in enumerate("KQkq") if r[32] >> k & 1) or "-"
    return f"{'/'.join(rows)} w {cas} - {r[33]} 1", men


def engine_values(uci, net, fens):
    """W - L of a value net as the engine computes it."""
    r = subprocess.run([uci, "values"], input="\n".join(fens) + "\n", capture_output=True, text=True, env={**os.environ, "MCTS_VNET": net}, check=True)
    v = [float(l.rsplit("|", 1)[1]) for l in r.stdout.splitlines()]
    assert len(v) == len(fens)
    return v


def main():
    conv, path, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
    raw = open(path, "rb").read()
    flags = subprocess.run([conv, "unquiet", str(size)], input=raw, capture_output=True, check=True).stdout
    fens, want, kind = [], [], []
    for i in range(len(raw) // size):
        r = raw[i * size:(i + 1) * size]
        fen, men = fen_of(r)
        res, _, q = struct.unpack("<3f", r[36:48])
        fens.append(fen)
        want.append(0.5 + 0.25 * (res + q))
        kind.append((flags[i] & 1, flags[i] & 2, not flags[i], men <= 7))
    names = ["all", "in check", "winning capture", "quiet", "seven men or fewer"]
    picks = [range(len(fens))] + [[i for i, k in enumerate(kind) if k[j]] for j in range(4)]
    print("positions: " + ", ".join(f"{n} {len(p)}" for n, p in zip(names, picks)))
    for uci, net in zip(sys.argv[4::2], sys.argv[5::2]):
        v = engine_values(uci, net, fens)
        loss = lambda idx, c: sum((0.5 + 0.5 * math.tanh(c * math.atanh(max(-0.9999, min(0.9999, v[i])))) - want[i]) ** 2 for i in idx) / max(len(idx), 1)
        best = min((loss(picks[0][::7], c / 20), c / 20) for c in range(8, 41))[1]
        print(f"{os.path.basename(net):24s} " + ", ".join(f"{n} {loss(p, 1):.5f}" for n, p in zip(names, picks)) + f"; stretched x{best:.2f}: {loss(picks[0], best):.5f}", flush=True)


if __name__ == "__main__":
    main()
