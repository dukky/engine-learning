"""Trainer and engine must see the same inputs. Compares, for every FEN, the input rows and the policy
outputs of train2.py with those of the engine (`mcts_uci inputs`), for nets of any input kind.
  check_inputs.py CONVERT MCTS_UCI FENS NET.pt        (NET without .pt is the export the engine loads)
The FEN reaches the trainer as the reader would store it: a record in the frame of the side to move."""
import os, subprocess, sys
import numpy as np
import torch
from compare_nets import load
from train2 import decode


def record(fen):
    board, stm, cas, _, r50 = fen.split()[:5]
    sq = [0] * 64
    for r, row in enumerate(board.split("/")):
        f = 0
        for c in row:
            if c.isdigit():
                f += int(c)
                continue
            sq[(7 - r) * 8 + f] = "PNBRQKpnbrqk".index(c) + 1
            f += 1
    if stm == "b":
        sq = [sq[s ^ 56] for s in range(64)]
        sq = [0 if p == 0 else p + 6 if p <= 6 else p - 6 for p in sq]
        cas = cas.swapcase()
    o = bytearray(320)
    for s, p in enumerate(sq):
        o[s // 2] |= p << (4 * (s % 2))
    o[32] = sum(1 << i for i, c in enumerate("KQkq") if c in cas)
    o[33] = min(int(r50), 99)
    return bytes(o)


def main():
    conv, uci, fens, pt = sys.argv[1:5]
    fens = [l.strip() for l in open(fens) if l.strip()]
    net = load(pt, "cpu")
    fine = net.nthr > 4608
    net.sum_rows = True
    mirror = open(pt[:-3], "rb").read(12)[8] == 4  # input kind of the export
    tmp = f"check_inputs.{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(b"".join(map(record, fens)))
    raw = subprocess.run([conv, "widen", tmp, str(len(fens))] + (["finemirror"] if mirror else ["fine"] * fine), capture_output=True, check=True).stdout
    os.unlink(tmp)
    raw = np.frombuffer(raw, np.uint8).reshape(len(fens), -1)
    states = max(net.nthr // 768, 1)
    ours, logits = [], []
    with torch.no_grad():
        for i in range(0, len(raw), 1024):
            base, thr, *_ = decode(raw[i:i + 1024].copy(), "cpu", 1.0, 0)
            logits.append(net(base, thr)[0].numpy())
            thr = thr if net.nthr else base[:, :32].masked_fill(base[:, :32] == 772, 0)
            piece = base[:, :32] < 768
            rows = thr // 768 % states * 768 + thr % 768
            for b in range(len(base)):
                cast = [int(c) - 768 + states * 768 for c in base[b, 32:] if c < 772]
                ours.append(sorted(rows[b][piece[b]].tolist() + cast))
    logits = np.concatenate(logits)
    bad, worst, top, castling, black, moves = 0, 0.0, 0, 0, 0, 0
    for quant in ("0", "1"):
        env = dict(os.environ, MCTS_NET=pt[:-3], MCTS_QUANT=quant)
        out = subprocess.run([uci, "inputs"], input="\n".join(fens) + "\n", text=True, capture_output=True, check=True, env=env).stdout.splitlines()
        assert len(out) == len(fens)
        worst, top, moves, n = 0.0, 0, 0, 0
        for k, line in enumerate(out):
            fen, rows, pol = line.split("\t")
            assert fen == fens[k]
            if quant == "0":
                bad += [int(r) for r in rows.split()] != ours[k]
                castling += fen.split()[2] != "-"
                black += fen.split()[1] == "b"
            if not pol:
                continue
            j, l = zip(*((int(a), float(b)) for a, b in (x.split(":") for x in pol.split())))
            t = logits[k][list(j)]
            worst = max(worst, float(np.abs(np.array(l) - t).max()))
            top += int(np.argmax(l) == np.argmax(t)); n += 1; moves += len(j)
        print(f"{'int8 ' if quant == '1' else 'float'} engine: largest logit difference {worst:.6f} over {moves} moves, same top move {top}/{n}")
    print(f"{len(fens)} positions ({black} black to move, {castling} with castling rights), {states} states: {bad} with different input rows")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
