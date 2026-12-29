#!/usr/bin/env python3
"""points2scores.py POINTS SCORES: positions with the scores of the engine's plain reference (scripts/netref.py points) for `rdsearch --scores`."""
import struct, sys
with open(sys.argv[2], "wb") as f:
    for line in open(sys.argv[1]):
        q, blk, r, c = [0, 0, 0], 0, 7, 0
        fen = line.split()
        for ch in fen[0]:
            if ch == "/": r, c = r - 1, 0
            elif ch.isdigit(): c += int(ch)
            else:
                b, k = 1 << 8 * r + c, "pnbrqk".index(ch.lower()) + 1
                for i in range(3): q[i] |= b if k >> i & 1 else 0
                blk |= b if ch.islower() else 0
                c += 1
        f.write(struct.pack("<4Q4i", *q, blk, fen[1] == "b", int(line.rsplit("|", 1)[1]), 0, 0))
