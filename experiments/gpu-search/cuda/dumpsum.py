#!/usr/bin/env python3
"""One line for the games of dump files (port/tunereplay.cpp's format), whatever order they were written in: the same line, the same games."""
import hashlib
import struct
import sys

T = 17
out, games = [], 0
for path in sys.argv[1:]:
    d, o = open(path, "rb").read(), 0
    while o < len(d):
        n = struct.unpack_from("<4I", d, o + 80)[2]
        end = o + 96 + 8 * T + 16 * n
        out.append(hashlib.sha256(d[o:end]).hexdigest())
        o = end
        games += 1
print(games, "games", hashlib.sha256("".join(sorted(out)).encode()).hexdigest()[:16])
