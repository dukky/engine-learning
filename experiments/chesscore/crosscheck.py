#!/usr/bin/env python3
"""Check `crosscheck` output (stdin) against Rustduck: legal moves and perft 2 of every position.
usage: crosscheck 200 1 | crosscheck.py /path/to/rustduck"""
import re, subprocess, sys

lines = [l.rstrip("\n").split("|") for l in sys.stdin]
fens = [l[0] for l in lines]
script = "".join(f"position fen {f}\ndivide 1\nperft 2\nisready\n" for f in fens) + "quit\n"
out = subprocess.run([sys.argv[1]], input=script, capture_output=True, text=True).stdout.split("readyok")
bad = 0
for l, block in zip(lines, out):
    want = sorted(m.rstrip("*") for m in l[1].split())
    got = sorted(re.findall(r"^([a-h][1-8][a-h][1-8][nbrq]?)\b", block, re.M))
    nodes = re.findall(r"perft depth 2 nodes (\d+)", block)
    if want != got or nodes != [l[3]]:
        bad += 1
        if bad <= 5:
            print("DIFFERS", l[0], set(want) ^ set(got), l[3], nodes)
print(f"{len(lines)} positions ({len(set(fens))} different), {bad} differ")
sys.exit(bad != 0 or len(out) <= len(lines) - 1)
