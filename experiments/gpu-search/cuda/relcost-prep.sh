#!/bin/bash
# Everything before the turn of cuda/relcost.sh, on one core and without the card. relcost-prep.sh ENGINE  (engine checkout with scripts/netref.py)
cd "$(dirname "$0")/.."; E=$1; V=$HOME/agent-runs/gpu-v11/el/experiments/gpu-search; N=$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue; mkdir -p bin rel
r="nice -n 19 taskset -c ${CORE:-3}"; D=$E/net/desc; R="$r python3 $E/scripts/netref.py"
export PATH=$HOME/cuda-12.8/bin:$PATH
# rows of a real table's size, values divisible by 4; and what the net with them says about the positions, by the plain reference
for c in 256 512; do [ -s rel/$c.rel ] || $r python3 - $N $c rel/$c.rel <<'P'
import random, sys, zlib
net, c, out = open(sys.argv[1], "rb").read(), int(sys.argv[2]), sys.argv[3]
r = random.Random(c)
table = bytes((4 * (v % 13 - 6) if v < 250 else 4 * r.choice([-1, 1]) * r.randint(7, 31)) & 255 for v in range(256))
b = r.randbytes(75040 * c).translate(table)
open(out, "wb").write(b"RDRL\1\0" + c.to_bytes(2, "little") + (75040).to_bytes(4, "little") + zlib.adler32(b, zlib.adler32(net)).to_bytes(4, "little") + b)
P
[ -s rel/$c.points ] || $R points $D/made-rel$c.net $N,rel/$c.rel rel/fens --any-file > rel/$c.points; done
[ -s rel/none.points ] || $R points $D/shipped.net $N rel/fens > rel/none.points
$R cardmap $D/shipped.net > rel/map
G="${CXX:-g++} -std=c++17 -O2 -w -ffp-contract=off"
for m in 1 256 512; do $r $G -DNW_REL=$m port/netpoints.cpp -o bin/np$m || exit 1; done; $r $G port/netpoints.cpp -o bin/np0 || exit 1
np() { echo "$1 mask ${3:-0}: $(REL_MASK=$3 REL_ROWS=rel/$1.rel $r bin/np$1 $N @rel/map+skip rel/$2.points 2>&1 | tail -1)"; }
np 0 none; np 1 none; np 256 none; np 512 none; np 256 256 1; np 512 512 1; np 512 none 1; np 1 none 1
# the same positions for --scores of the card's programs
for p in none 256 512; do $r python3 - rel/$p.points rel/$p.scores <<'P'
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
P
done; ls -la rel; echo PREP-DONE
