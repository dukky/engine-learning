#!/bin/bash
# The engine repeats the first 24 whole games of every match of limits.sh (CPU only). REPLAY: library of gamemem/ (RD_BRIDGE)
cd "$(dirname "$0")/.."; . cuda/limits.conf; O=$OUT/limits-replay.txt; M=tt8=32768,ways=8,cont=16384,corr=12; export RD_BRIDGE=$REPLAY
c5=$M,soft=$C5,tm=7 b5=$M,soft=$B5 c25=$M,soft=$C25,tm=7 b25=$M,soft=$B25
while read -r n x; do echo "the engine repeats $n: $($RUN bin/tunereplay $OUT/limits.dump.$n 24 $x | tail -1)" | tee -a $O; done <<L
ba5 $b5 17500 $M 5000
cb5 $c5 17500 $b5 17500
dc5 $M ${D5#c} $c5 17500
ba25 $b25 87500 $M 25000
cb25 $c25 87500 $b25 87500
dc25 $M ${D25#c} $c25 87500
level5 $M,soft=2500,tm=7 8750 $M 5000
size $M 1000000:10000 $M 1000000:10000
L
