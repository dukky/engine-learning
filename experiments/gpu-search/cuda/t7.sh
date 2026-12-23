#!/bin/bash
# Checks and timings of the newest build, one hold of the lock for all so that they compare
cd "$(dirname "$0")/.."
export PATH=$PATH:/usr/lib/wsl/lib
T() { # program, player, lanes, budget
  timeout 60 bin/$1 --net bin/rustduck.nnue --starts bin/desk/starts.bin --nodes ${N:-1000} --lanes $3 --budget $4 --seconds 9 --a "$2" | grep RESULT |
    sed -E "s/RESULT lanes=([0-9]*).*mnps=([0-9.]*).*evals_node=([0-9.]*).*overflows=([0-9]*).*/\2 M nodes\/s  lanes \1 evals \3 overflows \4  $1 $2 budget $4/"; }
exec 9> card.lock
flock 9
date -u
for r in rslong:1500 rs1k:2048 rs5k:512 rsfull:128; do bin/$1 --net bin/rustduck.nnue --ref bin/desk/${r%:*}.ref --lanes ${r#*:} | grep -E "IDENT|DIFF"; done
shift 0
new=$1; old=$2
for i in 1 2; do T $old "keep=7" 24000 14; T $new "keep=7" 24000 14; done
for l in 16384 30000; do T $new "keep=7" $l 14; done
for o in lazy=150 lazy=80 see=1 qcap=4 qcap=2 "singular=0 probcut=0"; do T $new "keep=7 $o" 24000 14; done
T $new "tt=8 cont=0 corr=0 counter=0 capture=0 threat=0 keep=7" 24000 14
T $new "tt=8 cont=0 corr=0 counter=0 capture=0 threat=0 keep=7" 48000 14
echo TDONE
