#!/bin/bash
# The programs' searches on the CPU stand-in, threads apart, before the turn: relcost-stand.sh "PROGRAM ROWS MASK" ...
cd "$(dirname "$0")/.."; V=$HOME/agent-runs/gpu-v11/el/experiments/gpu-search; N=$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue; r="nice -n 19 taskset -c ${CORE:-3}"
for t in "$@"; do set -- $t; s=$SECONDS
echo "$1 mask $3 ${REF:-ksets}: $(REL_ROWS=rel/$2.rel REL_MASK=$3 $r bin/$1 --net $N:a+skip --ref $V/refs/${REF:-ksets}.ref --lanes 64 --slots 8 --slice 20 --parts 2:1 --a "tt=0 tt8=4096 cont=14 corr=12 keep=7 eval=13" 2>&1 | grep -E "IDENTICAL|rror" | tail -1) ($((SECONDS - s)) s)"; done; echo STAND-DONE
