#!/bin/bash
# cuda/v11exact.sh PROGRAM REF KIND [ARGS]: one line of exactness on the CPU stand-in. KIND: k 444 KB, s the small player, f full tables. Net: NET
cd "$(dirname "$0")/.."; p=$1 r=$2 k=$3; shift 3
case $k in k) t="tt=0 tt8=4096 cont=14 corr=12 keep=7 eval=13";; s) t="tt=9 cont=0 corr=10 keep=7 eval=13";; f) t="tt=14 cont=-1 corr=14 keep=7 eval=13";; esac
s=$SECONDS; l=$(bin/$p --net ${NET:-$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue}:a+skip --ref ${REF:-refs/$r.ref} --lanes ${LANES:-64} --slots ${SLOTS:-8} --slice ${SLICE:-20} --parts 2:1 --a "$t" "$@" 2>&1 | grep -E "IDENTICAL|DIFF|want|rror" | tail -${N:-1}); echo "$p $r: ${l:-NO ANSWER} ($((SECONDS - s)) s)" | tee -a exact.txt
