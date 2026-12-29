#!/bin/bash
# stand.sh PROGRAM REF PLAYER [ARGS]: one line of exactness of the staged program on the CPU stand-in. PLAYER: s small, k 444 KB
cd "$(dirname "$0")"; p=$1 r=$2; shift 2; case $1 in k) t="tt=0 tt8=4096 cont=14 corr=12";; s) t="tt=9 cont=0 corr=10";; esac; shift
s=$SECONDS; l=$(bin/$p --net ${NET:-$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue}:${LAYOUT:-a}+skip --ref ${REFS:-refs}/$r.ref --lanes ${LANES:-64} --slots ${SLOTS:-8} --slice ${SLICE:-20} --parts 2:1 --a "$t keep=7 eval=13" "$@" 2>&1 | tee out/stand-$p-$r.log | grep -E "IDENTICAL|DIFF|want|rror" | tail -${LINES_:-1}); echo "$p $r: ${l:-NO ANSWER} ($((SECONDS - s)) s)" | tee -a out/exact.txt
