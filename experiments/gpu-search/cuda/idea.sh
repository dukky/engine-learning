#!/bin/bash
# Speeds of variants in turn, after an exactness check each: cuda/idea.sh NODES EVAL GAMES k|s ROUNDS PROGRAM...   (inside turn.sh). The first program is the one to beat.
cd "$(dirname "$0")/.."; export PATH=$HOME/cuda-12.8/bin:/usr/lib/wsl/lib:$PATH; N=${NET:-$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue}:a+skip; . cuda/sp.sh
n=$1 e=$2 g=$3 k=$4 r=$5; shift 5; [ $k = k ] && P="tt=0 tt8=4096 cont=14 corr=12 keep=7" || P="tt=9 cont=0 corr=10 keep=7"; ok=""
for b in $*; do l=$(timeout 60 nice taskset -c 8,9 bin/$b --net $N --ref refs/${k}25k.ref --lanes 2000 --parts 13:5 --a "$P eval=13" 2>&1 | grep -E "^IDENT|CUDA|rror" | tail -1); echo "$b: $l"; [[ "$l" == "IDENTICAL 2000 of 2000"* ]] && ok="$ok $b"; done
for i in $(seq $r); do for b in $ok; do sp bin/$b $n $e $g 13 9 "$P" --parts ${PARTS:-13:5}; done; done
