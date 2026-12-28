#!/bin/bash
# One turn on the card, under 20 minutes: what relation inputs cost (THREATS.md). Programs of relcost-build.sh, files of relcost-prep.sh. First exactness, with the mask off and on; then a split for each; then speeds, two rounds in turn.
cd "$(dirname "$0")/.."; export PATH=$HOME/cuda-12.8/bin:/usr/lib/wsl/lib:$PATH; begin=$SECONDS LIMIT=${LIMIT:-1170}; V=$HOME/agent-runs/gpu-v11/el/experiments/gpu-search; O=relcost.txt
F=$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue; N=$F:a+skip; S=$HOME/agent-runs/gpu-search-speed/day2/starts40k.bin; K="tt=0 tt8=4096 cont=14 corr=12 keep=7"; r="nice -n 5 taskset -c 8,9"
say() { echo "$*" | tee -a $O; }; rows() { export REL_ROWS=rel/$1.rel REL_MASK=$2; }
say "== $(date -u +%FT%TZ) $(nvidia-smi --query-gpu=power.limit,power.draw --format=csv,noheader)"
search() { timeout -k 3 90 $r bin/$1 --net $N --ref $V/refs/ksets.ref --lanes 2000 --parts 13:5 --a "$K eval=13" 2>&1 | grep -E "^IDENTICAL|CUDA|rror" | tail -1; }
scores() { timeout -k 3 60 $r bin/$1 --net $N --scores rel/$2.scores 2>&1 | grep -E "^SCORES|CUDA|rror" | tail -1; }
good=1
for m in 0 1 256 512; do rows $m 0; a=$(scores r$m none); b=$(search r$m); say "r$m, mask 0: $a | $b"; [[ $a == "SCORES 2009 of 2009 "* && $b == "IDENTICAL 1000 of 1000 "* ]] || good=0; done
for m in 256 512; do rows $m 1; a=$(scores r$m $m); b=$(search r$m); say "r$m, rows let through: against the net with them $a | today's searches $b"; [[ $a == "SCORES 2009 of 2009 "* && $b != "IDENTICAL 1000 of"* && $b == IDENTICAL* ]] || good=0; done
rows 1 1; b=$(search r1); say "r1, row numbers let through: today's searches $b"; [[ $b == IDENTICAL* && $b != "IDENTICAL 1000 of"* ]] || good=0
[ $good = 1 ] || { say "NOT AS IT SHOULD BE: no speeds"; exit 1; }
speed() {  # PROGRAM SPLIT SECONDS -> "M-nodes split"
  rows ${1#r} 0; rm -f tn.log; nvidia-smi --query-gpu=power.draw,clocks.sm --format=csv,noheader,nounits -l 1 > watts.txt 2>/dev/null & local k=$!
  timeout 100 $r bin/$1 --net $N --starts $S --lanes 6144 --parts $2 --slice 25000 --a "$K eval=15 nodes=25000" --tune log=tn.log,iterations=3000,pairs=8,skip=0,every=$(($3 / 2)),seconds=$3 > run.log 2>&1
  kill $k; wait $k 2>/dev/null
  local x=$(sed -n 's/^exact \([0-9.]*\) M nodes.*/\1/p' run.log | tail -1) s=$(sed -n 's/^SPLIT net \([0-9]*\), moves \([0-9]*\),.*/\1:\2/p' run.log | tail -1)
  echo "$(date -u +%T) $1 $2 -> $s: $(grep '^exact' run.log | tail -1 | cut -c1-110) $(tail -n +$(($3 / 2)) watts.txt | awk -F, '{a += $1; b += $2; n++} END {if (n) printf "%.0f W %.0f MHz", a / n, b / n}')" >> $O; echo "${x:-0} ${s:-$2}"; }
declare -A best at; best[r0]=0 at[r0]=13:5
for t in "r1 auto" "r256 auto" "r512 auto" "r1 14:5" "r256 15:5" "r512 16:4" "r512 15:5"; do set -- $t; [ $((SECONDS - begin)) -lt $((LIMIT - 8 * 66 - 45)) ] || { say "no time to look at $t"; continue; }
  [ "$2" != auto ] && [ "${at[$1]}" = "$2" ] && continue
  x=$(speed $1 $2 40); set -- $1 $x; awk -v a=$2 -v b=${best[$1]:-0} 'BEGIN {exit !(a > b)}' && { best[$1]=$2; at[$1]=$3; }; done
say "splits: r0 ${at[r0]}, r1 ${at[r1]}, r256 ${at[r256]}, r512 ${at[r512]}"
for i in 1 2; do say "round $i"; for m in 0 1 256 512; do [ $((SECONDS - begin)) -lt $((LIMIT - 66)) ] && speed r$m ${at[r$m]} 60 > /dev/null; done; done
say "== end after $((SECONDS - begin)) s"; cat $O
