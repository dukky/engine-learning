#!/bin/bash
# Follows cuda/cheap.sh: its winner, NF_CHEAP=5 (only what the net has, and packed accumulators), for training games and a tune. At most 10
# minutes from getting the card. GO_CHEAP2 starts it; environment as cheap.sh. cuda/prebuild.sh cuda/cheap2.sh compiles beforehand.
# FIXED BEFOREHAND: exactness first, a program that fails is not timed. Six settings at 5,000 nodes a move once each (12 s after 10 s); the best
# is then timed three times in turn (16 s after 16 s) against today's program at its best setting: that is the result. Whole games throughout.
cd "$(dirname "$0")/.."; O=cheap2.txt; mkdir -p bin
until [ -e GO_CHEAP2 ]; do sleep 2; done
trap '[ -n "$AFTER" ] && touch "$AFTER"' EXIT
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 1; done
exec 9> "$LOCKS/card.lock"; flock 9
[ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 5; done
END=$(($(date +%s) + ${LIMIT:-600}))
left() { echo $((END - $(date +%s))); }
say() { echo "$*" | tee -a $O; }
run() { local s=$1 l=$(left); shift; [ $s -gt $l ] && s=$l; [ $s -lt 5 ] && return 1; timeout -k 5 $s $RUN "$@"; }
say "# $(cat COMMIT 2>/dev/null), $(date -u +%FT%TZ), $(nvidia-smi --query-gpu=power.limit,memory.free --format=csv,noheader)"
B="-arch=sm_61 -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL"
build() { local out=$1; shift; [ -x bin/$out ] || (ulimit -v 6000000; run 300 ${NVCC:-nvcc} $B "$@" cuda/rdsearch.cu -o bin/$out >> build.err 2>&1); [ -x bin/$out ] || say "BUILD FAILED $out"; }
X="-DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096"
build s0 -DRG_SMALL
build s5 -DRG_SMALL -DNF_CHEAP=5
build t5 $X -DRG_MATCH -DRG_SHARE -DRG_TUNE -DNF_CHEAP=5
T="tt=0 tt8=4096 cont=14 corr=12 keep=7"; S="tt=9 cont=0 corr=10 keep=7"
declare -A bad
ref() { local l=$(run 40 bin/$1 --net $NET --ref ref/$2.ref --lanes 1000 --budget 2 --a "$3" 2>&1 | grep -v "^bytes\|^card\|^hash" | tail -1); say "exact $1 $2 $3: $l"; [[ "$l" == IDENTICAL*" 0 overflows" ]] && [ "$(echo $l | cut -d' ' -f2)" = "$(echo $l | cut -d' ' -f4)" ] || bad[$1]=1; }
ref s5 h5k "$S eval=11"; ref s5 h5k "$S eval=14"; ref t5 g5k "$T eval=16"; ref t5 g2k "$T eval=13"
# whole LABEL PROGRAM NODES EVAL GAMES PASSES WARM COUNTED PLAYER
whole() { [ -n "${bad[$2]}" ] && { say "left out, not exact: $2"; return; }
  run $(($7 + $8 + 25)) bin/$2 --net $NET --starts $RSTARTS --resume $RESUME --lanes $5 --budget $6 --warm $7 --seconds $(($7 + $8)) --a "$9 eval=$4 nodes=$3" > run2.log 2>&1
  local x=$(sed -n 's/^RESULT.*mnps=\([0-9.]*\).*evals_node=\([0-9.]*\) fill=.*overflows=\([0-9]*\).*/\1 M nodes\/s, \2 evaluations a node, \3 overflows/p' run2.log)
  say "$1 $2 nodes $3 eval $4 games $5 passes $6 : ${x:-FAILED $(tail -1 run2.log)}, $(sed -n 's/^card memory: \([0-9]*\) MB of.*in place$/\1/p' run2.log) MB of the card left"; }
for p in 2 1; do for e in "13 30016" "14 27520" "15 20000"; do whole screen s5 5000 $e $p 10 12 "$S"; done; done
set -- $(grep "^screen s5 .* M nodes/s" $O | awk '{print $12, $6, $8, $10}' | sort -rn | head -1); shift; [ $# = 3 ] || set -- 14 27520 2
say "best setting: eval=$1, $2 games, $3 passes"
for i in 1 2 3; do whole result s0 5000 11 30016 1 16 16 "$S"; whole result s5 5000 $1 $2 $3 16 16 "$S"; done
whole thousand s5 1000 $1 $2 $3 8 12 "$S"
whole tune t5 25000 16 5504 2 6 20 "$T"; whole tune t5 50000 16 5504 2 6 20 "$T"
rm -f run2.log; say "end $(date -u +%T), $(left) s left"
