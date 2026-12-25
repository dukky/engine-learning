#!/bin/bash
# Self-play speed by nodes a move, number of games and table size (one player a game, as for training games). At most 30 minutes.
# Speeds are from balanced openings; whole games were about 7% slower in earlier runs. Searches under way are counted.
#   touch GO_BUDGETS starts it. Environment as gamemem.sh; WAIT_PID: a process that must have ended before (may be missing);
# STOP_AT: UTC time by which the card is free again.
cd "$(dirname "$0")/.."; O=budgets.txt; mkdir -p bin
until [ -e GO_BUDGETS ]; do sleep 5; done
trap '[ -n "$AFTER" ] && touch "$AFTER"' EXIT
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 2; done
exec 9> "$LOCKS/card.lock"; flock 9
[ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 5; done
END=$(($(date +%s) + ${LIMIT:-1800}))
[ -n "$STOP_AT" ] && s=$(date -u -d "$STOP_AT" +%s) && [ $END -gt $s ] && END=$s  # never past this time
left() { echo $((END - $(date +%s))); }
say() { echo "$*" | tee -a $O; }
run() { local s=$1 l=$(left); shift; [ $s -gt $l ] && s=$l; [ $s -lt 5 ] && return 1; timeout -k 5 $s $RUN "$@"; }
say "# $(cat COMMIT 2>/dev/null), $(date -u +%FT%TZ)"; say "host memory, MB: $(free -m | awk 'NR == 2 {print $2 " in all, " $7 " available"}')"
B="-arch=sm_61 -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL"
build() { local out=$1; shift; [ -x bin/$out ] || (ulimit -v 6000000; run 300 ${NVCC:-nvcc} $B "$@" cuda/rdsearch.cu -o bin/$out >> build.err 2>&1); [ -x bin/$out ] || { say "BUILD FAILED $out"; exit 1; }; }
build small -DRG_SMALL
build least -DRG_FIX_TT=0 -DRG_FIX_CONT=0 -DRG_FIX_CORR=9 -DRG_FIX_COUNTER=0 -DRG_FIX_THREAT=0 -DRG_FIX_TT8=256
build mid -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=8192
build full -DRG_FULL
S="tt=9 cont=0 corr=10 keep=7 eval=11"; E="tt=0 tt8=256 cont=0 corr=9 counter=0 threat=0 keep=7 eval=11"
M="tt=0 tt8=8192 cont=14 corr=12 keep=7 eval=13"; F="tt=14 cont=-1 corr=14 keep=7 eval=13"
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
# time_ PROGRAM TABLES NODES SECONDS GAMES (0: what fits)
time_() { local l=$5 r
  if [ $l = 0 ]; then local each=$(run 60 bin/$1 --net $NET --starts $STARTS --lanes 32 --games 1 --a "$2 nodes=100" 2>&1 | sed -n 's/^bytes a lane: \([0-9]*\).*/\1/p'); l=$(((free - 900) * 1048576 / ${each:-9999999} / 32 * 32)); fi
  r=$(run $(($4 + 60)) bin/$1 --net $NET --starts $STARTS --lanes $l --budget 2 --seconds $4 --a "$2 nodes=$3" 2>&1 | grep "^RESULT"); say "$1 nodes=$3: ${r:-failed, $l games}"; }
time_ mid "$M" 25000 60 0; time_ mid "$M" 50000 60 0; time_ full "$F" 25000 60 0; time_ full "$F" 50000 60 0; time_ mid "$M" 5000 40 0
for n in 1000 5000; do for l in 12000 24000 0; do time_ small "$S" $n 40 $l; done; for l in 24000 40000 0; do time_ least "$E" $n 40 $l; done; done
say "end $(date -u +%T), $(left) s left"
