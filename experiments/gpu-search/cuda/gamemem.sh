#!/bin/bash
# Smaller tables for a tune's games: exactness, then speed against the full tables. About 20 minutes on the card.
#   touch GO_MEM starts it; it holds card.lock throughout and creates $AFTER at the end, whatever happens.
# Environment: LOCKS (folder of card.lock), NETLOCK (the trainer's lock), READY (file) and READY_LINE (a line in it) to wait
# for, AFTER (file to create), NET (net:layout), STARTS (openings), OLD (the present tune program), NVCC, RUN (prefix that limits the CPU).
cd "$(dirname "$0")/.."; O=gamemem.txt; mkdir -p bin
until [ -e GO_MEM ]; do sleep 5; done
trap '[ -n "$AFTER" ] && touch "$AFTER"' EXIT
[ -n "$READY" ] && until grep -q "$READY_LINE" "$READY" 2>/dev/null; do sleep 5; done
exec 9> "$LOCKS/card.lock"; flock 9
[ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 5; done
say() { echo "$*" | tee -a $O; }
say "# $(cat COMMIT 2>/dev/null), $(date -u +%FT%TZ)"
B="-arch=sm_61 -w -std=c++17 -O3 -DNETW=0 --fmad=false -DRG_TUNE -DRG_MATCH -DNF_GENERAL"
build() { local out=$1; shift; [ -x bin/$out ] || (ulimit -v 6000000; timeout 400 $RUN ${NVCC:-nvcc} $B "$@" cuda/rdsearch.cu -o bin/$out >> build.err 2>&1); [ -x bin/$out ] || { say "BUILD FAILED $out"; return 1; }; }
build mem1 -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=2048 -DRG_SHARE || exit 1
build mem2 -DRG_FIX_TT=0 -DRG_FIX_CONT=12 -DRG_FIX_CORR=10 -DRG_FIX_TT8=1024 -DRG_SHARE
T1="tt=0 tt8=2048 cont=14 corr=12"; T2="tt=0 tt8=1024 cont=12 corr=10"
ref() { local l=$($RUN timeout 90 bin/$1 --net $NET --ref card/$2.ref --lanes $4 --budget 6 --a "$3 eval=13" 2>&1 | tail -1); say "exact $1 $2: $l"; [[ "$l" == IDENTICAL*" 0 overflows" ]]; }
ref mem1 s5k "$T1" 2000 && ref mem1 s25k "$T1" 300 && ref mem1 s50k "$T1" 100 || { say "NOT EXACT, no timing"; exit 1; }
[ -x bin/mem2 ] && ref mem2 q5k "$T2" 1500
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
# time PROGRAM TABLES EVAL BUDGET GAMES(0: what fits) NODES
time_() { local p=$1 t=$2 e=$3 b=$4 l=$5 n=$6
  if [ $l = 0 ]; then local each=$(timeout 60 $RUN $p --net $NET --starts $STARTS --lanes 32 --games 1 --a "$t keep=7 eval=$e nodes=100" 2>&1 | sed -n 's/^bytes a lane: \([0-9]*\).*/\1/p'); l=$(((free - 900) * 1048576 / each / 32 * 32)); fi
  rm -f sp.log; local v=$($RUN timeout 75 $p --net $NET --starts $STARTS --lanes $l --budget $b --tune log=sp.log,iterations=2200,pairs=8,skip=0 --a "$t keep=7 eval=$e nodes=$n" 2>&1 | grep "nodes/s" | tail -1)
  say "speed $(basename $p) eval=$e budget=$b games=$l nodes=$n: ${v:-failed}"; }
time_ $OLD "tt=14 cont=-1 corr=14" 14 2 2112 25000
for e in 12 13 14; do time_ bin/mem1 "$T1" $e 6 0 25000; done
time_ bin/mem1 "$T1" 13 10 0 25000
time_ bin/mem1 "$T1" 13 6 0 50000
time_ bin/mem1 "$T1" 13 6 6016 25000
[ -x bin/mem2 ] && time_ bin/mem2 "$T2" 12 6 0 25000
time_ $OLD "tt=14 cont=-1 corr=14" 14 2 2112 25000
# whole games for the engine to repeat (port/tunereplay.cpp)
rm -f sp.log; $RUN timeout 150 bin/mem1 --net $NET --starts $STARTS --lanes 256 --budget 4 --tune log=sp.log,iterations=16,pairs=8,skip=0,dump=gamemem.dump,dumped=200 --a "$T1 keep=7 eval=13 nodes=2000" > /dev/null 2>&1
say "games written: $(ls -la gamemem.dump 2>/dev/null | awk '{print $5}') bytes; end $(date -u +%T)"
