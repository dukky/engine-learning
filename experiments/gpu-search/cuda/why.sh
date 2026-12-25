#!/bin/bash
# What limits the speed at 25,000 nodes a move: the same 6,016 games in programs that differ in one thing each. About 15 minutes, at most 20.
#   touch GO_WHY starts it. Environment as gamemem.sh; WAIT_PID: a process that must have ended before; STOP_AT: UTC time by which it ends.
# a line: M nodes/s with searches under way, evaluations a node, watts and MHz; "kernels" lines are from a second run that waits for
# every kernel, so its speed does not count, only the split of the time.
cd "$(dirname "$0")/.."; O=why.txt; mkdir -p bin
until [ -e GO_WHY ]; do sleep 5; done
trap '[ -n "$AFTER" ] && touch "$AFTER"' EXIT
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 2; done
exec 9> "$LOCKS/card.lock"; flock 9
[ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 5; done
END=$(($(date +%s) + ${LIMIT:-1200}))
[ -n "$STOP_AT" ] && s=$(date -u -d "$STOP_AT" +%s) && [ $END -gt $s ] && END=$s
left() { echo $((END - $(date +%s))); }
say() { echo "$*" | tee -a $O; }
run() { local s=$1 l=$(left); shift; [ $s -gt $l ] && s=$l; [ $s -lt 5 ] && return 1; timeout -k 5 $s $RUN "$@"; }
say "# $(cat COMMIT 2>/dev/null), $(date -u +%FT%TZ)"
B="-arch=sm_61 -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL"
build() { local out=$1; shift; [ -x bin/$out ] || (ulimit -v 6000000; run 300 ${NVCC:-nvcc} $B "$@" cuda/rdsearch.cu -o bin/$out >> build.err 2>&1); [ -x bin/$out ] || say "BUILD FAILED $out"; }
X="-DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12"
build small -DRG_SMALL; build plain $X -DRG_FIX_TT8=4096; build match $X -DRG_FIX_TT8=4096 -DRG_MATCH -DRG_SHARE; build tune $X -DRG_FIX_TT8=4096 -DRG_MATCH -DRG_SHARE -DRG_TUNE
build tiny $X -DRG_FIX_TT8=256; build large $X -DRG_FIX_TT8=16384
W() { echo "tt=0 tt8=$1 cont=14 corr=12 keep=7 eval=$2"; }
L=6016
# one NAME PROGRAM TABLES NODES [profile]
one() {
  [ -x bin/$2 ] || return
  nvidia-smi --query-gpu=power.draw,clocks.sm,memory.used --format=csv,noheader,nounits -l 2 > watts.txt 2>/dev/null & local w=$!
  run 75 bin/$2 --net $NET --starts $STARTS --lanes $L --budget 2 --seconds 30 ${5:+--profile 1} --a "$3 nodes=$4" > run.log 2>&1
  kill $w; wait $w 2>/dev/null
  local p=$(awk -F, 'NR > 6 {a += $1; b += $2; if ($3 > c) c = $3; n++} END {printf "%.0f W, %.0f MHz, %d MB", n ? a / n : 0, n ? b / n : 0, c}' watts.txt)
  if [ -n "$5" ]; then say "$1 nodes=$4 kernels: $(grep "^kernel" run.log)"; else say "$1 nodes=$4: $(sed -n 's/^RESULT.*mnps=\([0-9.]*\).*evals_node=\([0-9.]*\) fill=\([0-9.]*\).*/\1 M nodes\/s, \2 evaluations a node, \3 of the games in each net batch/p' run.log), $p"; fi
}
S="tt=9 cont=0 corr=10 keep=7 eval=11"
one "small tables" small "$S" 1000; one "small tables" small "$S" 25000            # deeper searches alone
one "444 KB tables" plain "$(W 4096 13)" 25000                                      # and larger tables
one "with two players" match "$(W 4096 13)" 25000; one "with constants a game" tune "$(W 4096 13)" 25000   # and what a tune adds
one "hash 16 KB" tiny "$(W 256 13)" 25000; one "hash 1 MB" large "$(W 16384 13)" 25000   # places spread over 1.5 to 8 GB
one "evaluation cache 16 KB" plain "$(W 4096 11)" 25000; one "evaluation cache 256 KB" plain "$(W 4096 15)" 25000
one "small tables" small "$S" 1000 p; one "small tables" small "$S" 25000 p; one "444 KB tables" plain "$(W 4096 13)" 25000 p; one "with constants a game" tune "$(W 4096 13)" 25000 p
one "444 KB tables" plain "$(W 4096 13)" 25000                                      # again, for the noise
rm -f run.log watts.txt; say "end $(date -u +%T), $(left) s left"
