#!/bin/bash
# Speed of a tune's games by their number and table size, counting unfinished searches. As gamemem.sh, about 10 minutes.
cd "$(dirname "$0")/.."; O=gamemem2.txt; mkdir -p bin
until [ -e GO_MEM2 ]; do sleep 5; done
trap '[ -n "$AFTER" ] && touch "$AFTER"' EXIT
exec 9> "$LOCKS/card.lock"; flock 9
[ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 5; done
say() { echo "$*" | tee -a $O; }
say "# $(cat COMMIT 2>/dev/null), $(date -u +%FT%TZ)"
B="-arch=sm_61 -w -std=c++17 -O3 -DNETW=0 --fmad=false -DRG_TUNE -DRG_MATCH -DNF_GENERAL"
build() { local out=$1; shift; (ulimit -v 6000000; timeout 400 $RUN ${NVCC:-nvcc} $B "$@" cuda/rdsearch.cu -o bin/$out >> build.err 2>&1); [ -x bin/$out ] || { say "BUILD FAILED $out"; exit 1; }; }
build full2 -DRG_FULL -DRG_GAP=2
build small1 -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=2048 -DRG_SHARE
build mid1 -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=8192 -DRG_SHARE
time_() { rm -f sp.log; local v=$($RUN timeout 42 bin/$1 --net $NET --starts $STARTS --lanes $3 --budget $4 --tune log=sp.log,iterations=1500,pairs=8,skip=0,every=8 --a "$2 keep=7 nodes=25000" 2>&1 | grep "^exact" | tail -1)
  say "speed $1 games=$3 budget=$4 $2: ${v:-failed}"; }
F="tt=14 cont=-1 corr=14 eval=14"; S="tt=0 tt8=2048 cont=14 corr=12 eval=13"; M="tt=0 tt8=8192 cont=14 corr=12 eval=14"
time_ full2 "$F" 2112 2
for l in 2048 4096 6016 8192 11680; do time_ small1 "$S" $l 6; done
time_ small1 "$S" 11680 12
time_ mid1 "$M" 4096 6; time_ mid1 "$M" 5600 6
time_ full2 "$F" 2112 2
say "end $(date -u +%T)"
