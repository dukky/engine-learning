#!/bin/bash
# The complete new setup of a tune, run as one for the first time: 444 KB a player, two players sharing an evaluation cache, constants a game,
# node rules, 2 passes. Exactness, then speed by the cache's size and the number of games; the best of them again. At most 20 minutes.
#   touch GO_SETUP starts it. Environment as gamemem.sh; STOP_AT: UTC time by which it ends. The program comes from cuda/prebuild.sh.
# A speed line counts the searches under way, 14 s to 42 s after the start, from balanced openings.
cd "$(dirname "$0")/.."; O=setup.txt; mkdir -p bin
until [ -e GO_SETUP ]; do sleep 5; done
trap '[ -n "$AFTER" ] && touch "$AFTER"' EXIT
exec 9> "$LOCKS/card.lock"; flock 9
[ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 5; done
END=$(($(date +%s) + ${LIMIT:-1200}))
[ -n "$STOP_AT" ] && s=$(date -u -d "$STOP_AT" +%s) && [ $END -gt $s ] && END=$s
left() { echo $((END - $(date +%s))); }
say() { echo "$*" | tee -a $O; }
run() { local s=$1 l=$(left); shift; [ $s -gt $l ] && s=$l; [ $s -lt 5 ] && return 1; timeout -k 5 $s $RUN "$@"; }
say "# $(cat COMMIT 2>/dev/null), $(date -u +%FT%TZ)"
B="-arch=sm_61 -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL"
build() { local out=$1; shift; [ -x bin/$out ] || (ulimit -v 6000000; run 300 ${NVCC:-nvcc} $B "$@" cuda/rdsearch.cu -o bin/$out >> build.err 2>&1); [ -x bin/$out ] || { say "BUILD FAILED $out"; exit 1; }; }
build tune -DRG_TUNE -DRG_MATCH -DRG_SHARE -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096
T="tt=0 tt8=4096 cont=14 corr=12 keep=7"
ref() { local l=$(run 90 bin/tune --net $NET --ref card/$1.ref --lanes $2 --budget 2 --a "$T eval=15 $3" 2>&1 | grep -v "^bytes\|^card" | tail -1); say "exact $1 $3: $l"; set -- $l; [[ "$l" == IDENTICAL*" 0 overflows" ]] && [ "$2" = "$4" ] || { say "NOT EXACT: nothing more is run"; exit 1; }; }
R5="soft=3575 rule=1"; R25="soft=25250 rule=1"; R50="soft=50500 rule=1"
ref h5k 2000; ref h25k 300; ref h50k 100; ref n5k 2000 "$R5"; ref n25k 300 "$R25"
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
fits() { local each=$(run 60 bin/tune --net $NET --starts $STARTS --lanes 32 --games 1 --a "$T eval=$1 nodes=100" 2>&1 | sed -n 's/^bytes a lane: \([0-9]*\).*/\1/p'); echo $(((free - 700) * 1048576 / ${each:-9999999} / 32 * 32)); }
best=0; bestat=""
# time_ GAMES EVAL NODES [rules]: fewer games if they do not fit
time_() {
  local f=$(fits $2) l=$1; [ $l -gt $f ] && l=$f
  rm -f sp.log; local v=$(run 100 bin/tune --net $NET --starts $STARTS --lanes $l --budget 2 --tune log=sp.log,iterations=1500,pairs=8,skip=0,every=14,seconds=42 --a "$T eval=$2 nodes=$3 $4" 2>&1 | grep "^exact\|out of" | tail -1)
  say "speed games=$l eval=$2 nodes=$3 $4: ${v:-failed}"
  local n=$(echo "$v" | awk '{print $2 + 0}')
  [ -z "$4" ] && [ $3 = 25000 ] && awk "BEGIN {exit !($n > $best)}" && { best=$n; bestat="$l $2"; }
}
time_ 6016 13 25000                                                  # as in why.sh
time_ 4096 15 25000; time_ 6016 15 25000; time_ 8192 15 25000
time_ 4096 16 25000; time_ 6016 16 25000; time_ 4096 17 25000
say "best so far at 25,000: $best with games and cache $bestat; again, then at 50,000 and with the rules (hard limits 3.5 times the nodes)"
set -- $bestat
time_ $1 $2 25000; time_ $1 $2 87500 "$R25"; time_ $1 $2 50000; time_ $1 $2 175000 "$R50"; time_ $1 $2 25000
# games for the engine to repeat, both sides with the rules (port/tunereplay.cpp)
run 90 bin/tune --net $NET --starts $STARTS --lanes 256 --budget 2 --tune log=sp2.log,iterations=16,pairs=8,skip=0,dump=setup.dump,dumped=200 --a "$T eval=15 nodes=7000 soft=1430 rule=1" > /dev/null 2>&1
say "games written: $(ls -la setup.dump 2>/dev/null | awk '{print $5}') bytes; end $(date -u +%T), $(left) s left"
