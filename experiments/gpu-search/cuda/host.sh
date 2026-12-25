#!/bin/bash
# A tune's games with the hash table in the host's memory (RG_HOST) against the same player with it on the card (700 KB): exactness, what fits,
# speed at 25,000 and 50,000 nodes a move with the searches under way counted. At most 25 minutes from getting the card.
#   touch GO_HOST starts it. Environment as gamemem.sh; WAIT_PID: a process that must have ended before; STOP_AT: UTC time by which it ends.
cd "$(dirname "$0")/.."; O=host.txt; mkdir -p bin
until [ -e GO_HOST ]; do sleep 5; done
trap '[ -n "$AFTER" ] && touch "$AFTER"' EXIT
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 2; done
exec 9> "$LOCKS/card.lock"; flock 9
[ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 5; done
END=$(($(date +%s) + ${LIMIT:-1500}))
[ -n "$STOP_AT" ] && s=$(date -u -d "$STOP_AT" +%s) && [ $END -gt $s ] && END=$s
left() { echo $((END - $(date +%s))); }
say() { echo "$*" | tee -a $O; }
run() { local s=$1 l=$(left); shift; [ $s -gt $l ] && s=$l; [ $s -lt 5 ] && return 1; timeout -k 5 $s $RUN "$@"; }
say "# $(cat COMMIT 2>/dev/null), $(date -u +%FT%TZ)"
B="-arch=sm_61 -w -std=c++17 -O3 -DNETW=0 --fmad=false -DRG_TUNE -DRG_MATCH -DNF_GENERAL -DRG_SHARE -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12"
build() { local out=$1; shift; rm -f bin/$out; (ulimit -v 6000000; run 300 ${NVCC:-nvcc} $B "$@" cuda/rdsearch.cu -o bin/$out >> build.err 2>&1); [ -x bin/$out ] || { say "BUILD FAILED $out"; exit 1; }; }
build mid -DRG_FIX_TT8=8192
for t in 8192 4096; do build host$t -DRG_FIX_TT8=$t -DRG_HOST; done
T() { echo "tt=0 tt8=$1 cont=14 corr=12 keep=7 eval=13"; }
ok=1
ref() { local l=$(run 90 bin/host8192 --net $NET --ref card/$1.ref --lanes $2 --budget 6 --a "$(T 8192) $3" 2>&1 | grep -v "^bytes\|^card" | tail -1); say "exact $1: $l"; set -- $l; [[ "$l" == IDENTICAL*" 0 overflows" ]] && [ "$2" = "$4" ] || ok=0; }
ref off5k 1000; ref on25k 200 "soft=25250 rule=1"
[ $ok = 1 ] || { say "NOT EXACT: nothing more is run"; exit 1; }
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); host=$(free -m | awk 'NR == 2 {print $7}')
fits() { local each=$(run 60 bin/$1 --net $NET --starts $STARTS --lanes 32 --games 1 --a "$(T $2) nodes=100" 2>&1 | sed -n 's/^bytes a lane: \([0-9]*\).*/\1/p'); echo $(((free - 900) * 1048576 / ${each:-9999999} / 32 * 32)); }
LM=$(fits mid 8192); LC=$(fits host8192 8192)
# the host must keep 6 GB for others; a table of t sets takes 64 bytes a set, two players a game
room() { local l=$(((host - 6000) * 1048576 / (128 * $1) / 32 * 32)); [ $l -gt $LC ] && l=$LC; [ $l -lt 0 ] && l=0; echo $l; }
L8=$(room 8192); L4=$(room 4096)
say "host memory available $host MB. Games: 700 KB on the card $LM; the card alone would hold $LC with the table in the host, host memory allows $L8 at 65,536 entries a player and $L4 at 32,768"
# time_ PROGRAM SETS GAMES NODES SECONDS
time_() { [ $3 -lt 1000 ] && { say "speed $1 games=$3: left out, no room"; return; }; rm -f sp.log; local v=$(run $(($5 + 60)) bin/$1 --net $NET --starts $STARTS --lanes $3 --budget ${6:-6} --tune log=sp.log,iterations=2400,pairs=8,skip=0,every=$(($5 / 3)),seconds=$5 --a "$(T $2) nodes=$4" 2>&1 | grep "^exact\|out of\|rror" | tail -1); say "speed $1 games=$3 nodes=$4: ${v:-failed}"; }
same=$LM; [ $L8 -lt $same ] && same=$L8
time_ mid 8192 $LM 25000 60; time_ host8192 8192 $same 25000 60   # the cost of the host's table at (nearly) the same number of games
time_ host4096 4096 $L4 25000 60; time_ host8192 8192 $L8 25000 60; time_ mid 8192 $LM 25000 60
time_ host4096 4096 $L4 50000 60; time_ host8192 8192 $L8 50000 60; time_ mid 8192 $LM 50000 60
# whole games for the engine to repeat (port/tunereplay.cpp)
run 120 bin/host8192 --net $NET --starts $STARTS --lanes 256 --budget 4 --tune log=sp2.log,iterations=16,pairs=8,skip=0,dump=host.dump,dumped=200 --a "$(T 8192) nodes=2000" > /dev/null 2>&1
say "games written: $(ls -la host.dump 2>/dev/null | awk '{print $5}') bytes"
say "end $(date -u +%T), $(left) s left"
