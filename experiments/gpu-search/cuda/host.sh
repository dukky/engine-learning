#!/bin/bash
# A tune's games with the hash table in the host's memory (RG_HOST) against the same player with it on the card (444 KB): exactness, what fits,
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
S=4096  # sets of eight entries: 32,768 a player, the 444 KB player
build card -DRG_FIX_TT8=$S
build host -DRG_FIX_TT8=$S -DRG_HOST
T="tt=0 tt8=$S cont=14 corr=12 keep=7 eval=13"
CAP=5000; KEEP=3000  # MB of the host's memory the tables may take, and what must stay available for everything else
avail() { free -m | awk 'NR == 2 {print $7}'; }
mb() { echo $(($1 * 2 * S * 64 / 1048576)); }  # host memory for the tables of $1 games
fine() { local m=$(mb $1); [ $m -le $CAP ] && [ $(($(avail) - m)) -ge $KEEP ]; }
fits() { local each=$(run 60 bin/$1 --net $NET --starts $STARTS --lanes 32 --games 1 --a "$T nodes=100" 2>&1 | sed -n 's/^bytes a lane: \([0-9]*\).*/\1/p'); echo ${each:-9999999}; }
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); room=$(((free - 900) * 1048576))
# time_ PROGRAM GAMES NODES SECONDS [more words]: the speed, or what went wrong; for `host` only if the PC's memory allows it. 1: failed
time_() {
  local x="$5" h=$2; [[ "$x" == near=* ]] && h=$(($2 - ${x#near=}))
  if [ $1 = host ] && ! fine $h; then say "speed $1 games=$2 $x: left out, needs $(mb $h) MB with $(avail) available"; return 1; fi
  rm -f sp.log; run $(($4 + 60)) bin/$1 --net $NET --starts $STARTS --lanes $2 --budget 6 --tune log=sp.log,iterations=2400,pairs=8,skip=0,every=$(($4 / 3)),seconds=$4 --a "$T nodes=$3 $x" > run.log 2>&1
  local v=$(grep "^exact" run.log | tail -1)
  say "speed $1 games=$2 nodes=$3 $x: ${v:-FAILED: $(tail -1 run.log)}; host memory available $(avail) MB"; [ -n "$v" ]
}
say "host memory available $(avail) MB, locked memory limit $(ulimit -l), swap in use $(free -m | awk '/Swap/ {print $3}') MB"
# a small table first: does the driver give pinned memory here at all?
time_ host 1024 25000 15 || { say "no pinned memory of $(mb 1024) MB: nothing more is run"; exit 1; }
ref() { local l=$(run 90 bin/host --net $NET --ref card/$1.ref --lanes $2 --budget 6 --a "$T $3" 2>&1 | grep -v "^bytes\|^card\|^hash" | tail -1); say "exact $1 $3: $l"; set -- $l; [[ "$l" == IDENTICAL*" 0 overflows" ]] && [ "$2" = "$4" ] || { say "NOT EXACT: nothing more is run"; exit 1; }; }
ref h5k 1000; ref h5k 1000 near=300; ref h25k 200
C=$((room / $(fits card) / 32 * 32)); H=$((room / $(fits host) / 32 * 32)); M=$((CAP * 1048576 / (2 * S * 64) / 32 * 32)); [ $H -gt $M ] && H=$M
# both memories full: X games on the card beside the H in the host's
hb=$(fits host); X=$(((room - H * hb) / (hb + 2 * S * 64) / 32 * 32)); [ $X -lt 0 ] && X=0
say "games: $C with the table on the card, $H with it in the host's memory, $((H + X)) with both ($X on the card)"
P=5600; [ $P -gt $C ] && P=$C
time_ card $P 25000 60; time_ host $P 25000 60 && time_ host $P 25000 60; time_ card $P 25000 60   # the price of the reads, at equal games
time_ card $C 25000 60
time_ host 8000 25000 60 && time_ host $H 25000 60 && [ $X -gt 0 ] && time_ host $((H + X)) 25000 60 near=$X && time_ host $((H + X)) 50000 60 near=$X
time_ card $C 50000 60
# whole games for the engine to repeat (port/tunereplay.cpp)
run 120 bin/host --net $NET --starts $STARTS --lanes 256 --budget 4 --tune log=sp2.log,iterations=16,pairs=8,skip=0,dump=host.dump,dumped=200 --a "$T nodes=2000" > /dev/null 2>&1
say "games written: $(ls -la host.dump 2>/dev/null | awk '{print $5}') bytes"
rm -f run.log
say "end $(date -u +%T), $(left) s left"
