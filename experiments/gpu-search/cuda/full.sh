#!/bin/bash
# Is it the memory used, or the card being full? About 6 minutes. touch GO_FULL starts it; environment as gamemem.sh, WAIT_PID, STOP_AT.
cd "$(dirname "$0")/.."; O=full.txt; mkdir -p bin
until [ -e GO_FULL ]; do sleep 5; done
trap '[ -n "$AFTER" ] && touch "$AFTER"' EXIT
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 2; done
exec 9> "$LOCKS/card.lock"; flock 9
[ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 5; done
END=$(($(date +%s) + ${LIMIT:-600}))
[ -n "$STOP_AT" ] && s=$(date -u -d "$STOP_AT" +%s) && [ $END -gt $s ] && END=$s
left() { echo $((END - $(date +%s))); }
say() { echo "$*" | tee -a $O; }
run() { local s=$1 l=$(left); shift; [ $s -gt $l ] && s=$l; [ $s -lt 5 ] && return 1; timeout -k 5 $s $RUN "$@"; }
say "# $(cat COMMIT 2>/dev/null), $(date -u +%FT%TZ)"
C="${NVCC:-nvcc} -arch=sm_61 -w -std=c++17 -O3"
run 120 $C cuda/spread.cu -o bin/spread >> build.err 2>&1
(ulimit -v 6000000; run 300 $C -DNETW=0 --fmad=false -DNF_GENERAL -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096 cuda/rdsearch.cu -o bin/plain >> build.err 2>&1)
run 90 bin/spread 0.5 1 2 4 6 8 9 9.4 2>&1 | while read -r l; do say "$l"; done
for b in 0 4000 7000 7700 0; do  # 2,048 games of the 444 KB player use about 1.4 GB
  v=$(run 60 bin/plain --net $NET --starts $STARTS --lanes 2048 --budget 6 --seconds 20 --ballast $b --a "tt=0 tt8=4096 cont=14 corr=12 keep=7 eval=13 nodes=5000" 2>&1 | grep "^RESULT\|out of\|rror" | tail -1)
  say "2,048 games with $b MB more taken and not used: $(echo "$v" | sed 's/.*\(mnps=[0-9.]*\).*/\1/'), $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) after"
done
say "end $(date -u +%T), $(left) s left"
