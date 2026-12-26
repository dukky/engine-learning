#!/bin/bash
# Known-answer test of the tuner on the card. Several of today's values are moved to worse ones that lose a known amount; does the tune win the
# strength back? The rules are in cuda/KNOWN.md, written before the first card run; this script only carries them out.
#   MODE=hard|clock cuda/known.sh STAGE    STAGE: check, loss, tune, back (in this order; each is one use of the card and may be repeated after
#   an abort: a tune goes on from its log, a match begins again)
# Environment as gamemem.sh, and OUT: folder for the logs; STARTS and STARTS2: 40,000 openings for MODE hard, 60,000 others for clock; REFS: folder
# of the reference files; REPLAY: a library of gamemem/ (RD_BRIDGE) and bin/tunereplay built beside bin/tune, for the engine to repeat the whole
# games of `check` at once (else they must be repeated by hand before the next stage). The program bin/tune comes from cuda/prebuild.sh cuda/known.sh.
[ -n "$HELD" ] && [ "$MODE" = clock ] && [ -z "$TURN" ] && { echo "the clock half waits for its turn (card-turns.txt)"; exit 3; }
cd "$(dirname "$0")/.."; mkdir -p bin "$OUT"; MODE=${MODE:-hard}; O=$OUT/known-$MODE.txt
say() { echo "$*" | tee -a "$O"; }
run() { local s=$1; shift; timeout -k 5 $s $RUN "$@"; }
B="-arch=sm_61 -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL"
build() { local out=$1; shift; [ -x bin/$out ] || (ulimit -v 6000000; run 300 ${NVCC:-nvcc} $B "$@" cuda/rdsearch.cu -o bin/$out >> build.err 2>&1); [ -x bin/$out ] || { say "BUILD FAILED $out"; exit 1; }; }
build tune -DNF_CHEAP=5 -DRG_TUNE -DRG_MATCH -DRG_SHARE -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096
. ${CONF:-cuda/known.conf}   # TODAY, START (17 values each, by name in STARTWORDS), GAMES, PAIRS, RATE, MATCH, LANES
T="tt=0 tt8=4096 cont=14 corr=12 keep=7 eval=16 nodes=25000"
if [ $MODE = clock ]; then W=",clock=1000000:10000"; S=$STARTS2; SEED=2027; else W=""; S=$STARTS; SEED=2026; fi
if [ -z "$HELD" ]; then  # HELD: known-all.sh holds the lock for all stages of a mode
  exec 9> "$LOCKS/card.lock"; flock 9
  [ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 20; done
fi
nvidia-smi --query-gpu=power.limit --format=csv,noheader >> "$O"
say "== $1, $MODE, $(cat COMMIT 2>/dev/null), $(date -u +%FT%TZ)"
card() { $RUN bin/tune --net $NET --starts $S --lanes $LANES --budget 2 --a "$T" --tune "$1$W" >> "$O" 2>> "$OUT/known.err" 9>&-; }
match() {  # NAME SETS FIRST_OPENING
  rm -f $OUT/$1-$MODE.log; card log=$OUT/$1-$MODE.log,fixed=$2,pairs=$MATCH,skip=$3,dump=$OUT/$1-$MODE.dump,dumped=${DUMPED:-100} || { say "ended badly: no result"; exit 1; }
}
printf '%s\n%s\n' "$START" "$TODAY" > $OUT/loss.sets
case $1 in
check)
  ref() { local l=$(run 200 bin/tune --net $NET --ref $REFS/$1.ref --lanes $2 --budget 2 --a "${T/ nodes=25000/}" 2>&1 | grep -v "^bytes\|^card" | tail -1); say "exact $1: $l"; set -- $l; [[ "$l" == IDENTICAL*" 0 overflows" ]] && [ "$2" = "$4" ] || { say "NOT EXACT"; exit 1; }; }
  ref k5k 2000; ref k25k 300; ref kclock 300
  # 256 whole games in each mode for the engine to repeat (port/tunereplay.cpp), shortened: 3,000 nodes, or a bank of 120,000 and 1,200 a move
  for w in "" ",clock=120000:1200"; do n=games${w:+-clock}; rm -f $OUT/$n.log
    run 300 bin/tune --net $NET --starts $S --lanes 256 --budget 2 --a "${T/nodes=25000/nodes=3000}" --tune "log=$OUT/$n.log,iterations=16,pairs=8,skip=0,dump=$OUT/$n.dump,dumped=256$w" 2>&1 | grep OVER | tee -a "$O"; done
  if [ -n "$REPLAY" ]; then
    F=tt8=32768,ways=8,cont=16384,corr=12
    for w in "games 3000" "games-clock 120000:1200"; do n=${w% *}; q=${w#* }
      l=$(RD_BRIDGE=$REPLAY run 1500 bin/tunereplay $OUT/$n.dump 256 $F $q $F $q 9>&- | tail -1); say "the engine repeats $n: $l"
      [[ "$l" == "256 of 256 games identical"* ]] || { say "NOT EXACT"; exit 1; }; done
  fi
  # speed in this mode, searches under way counted
  rm -f $OUT/sp.log; run 150 bin/tune --net $NET --starts $S --lanes $LANES --budget 2 --a "$T" --tune "log=$OUT/sp.log,iterations=1500,pairs=8,skip=0,every=30,seconds=90$W" 2>&1 | grep "^exact" | tail -1 | tee -a "$O" ;;
loss) match loss $OUT/loss.sets 0 ;;
tune)
  for try in 1 2 3 4 5; do card log=$OUT/tune-$MODE.log${DUMPED:+,dump=$OUT/tune-$MODE.$try.dump,dumped=$DUMPED},iterations=$((GAMES / 2 / PAIRS)),pairs=$PAIRS,skip=10000,seed=$SEED,rate=$RATE,$STARTWORDS && break; say "ended badly, going on from the log"; sleep 10; done
  # every value as the tune left it, rounded; nothing is looked at or left out
  grep -- "->" "$O" | tail -17 | awk '{v = $4; printf("%s%d", (NR > 1 ? " " : ""), (v < 0 ? int(v - 0.5) : int(v + 0.5)))} END {print ""}' > $OUT/end-$MODE.set
  say "values at the end: $(cat $OUT/end-$MODE.set)"
  grep "^# nodes" $OUT/tune-$MODE.log | awk '{p += $4; m += $5; n++} END {if (n) printf "average nodes a move: plus %.0f, minus %.0f over %d steps\n", p / n, m / n, n}' | tee -a "$O" ;;
back) printf '%s\n%s\n' "$(cat $OUT/end-$MODE.set)" "$START" > $OUT/back-$MODE.sets; match back $OUT/back-$MODE.sets 5000 ;;
*) say "check, loss, tune or back"; exit 2 ;;
esac
say "== end $1, $(date -u +%FT%TZ)"
