#!/bin/bash
# The next tune on the GTX 1080 Ti: settings and why. PREPARED, NOT RUN. Read the points marked CHECK before a start.
#
# PLAYERS 444 KB of tables each (tt8=4096 cont=14 corr=12): no measurable loss at 25,000 and 50,000 nodes a move. Never one hash for both players:
#         that hid a known difference of 36 Elo. One evaluation cache for both, 65,536 entries (eval=16), is exact.
# CARD    6,016 games at once, 2 passes a launch. Measured 25 December (setup.txt, 9dc601b): 9.60 M nodes/s at 25,000 nodes, 9.11 with the rules,
#         8.85 and 8.89 at 50,000, against 5.8 for the full tables with 2,112 games. More games or a larger cache are no faster.
# RULES   on for both: no new depth after 25,250 nodes moved by the clock's rules, hard stop at 87,500: about 25,000 on average (the engine with
#         this limit used 24,029 of 24,787 at 24,500, 200 games). They make games stronger at equal nodes; that tuning with them gives better
#         values is NOT shown. They also reward a constant that makes its player spend more: a tune at 5,000 nodes won 18.1 Elo with 4% more
#         nodes, about half of it only that. So the log now has each step's average nodes of both players and the signs ("# nodes" lines):
#         look which constants raise the nodes, and play the match AFTER with limits that give both sides the same average.
# STEPS   8 pairs, as before. In games the delay is the 6,016 at once whatever the pairs: 376 steps of 8 pairs, 25% of a tune of 24,000 games
#         and 12.5% of 48,000. In a simulation (cuda/spsasim.py: 16 constants, quadratic loss, the noise of our games) this delay cost nothing
#         at rate 1 or 2, some Elo at rate 4, and 24 pairs a step were no better than 8.
# RATE    1 (OpenBench's r_end 0.002) from values that were tuned before; 2 after a new net or a new rule, when they may be further off. In the same
#         simulation rate 2 found distant values of weak constants faster (3 instead of 6 Elo left after 48,000 games; strong ones were
#         found by both) and lost about 0.7 more near the best.
# SIZE    48,000 games (3,000 steps). A game is about 125 moves, 3.0 M nodes with the rules. At 9.11 M less 7% for whole games: 2.8 games/s.
#         24,000 games: 2.4 hours and up to half an hour for the last games; 48,000: 4.7 hours and the same. Calculated, not measured. A game
#         takes about 36 minutes, so nothing is learned in the first half hour.
# NODES   25,000 has reproduced four large known differences at 100,000 nodes; small ones, and this week's constants, it has not (README).
# CHECK 1 the engine: this branch searches as rustduck 1a657d23 with the net of b8b47ba6. gpu-few-games has main ca0e1d1e with a 17th constant.
#         Merge the two first, and make the references with that engine (gamemem/, port/enginerefs.cpp): t5k (rules off, 5,000 nodes), t25k (off),
#         r25k (rules on), each with RD_MEM=tt8=32768,ways=8,cont=16384,corr=12 and soft=25250,tm=7 for r25k.
# CHECK 2 the "# nodes" lines are new: compiled only by a parser so far, not by nvcc.
# CHECK 3 START_AT openings: 24,000 are needed, and none that the match AFTER uses.
# STOP    at the last step. No look decides anything. After an abort the same command goes on from the log.
# AFTER   as for the tune of 24 December: values with z against chance; one match against today's, fixed pairs, equal average nodes; timed games decide.
#
#   touch GO_TUNE_NEXT starts it. Environment as gamemem.sh, and OUT: folder for the log and the first 200 games.
GAMES=48000; PAIRS=8; RATE=1; LANES=6016; START_AT=16000; SEED=1226
RULES="nodes=87500 soft=25250 rule=1"; T="tt=0 tt8=4096 cont=14 corr=12 keep=7 eval=16"
cd "$(dirname "$0")/.."; mkdir -p bin; O=$OUT/tune-next.txt
until [ -e GO_TUNE_NEXT ]; do sleep 10; done
exec 9> "$LOCKS/card.lock"; flock 9
[ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 20; done
say() { echo "$*" | tee -a "$O"; }
run() { local s=$1; shift; timeout -k 5 $s $RUN "$@"; }
B="-arch=sm_61 -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL"
build() { local out=$1; shift; [ -x bin/$out ] || (ulimit -v 6000000; run 300 ${NVCC:-nvcc} $B "$@" cuda/rdsearch.cu -o bin/$out >> build.err 2>&1); [ -x bin/$out ] || { say "BUILD FAILED $out"; exit 1; }; }
build tune -DRG_TUNE -DRG_MATCH -DRG_SHARE -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096
say "# $(cat COMMIT 2>/dev/null), $GAMES games, $PAIRS pairs a step, rate $RATE, $LANES at once, $RULES, $(date -u +%FT%TZ)"
ref() { local l=$(run 120 bin/tune --net $NET --ref card/$1.ref --lanes $2 --budget 2 --a "$T $3" 2>&1 | grep -v "^bytes\|^card" | tail -1); say "exact $1 $3: $l"; set -- $l; [[ "$l" == IDENTICAL*" 0 overflows" ]] && [ "$2" = "$4" ] || { say "NOT EXACT: no tune"; exit 1; }; }
ref t5k 2000; ref t25k 300; ref r25k 300 "soft=25250 rule=1"
for try in 1 2 3 4 5; do
  $RUN bin/tune --net $NET --starts $STARTS --lanes $LANES --budget 2 --a "$T $RULES" \
    --tune log=$OUT/tune-next.log,iterations=$((GAMES / 2 / PAIRS)),pairs=$PAIRS,skip=$START_AT,seed=$SEED,rate=$RATE,dump=$OUT/tune-next$try.dump,dumped=200 >> "$O" 2>> "$OUT/tune-next.err" 9>&- && break
  say "ended badly, going on from the log"; sleep 10
done
grep "^# nodes" $OUT/tune-next.log | awk '{p += $4; m += $5; n++} END {if (n) printf "average nodes a move: plus %.0f, minus %.0f over %d steps\n", p / n, m / n, n}' | tee -a "$O"
say "== end $(date -u +%FT%TZ)"
