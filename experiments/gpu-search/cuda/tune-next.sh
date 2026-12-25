#!/bin/bash
# The next real tune on the GTX 1080 Ti: settings and why. PREPARED, NOT RUN. It should run only after the known-answer test (cuda/KNOWN.md) has
# passed in the same MODE: this script uses that test's settings, so that what was tested is what is used.
#
# MODE    hard (default): 25,000 nodes for every move, the mode of the tune of 24 December. rules: no new depth after a number of nodes that the
#         engine's time rules move. clock: every player has a bank of 1,000,000 nodes and gets 10,000 a move, managed as the engine manages its
#         clock (port/nodeclock.h). The rules make better games; that they tune better is not shown, and they reward a constant that makes
#         its player spend more (about half of the gain of a tune at 5,000 nodes was that), so they are off unless asked for. On the clock
#         nodes spent early are missing later.
# PLAYERS 444 KB of tables each (tt8=4096 cont=14 corr=12): no measurable loss at 25,000 and 50,000 nodes a move. Never one hash for both players:
#         that hid a known difference of 36 Elo. One evaluation cache for both, 65,536 entries (eval=16), is exact.
# CARD    2 passes a launch and the cheaper net kernel (NF_CHEAP=5). 9.6 M nodes/s with 6,016 games and the old kernel at a hard limit (setup.txt), 9.93 with the
#         new one and 5,504 games (cheap2.txt); 9.1 with the rules on the old kernel; on the clock not measured yet.
# STEPS   8 pairs. Results arrive 5,504 games late whatever the pairs, 23% of 24,000 games. In a simulation (cuda/spsasim.py) that cost nothing at
#         rates 1 and 2, and more pairs a step were no better.
# RATE    2, twice OpenBench's r_end of 0.002: in simulations 24,000 games then find what rate 1 needs 48,000 for, at the price of about 0.5 Elo
#         more noise in values that were already right. 1 for a retune of values that are close.
# SIZE    24,000 games. About 125 moves and 3.1 M nodes a game, so at 9.9 M nodes/s less 7% for whole games: 2.3 hours and up to half an hour for the last
#         games. Calculated.
# NODES   25,000 reproduced four large known differences at 100,000 nodes; small ones, and the constants of 24 December, it has not (README).
# SEARCH  this branch searches as rustduck main a625faf0 (bench 137136): references in REFS made with that engine (port/enginerefs.cpp, library
#         of gamemem/): k5k and k25k with four sets of constants, kclock on node clocks. After a merge that changes the search or a new net: new
#         references, or the check below ends the run.
# OPENINGS  12,000 from START_AT. The match afterwards must use others.
# STOP    at the last step. No look decides anything. After an abort the same command goes on from the log.
# AFTER   values with z against chance; one match against today's values, 5,000 pairs, same mode; timed games on OpenBench decide.
# OPEN    LmrFull1024 and MarginFullPct are held at 0, since the engine has dropped them. Not compiled for this script by itself: same flags as known.sh.
#
#   touch GO_TUNE_NEXT starts it. Environment as gamemem.sh, and REFS, and OUT: folder for the log and the first 200 games.
MODE=${MODE:-hard}; GAMES=24000; PAIRS=8; RATE=${RATE:-2}; LANES=5504; START_AT=${START_AT:-22000}; SEED=1226
T="tt=0 tt8=4096 cont=14 corr=12 keep=7 eval=16"; W=""
case $MODE in hard) L="nodes=25000" ;; rules) L="nodes=87500 soft=25250 rule=1" ;; clock) L="nodes=25000"; W=",clock=1000000:10000" ;; *) echo "MODE: hard, rules or clock"; exit 2 ;; esac
cd "$(dirname "$0")/.."; mkdir -p bin; O=$OUT/tune-next.txt
until [ -e GO_TUNE_NEXT ]; do sleep 10; done
exec 9> "$LOCKS/card.lock"; flock 9
[ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 20; done
say() { echo "$*" | tee -a "$O"; }
run() { local s=$1; shift; timeout -k 5 $s $RUN "$@"; }
B="-arch=sm_61 -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL"
build() { local out=$1; shift; [ -x bin/$out ] || (ulimit -v 6000000; run 300 ${NVCC:-nvcc} $B "$@" cuda/rdsearch.cu -o bin/$out >> build.err 2>&1); [ -x bin/$out ] || { say "BUILD FAILED $out"; exit 1; }; }
build tune -DNF_CHEAP=5 -DRG_TUNE -DRG_MATCH -DRG_SHARE -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096
say "# $(cat COMMIT 2>/dev/null), $MODE, $GAMES games, $PAIRS pairs a step, rate $RATE, $LANES at once, $(date -u +%FT%TZ)"
ref() { local l=$(run 200 bin/tune --net $NET --ref $REFS/$1.ref --lanes $2 --budget 2 --a "$T" 2>&1 | grep -v "^bytes\|^card" | tail -1); say "exact $1: $l"; set -- $l; [[ "$l" == IDENTICAL*" 0 overflows" ]] && [ "$2" = "$4" ] || { say "NOT EXACT: no tune"; exit 1; }; }
ref k5k 2000; ref k25k 300; ref kclock 300
for try in 1 2 3 4 5; do
  $RUN bin/tune --net $NET --starts $STARTS --lanes $LANES --budget 2 --a "$T $L" \
    --tune "log=$OUT/tune-next.log,iterations=$((GAMES / 2 / PAIRS)),pairs=$PAIRS,skip=$START_AT,seed=$SEED,rate=$RATE,dump=$OUT/tune-next$try.dump,dumped=200$W" >> "$O" 2>> "$OUT/tune-next.err" 9>&- && break
  say "ended badly, going on from the log"; sleep 10
done
grep "^# nodes" $OUT/tune-next.log | awk '{p += $4; m += $5; n++} END {if (n) printf "average nodes a move: plus %.0f, minus %.0f over %d steps\n", p / n, m / n, n}' | tee -a "$O"
say "== end $(date -u +%FT%TZ)"
