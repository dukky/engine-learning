#!/bin/bash
# Does the GPU tune help at all? Candidate spsa-gpu-1225 against today's values, both with today's search (ca0e1d1e, double extension).
# FIXED BEFORE  5,000 pairs at 50,000 nodes a move, openings 34,400 to 39,399 of starts40k.bin, no early stopping. 444 KB of tables a player
#               (tt8=4096 cont=14 corr=12), one evaluation cache a game, 2 passes a launch.
#               Set-up changed before the start, at 12:45 UTC, for speed only: 6,016 games at once and eval=16 (setup.txt: 8.85 M nodes/s) instead of
#               4,096 and eval=14. The evaluation cache changes no result.
# FIRST         exactness: references of the engine with full and with these small tables, 8 to 16 sets of constants. One failure: no match.
# STARTS        only when GO_AFTER_TRAINING is there (the coordinator's file); then waits for card.lock and a free nets-gpu.lock.
cd ~/agent-runs/gpu-search-speed/day2
T=~/agent-runs/gpu-search/data-1224; O=$T/match-1225.txt
until [ -e GO_AFTER_TRAINING ]; do sleep 20; done
exec 9> ~/agent-runs/gpu-search/card.lock; flock 9
until flock -n -s ~/agent-runs/nets-gpu.lock true; do sleep 20; done
N=$PWD/n3/A.nnue:a+skip; R="nice -n 10 taskset -c 4,5"; P="tt=0 tt8=4096 cont=14 corr=12 keep=7 eval=16"
echo "# engine-learning $(cat dbl1/COMMIT), $(date -u +%FT%TZ)" >> $O
ok=1
ref() { local l=$($R timeout 90 bin/$1 --net $N --ref tr/$2.ref --lanes $4 --budget 2 ${3:+--a "$3"} 2>&1 9>&- | grep -v "^bytes\|^card" | tail -1); echo "exact $1 $2: $l" >> $O; set -- $l; [ "$1" = IDENTICAL ] && [ "$2" = "$4" ] && [[ "$l" == *" 0 overflows" ]] || ok=0; }
for r in m1k m5k mlong m50k; do ref dfull $r "" 160; done
for r in t5k tlong t50k; do ref dsmall $r "$P" 600; done
if [ $ok = 1 ]; then
  sed 's/$/ 48/' candidate.sets > candidate17.sets; cat candidate17.sets >> $O
  echo "== match, start $(date -u +%FT%TZ)" >> $O
  $R bin/dsmall --net $N --starts starts40k.bin --lanes 6016 --budget 2 --tune log=$T/match-1225.log,fixed=candidate17.sets,pairs=5000,skip=34400,dump=$T/match-1225.dump,dumped=400,every=600 --a "$P nodes=50000" >> $O 2>> match.err 9>&-
  echo "== match, end $(date -u +%FT%TZ), code $?" >> $O
else echo "NOT EXACT: no match" >> $O; fi
flock -u 9; exec 9>&-; touch GO_REST
