#!/bin/bash
# The SPSA tune of 24/25 December on the GTX 1080 Ti. Fixed before the start:
# SIZE   1,500 iterations of 8 pairs = 24,000 games, as the CPU tune; 25,000 nodes a move; 1 MB of hash and all histories a player.
#        Not 50,000 nodes: at 4 to 5 M nodes/s that takes 9 to 11 hours, this 5. Small tables cost strength and could shift values, so
#        memory, not the card, limits the games at once to about 2,000.
# RATE   exactly OpenBench's (r_end 0.002), one step an iteration. About 2,000 games run at once, so a step is computed about
#        125 to 130 iterations after its values were dealt; its size is that of its own iteration.
# STOP   at 1,500 iterations. Earlier only if the machine is needed; then with the values of the moment. No look decides anything.
# AFTER  values with z against chance, rounded as for the CPU tune (a full-board term with |z| < 1 stays 0); one match against
#        today's values: 5,000 pairs at 50,000 nodes, fixed, no early stopping. Then timed games on OpenBench decide.
cd ~/agent-runs/gpu-search-speed/day2
O=~/agent-runs/gpu-search/data-1224/tune-1224.txt; T=~/agent-runs/gpu-search/data-1224
until [ -e GO_TUNE ]; do sleep 10; done
exec 9> ~/agent-runs/gpu-search/card.lock; flock 9
until flock -n -s ~/agent-runs/nets-gpu.lock true; do sleep 20; done
N=$PWD/n3/A.nnue:a+skip; R="nice -n 10 taskset -c 4,5"; PL="tt=14 cont=-1 corr=14 keep=7"
echo "# engine-learning $(cat tune2/COMMIT), constants and search of rustduck 1a657d23; $(date -u +%FT%TZ)" >> $O
for r in d1k s5k slong s50k; do l=$($R timeout 60 bin/t2g1 --net $N --ref tr/$r.ref --lanes 160 --budget 2 2>&1 9>&- | grep -v "^bytes\|^card" | tail -1); echo "$r: $l" >> $O; [[ "$l" == IDENTICAL*" 0 overflows" ]] || exit 1; set -- $l; [ $2 = $4 ] || { echo "NOT EXACT" >> $O; exit 1; }; done
best=0
free=$(/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
for x in "t2g1 11 2" "t2g1 14 2" "t2g1 15 2" "t2g2 14 2" "t2g4 14 2" "t2g1 14 4"; do set -- $x
  each=$((4070000 + 8 * (1 << $2) + 0)); L=$(((free - 1000) * 1048576 / each / 32 * 32)); rm -f tr/sp.log
  v=$($R timeout 64 bin/$1 --net $N --starts starts40k.bin --lanes $L --budget $3 --tune log=tr/sp.log,iterations=1500,pairs=8,skip=16000 --a "$PL eval=$2 nodes=25000" 2>&1 9>&- | grep "nodes/s" | tail -1 | sed 's/.*s: \([0-9.]*\) M.*/\1/')
  echo "speed: $1 eval=$2 budget $3 games $L: ${v:-failed} M nodes/s" >> $O
  if awk "BEGIN{exit !(${v:-0} > $best)}"; then best=$v; P=$1; E=$2; B=$3; G=$L; fi
done
echo "chosen: $P eval=$E budget $B games $G" >> $O
echo "$P $E $B $G" > tune.choice
echo "== check of the machinery: LmrTableBase starts at 400 instead of -260; 2,000 nodes, 800 iterations, rate 4. Passed if it has come down by 200 or more; $(date -u +%T)" >> $O
rm -f $T/tune-check.log
$R bin/$P --net $N --starts starts40k.bin --lanes $G --budget $B --tune log=$T/tune-check.log,iterations=800,pairs=8,skip=28000,rate=4,seed=7,start.LmrTableBase=400 --a "$PL eval=$E nodes=2000" >> $O 2>> tune.err 9>&-
b=$(grep "^LmrTableBase" $O | tail -1 | sed 's/.*-> //'); echo "check: LmrTableBase 400 -> $b" >> $O
awk "BEGIN{exit !($b <= 200)}" || { echo "CHECK NOT PASSED: no tune" >> $O; exit 1; }
echo "== tune, start $(date -u +%FT%TZ)" >> $O
for try in 1 2 3 4 5; do
  $R bin/$P --net $N --starts starts40k.bin --lanes $G --budget $B --tune log=$T/tune.log,iterations=1500,pairs=8,skip=16000,seed=1225,dump=$T/tune-games$try.dump,dumped=200 --a "$PL eval=$E nodes=25000" >> $O 2>> tune.err 9>&- && break
  echo "ended badly, going on from the log" >> $O; sleep 10
done
echo "== tune, end $(date -u +%FT%TZ)" >> $O
echo TUNEDONE >> $O
