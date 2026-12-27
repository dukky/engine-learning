#!/bin/bash
# The SPSA tune of 24/25 December on the GTX 1080 Ti. Fixed before the start:
# SIZE   1,500 iterations of 8 pairs = 24,000 games, as the CPU tune; 50,000 nodes a move; 1 MB of hash and all histories a player.
#        Changed on 25 December, before the start, from 25,000: the best values depend on the nodes. By the engine on the CPU a futility
#        margin of 20 beats today's 75 by 28 Elo at 2,000 nodes (6 to 50, 300 pairs) and loses 13.5 at 25,000 (-1 to +28, 400
#        pairs); timed games search deeper still. At 5.2 M nodes/s this takes about 9 hours. Memory limits the games at once to 2,112.
# RATE   exactly OpenBench's (r_end 0.002), one step an iteration. About 2,000 games run at once, so a step is computed about
#        125 to 130 iterations after its values were dealt; its size is that of its own iteration.
# STOP   at 1,500 iterations. Earlier only if the machine is needed; then with the values of the moment. No look decides anything.
# AFTER  values with z against chance, rounded as for the CPU tune (a full-board term with |z| < 1 stays 0); one match against
#        today's values: 5,000 pairs at 50,000 nodes, fixed, no early stopping. Then timed games on OpenBench decide.
cd ~/agent-runs/gpu-search-speed/day2
O=~/agent-runs/gpu-search/data-1224/tune-1224.txt; T=~/agent-runs/gpu-search/data-1224
until [ -e GO_TUNE2 ]; do sleep 10; done
exec 9> ~/agent-runs/gpu-search/card.lock; flock 9
until flock -n -s ~/agent-runs/nets-gpu.lock true; do sleep 20; done
N=$PWD/n3/A.nnue:a+skip; R="nice -n 10 taskset -c 4,5"; PL="tt=14 cont=-1 corr=14 keep=7"
echo "# engine-learning $(cat tune2/COMMIT), constants and search of rustduck 1a657d23; $(date -u +%FT%TZ)" >> $O
for r in d1k s5k slong s50k; do l=$($R timeout 60 bin/t2g1 --net $N --ref tr/$r.ref --lanes 160 --budget 2 2>&1 9>&- | grep -v "^bytes\|^card" | tail -1); echo "$r: $l" >> $O; [[ "$l" == IDENTICAL*" 0 overflows" ]] || exit 1; set -- $l; [ $2 = $4 ] || { echo "NOT EXACT" >> $O; exit 1; }; done
read P E B G < tune.choice; echo "as timed last night: $P eval=$E budget $B games $G" >> $O
# Second check. The first asked for LmrTableBase 400 to come down, but the engine on the CPU says that value costs nothing at 2,000
# nodes (+1.7 Elo for today's, 95% -7.7 to +11.2, 1,500 pairs), so nothing could pull it back. On the CPU a futility margin of 20 beats 75 by
# 28 Elo there (6 to 50) and 160 loses 10 to 75 (-11 to +32). So: start at 160. Expected fall about 100, by chance +-19.
# Passed if it has come down by 45 or more. Fixed before this run; no third try with an easier mark.
echo "== second check: FutilityMarginD1 starts at 160; 2,000 nodes, 1,200 iterations, rate 4. Passed if it has come down by 45 or more; $(date -u +%T)" >> $O
rm -f $T/tune-check2.log
$R bin/$P --net $N --starts starts60k.bin --lanes $G --budget $B --tune log=$T/tune-check2.log,iterations=1200,pairs=8,skip=10000,rate=4,seed=8,start.FutilityMarginD1=160 --a "$PL eval=$E nodes=2000" >> $O 2>> tune.err 9>&-
b=$(grep "^FutilityMarginD1" $O | tail -1 | sed 's/.*-> //'); echo "check: FutilityMarginD1 160 -> $b" >> $O
awk "BEGIN{exit !($b <= 115)}" || { echo "CHECK NOT PASSED: no tune" >> $O; exit 1; }
echo "== tune, start $(date -u +%FT%TZ)" >> $O
for try in 1 2 3 4 5; do
  $R bin/$P --net $N --starts starts40k.bin --lanes $G --budget $B --tune log=$T/tune.log,iterations=1500,pairs=8,skip=16000,seed=1225,dump=$T/tune-games$try.dump,dumped=200 --a "$PL eval=$E nodes=50000" >> $O 2>> tune.err 9>&- && break
  echo "ended badly, going on from the log" >> $O; sleep 10
done
echo "== tune, end $(date -u +%FT%TZ)" >> $O
echo TUNEDONE >> $O
