#!/bin/bash
# commit-check: known-answer test 3 (KNOWN3.md), one tune of 24,000 games, about 1.6 h of the card a run
# small.sh NAME: one of W1 W2 W3 C1 C2. Through turn.sh. Goes on from its log after an abort.
cd ~/agent-runs/small-loss; mkdir -p out; n=$1; O=out/$n.txt; export PATH=$HOME/cuda-12.8/bin:/usr/lib/wsl/lib:$PATH
B=~/agent-runs/gpu-v11/el/experiments/gpu-search; D=~/agent-runs/gpu-search-speed/day2; N=$D/n3/A.nnue:a+skip; r="nice -n 5 taskset -c 6,7"
K="tt=0 tt8=4096 cont=14 corr=12 keep=7"
W=",start.NmpBase1024=5894,start.ReverseFutilityMarginD2=131,start.ReverseFutilityMarginD3=312,start.FutilityMarginD1=100,start.SeeQuietMargin=23,start.LmrTableBase=-386"
case $n in W1) G=$D/starts40k.bin s=0 e=3001 v=$W;; W2) G=$D/starts40k.bin s=12000 e=3002 v=$W;; W3) G=$D/starts40k.bin s=24000 e=3003 v=$W;;
 C1) G=$D/starts60k.bin s=0 e=3004 v=;; C2) G=$D/starts60k.bin s=12000 e=3005 v=;; *) exit 2;; esac
say() { echo "$(date -u +%FT%TZ) $n $*" | tee -a $O run.log; }
[ -s out/$n.set ] && { say "already done"; exit 0; }
l=$(timeout -k 3 90 $r $B/bin/wt --net $N --ref $B/refs/ksets.ref --lanes 2000 --parts 13:5 --a "$K eval=13" 2>&1 | grep -E "^IDENTICAL|CUDA|rror" | tail -1); set -- $l
[ "$1" = IDENTICAL ] && [ "$2" = "$4" ] || { say "NOT EXACT: $l"; exit 1; }
say "exact: $l; tune starts"
for try in 1 2 3; do timeout -k 5 ${LIMIT:-10800} $r $B/bin/wt --net $N --starts $G --lanes 6144 --parts 13:5 --slice 25000 --a "$K eval=15 nodes=25000" --tune log=out/$n.log,iterations=${IT:-1500},pairs=8,skip=$s,seed=$e,rate=2$v >> $O 2>&1 && ok=1 && break; say "ended badly, code $?, again from the log"; sleep 10; done
[ -n "$ok" ] || { say "SMALL FAILED"; exit 1; }
grep -- "->" $O | tail -17 | awk '{v = $4; printf("%s%d", (NR > 1 ? " " : ""), (v < 0 ? int(v - 0.5) : int(v + 0.5)))} END {print ""}' > out/$n.set
say "SMALL DONE: $(cat out/$n.set)"
