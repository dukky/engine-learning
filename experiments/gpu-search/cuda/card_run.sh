#!/bin/bash
# The GPU part, at most 10 minutes: first the card must play the CPU program's games exactly (128 games in
# each of six setups, dumps from `search --dump`), else stop; then nodes/s and watts while games run.
# usage (from gpu-search/): card_run.sh [dry]   expects bin/desk/{starts.bin,w*.games} and bin/nets/
cd "$(dirname "$0")/.."
kind=cuda; cg=128; tg=32768; lanes=16384; secs=50; sweep="4096 8192"
[ "$1" = dry ] && { kind=emu; cg=2; tg=8; lanes=8; secs=2; sweep="4"; }
FINAL=1574911
args() { w=$1; net=""; [ $w != 0 ] && net="--net bin/nets/w$w.bin"; bits=0; [ $2 = final ] && bits=$FINAL; echo "$net --features $bits --nodes 1000 --starts bin/desk/starts.bin"; }
for w in 0 256 1024; do for f in plain final; do
  out=$(timeout 120 bin/search_$kind$w $(args $w $f) --n $cg --lanes $cg --check bin/desk/w$w-$f.games 2>&1); rc=$?
  echo "check w=$w $f: $(echo "$out" | grep -E 'IDENTICAL|RESULT' | tail -1) rc=$rc"
  [ $rc = 0 ] || { echo "$out" | tail -5; echo "STOP: games differ or the run failed; nothing timed"; exit 1; }
done; done
timed() {  # width set lanes pool seconds
  : > bin/watts.txt
  nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits -l 1 > bin/watts.txt 2>/dev/null & smi=$!
  out=$(timeout 150 bin/search_$kind$1 $(args $1 $2) --n $4 --lanes $3 --seconds $5 2>&1); rc=$?
  kill $smi 2>/dev/null
  watts=$(tail -n +8 bin/watts.txt | awk '{s+=$1; n++} END {if (n) printf "%.0f", s/n; else print "-"}')
  echo "time w=$1 $2 lanes=$3: $(echo "$out" | grep RESULT || echo "FAILED rc=$rc $(echo "$out" | tail -2)") watts=$watts"
}
for w in 0 256 1024; do for f in plain final; do
  l=$lanes; p=$tg; [ $w = 1024 ] && [ $kind = cuda ] && { l=8192; p=16384; }  # memory: a paused trainer holds 3 GB
  timed $w $f $l $p $secs
done; done
for l in $sweep; do timed 256 final $l $((l * 2)) 30; done
echo FINISHED
