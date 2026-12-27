#!/bin/bash
# Step 3 on the card, at most 14 minutes: both programs repeat every reference file, then 512 whole games of a tune at 5,000 nodes. v11replay.sh lets the engine repeat those.
cd "$(dirname "$0")/.."; export PATH=$HOME/cuda-12.8/bin:/usr/lib/wsl/lib:$PATH; N=${NET:-$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue}:a+skip; G=${STARTS:-$HOME/agent-runs/gpu-search-speed/day2/starts40k.bin}
K="tt=0 tt8=4096 cont=14 corr=12 keep=7"; S="tt=9 cont=0 corr=10 keep=7"; O=card-exact.txt; begin=$SECONDS; echo "== $(git log -1 --format=%h) $(date -u +%FT%TZ)" | tee -a $O
how() { [[ $1 == w* ]] && echo "--parts 13:5" || echo "--budget 2"; }
ref() { [ $((SECONDS - begin)) -lt 460 ] || { echo "no time: $1 $2"; return; }; echo "$1 $2: $(timeout -k 3 90 nice taskset -c 8,9 bin/$1 --net $N --ref refs/$2.ref --lanes 2000 $(how $1) --a "$3 eval=13" 2>&1 | grep -E "^IDENTICAL|^DIFF|CUDA|rror|REFUSED" | tail -${4:-1})" | tee -a $O; }
for p in wk gk; do for r in k5k k25k; do ref $p $r "$K"; done; done
for p in ws gs; do for r in s5k s25k; do ref $p $r "$S"; done; done
for p in wt gt; do for r in ksets kclock; do ref $p $r "$K"; done; done
rm -f card.log card.dump; timeout -k 3 120 nice taskset -c 8,9 bin/wt --net $N --starts $G --lanes 512 --parts 13:5 --a "$K eval=13 nodes=5000" --tune log=card.log,iterations=33,pairs=8,skip=0,dump=card.dump,dumped=512 2>&1 | grep -E "OVER|rror|CUDA" | tee -a $O
ls -la card.dump | awk '{print "games file", $5}'
cuda/shapes.sh card
. cuda/sp.sh; OLD=$HOME/agent-runs/gpu-warp/bin
for r in 1 2; do sp $OLD/a61 25000 16 6144 14 10 "$K" --parts 13:5; sp bin/wk 25000 16 6144 14 10 "$K" --parts 13:5; sp $OLD/hs 5000 14 8192 12 10 "$S" --parts 13:5; sp bin/ws 5000 14 8192 12 10 "$S" --parts 13:5; done
for x in "wkp 25000 16 6144 $K" "wsp 5000 14 8192 $S"; do set -- $x; [ $((SECONDS - begin)) -lt 800 ] && { sp bin/$1 $2 $3 $4 12 10 "${*:5}" --parts 13:5; grep -A40 "^WPROF" run.log > prof-$1.txt; }; done
echo "== end after $((SECONDS - begin)) s"
