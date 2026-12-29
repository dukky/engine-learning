#!/bin/bash
# The net with relations (h1024) on the card: checks and speeds, to be called inside a turn. Needs W, a folder with eng/ (an engine checkout: net/), rel/ (map, scores) and refs/ (port/enginerefs.cpp).
#   threat.sh exact PROGRAM...           scores of the plain reference, then the engine's searches
#   threat.sh tune SECONDS "PROGRAM SPLIT [GAMES [EVAL [SLICE]]]"...      speeds of a tune, 25,000 nodes a move, the second half of the time counted; "wt" and other programs of the old net begin with w
#   threat.sh one "PROGRAM SPLIT [GAMES [SECONDS]]"...   speeds with one player a game, 25,000 nodes; a program built with -DRG_WPROF -DRG_WSUB leaves its profile in W/prof-PROGRAM.txt
#   threat.sh games PROGRAM NODES GAMES  whole games of a tune with their moves, for port/tunereplay.cpp
cd "$(dirname "$0")/.."; export PATH=$HOME/cuda-12.8/bin:/usr/lib/wsl/lib:$PATH; W=${W:-$HOME/agent-runs/gpu-threat}; what=$1; shift; export RG_KEEP_FREE_MB=${RG_KEEP_FREE_MB:-0}  # refuses more games than fit: Windows would move some to the host's memory, at a seventh of the speed
N=${NETFILE:-$W/eng/net/nnue.bin,$W/eng/net/rel.bin}:@$W/rel/map+skip; OLD=$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue:a+skip; G=$HOME/agent-runs/gpu-search-speed/day2/starts40k.bin; K="tt=0 tt8=4096 cont=14 corr=12 keep=7"
r="nice -n 5 taskset -c 6,7"; O=$W/results.txt; say() { echo "$(date -u +%T) $*" | tee -a $O; }
case $what in
exact) bad=0; for p in "$@"; do a=$(timeout -k 3 60 $r bin/$p --net $N --scores $W/rel/all.scores 2>&1 | grep -E "^SCORES|CUDA|rror" | tail -1); say "$p: $a"; set -- $a; [ "$2" = "$4" ] || bad=1
  for f in ${REFS:-h5k hsets h25k}; do b=$(timeout -k 3 120 $r bin/$p --net $N --ref $W/refs/$f.ref --lanes 2000 --parts 14:5 --a "$K eval=13" 2>&1 | grep -E "^IDENTICAL|CUDA|rror|knows only" | tail -1); say "$p $f: $b"; set -- $b; [ "$2" = "$4" ] || bad=1; done; done; exit $bad ;;
tune) t=$1; shift; for x in "$@"; do set -- $x; n=$N; [[ $1 == w* ]] && n=$OLD; rm -f $W/tn.log; nvidia-smi --query-gpu=power.draw,clocks.sm --format=csv,noheader,nounits -l 1 > $W/watts.txt 2>/dev/null & k=$!
  timeout $((t + 60)) $r bin/$1 --net $n --starts $G --lanes ${3:-6144} --parts $2 --slice ${5:-25000} --a "$K eval=${4:-15} nodes=25000" --tune log=$W/tn.log,iterations=3000,pairs=8,skip=0,every=$((t / 2)),seconds=$t > $W/run.log 2>&1; kill $k; wait $k 2>/dev/null
  say "tune $x: $(grep '^exact' $W/run.log | tail -1 | cut -c1-75) $(sed -n 's/^SPLIT net \([0-9]*\), moves \([0-9]*\), walkers \([0-9]*\).*/split \1:\2:\3/p' $W/run.log | tail -1) $(tail -n +$((t / 2)) $W/watts.txt | awk -F, '{a += $1; b += $2; n++} END {if (n) printf "%.0f W %.0f MHz", a / n, b / n}') $(grep -E 'rror|REFUSED' $W/run.log | head -1)"
  grep -q "^WPROF" $W/run.log && grep -A100 "^WPROF" $W/run.log > $W/prof-$1.txt; done ;;
one) . cuda/sp.sh; for x in "$@"; do set -- $x; n=$N; [[ $1 == w* ]] && n=$OLD; N=$n; say "one $x $(sp bin/$1 25000 16 ${3:-7168} ${4:-12} 9 "$K" --parts $2 --slice 25000)"; grep -q "^WPROF" run.log && grep -A100 "^WPROF" run.log > $W/prof-$1.txt; N=${NETFILE:-$W/eng/net/nnue.bin,$W/eng/net/rel.bin}:@$W/rel/map+skip; done ;;
games) rm -f $W/g.log $W/g.dump; timeout 300 $r bin/$1 --net $N --starts $G --lanes 512 --parts 14:5 --a "$K eval=13 nodes=$2" --tune log=$W/g.log,iterations=$((($3 + 15) / 16)),pairs=8,skip=0,hold.MarginFullPct=1,dump=$W/g.dump,dumped=$3 2>&1 | grep -E "OVER|CUDA|rror" | tee -a $O ;;
esac
