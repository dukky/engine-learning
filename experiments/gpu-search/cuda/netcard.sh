#!/bin/bash
# From a net to a program on the card. netcard.sh STEP NAME [...], files in gen/NAME, programs in bin/NAME-*
#   make NAME DESC NET[,ROWS] [netcard.py's options]   description and net checked, net_shape.h, king map
#   exact NAME FENS        the kernel on a CPU, 32 threads a warp, against the engine's plain reference; FENS: positions, best walks through games
#   card NAME [k|t]...     the program for the card: k one player, t a tune (default both)
#   check NAME             the same scores on the card (needs the card)
#   refs NAME FILE...      searches of the engine with this net (port/enginerefs.cpp) repeated on the card
#   speed NAME SPLIT [SECONDS [GAMES]]   a tune at 25,000 nodes a move, the second half of the time counted; SPLIT: processors for the net and for the moves, 13:5
# From outside: STARTS (positions the games of a tune begin with), BIN (another program than bin/NAME-t), NVCC, NICE ("nice -n 19 taskset -c 4,5"), DEFS
set -e
here=$(cd "$(dirname "$0")" && pwd); what=$1; n=$2; g=gen/$n; shift 2 || { sed -n 2,11p "$here/netcard.sh"; exit 2; }
full() { local x; for x in ${1//,/ }; do readlink -f "$x"; done | paste -sd,; }  # of files, commas between them
case $what in make) desc=$(full "$1"); net=$(full "$2"); shift 2 ;; exact) fens=$(full "$1") ;; esac
cd "$here/.."; mkdir -p bin gen
I="-DNW_GEN -I$g"; T="-DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096"
export RG_KEEP_FREE_MB=${RG_KEEP_FREE_MB:-0}; K="tt=0 tt8=4096 cont=14 corr=12 keep=7"
case $what in
make) python3 cuda/netcard.py "$desc" "$net" $g "$@"; echo "$desc" > $g/desc ;;
exact) d=$(cat $g/desc); net=$(cut -d: -f1 $g/net); [ $g/points -nt "$fens" ] || $NICE python3 "$(dirname "$d")/../../scripts/netref.py" points "$d" "$net" "$fens" > $g/points
  python3 port/points2scores.py $g/points $g/scores
  $NICE ${CXX:-g++} -std=c++17 -O2 -w -ffp-contract=off $I $DEFS port/netpoints.cpp -o bin/$n-points; $NICE bin/$n-points "$net" "@$g/king.map" $g/points ;;
card) for p in ${*:-k t}; do M=; [ $p = t ] && M="-DRG_MATCH -DRG_SHARE -DRG_TUNE"
  $NICE ${NVCC:-nvcc} -arch=${ARCH:-sm_61} -w -std=c++17 -O3 --fmad=false -Xptxas -v -DRG_WARPGAME -DNF_CHEAP=1 -DW_GROUPS=16 -DW_MGROUPS=8 -DNF_GENERAL -DNETW=0 $T $M $I $DEFS cuda/rdsearch.cu -o bin/$n-$p 2> $g/build-$p.log || { grep -vE "^ptxas info|^nvcc warning" $g/build-$p.log | head; exit 1; }
  echo "bin/$n-$p: $(grep -A4 warp_k $g/build-$p.log | grep -oE '[0-9]+ registers|[0-9]+ bytes (smem|spill stores)' | tr '\n' ' ')"; done ;;
check) for p in k t; do [ ! -e bin/$n-$p ] || echo "$n-$p $(bin/$n-$p --net "$(cat $g/net)" --scores $g/scores 2>&1 | tail -1)"; done ;;
refs) r=0; for f in "$@"; do b=$(timeout -k 3 200 ${BIN:-bin/$n-t} --net "$(cat $g/net)" --ref $f --lanes 2000 --parts 14:5 --a "$K eval=13" 2>&1 | grep -E "^IDENTICAL|CUDA|rror|knows only" | tail -1); echo "$n $(basename $f): $b"; read _ x _ y _ <<< "$b"; [ "$x" = "$y" ] || r=1; done; exit $r ;;
speed) t=${2:-60}; timeout $((t + 60)) ${BIN:-bin/$n-t} --net "$(cat $g/net)" --starts $STARTS --lanes ${3:-6144} --parts $1 --slice 25000 --a "$K eval=15 nodes=25000" --tune log=$g/tn.log,iterations=3000,pairs=8,skip=0,every=$((t / 2)),seconds=$t > $g/run.log 2>&1 || true; rm -f $g/tn.log
  echo "$n ${BIN:+$(basename $BIN) }$1: $(grep '^exact' $g/run.log | tail -1 | cut -c1-55) $(grep -E 'rror|REFUSED' $g/run.log | head -1)" ;;
esac
