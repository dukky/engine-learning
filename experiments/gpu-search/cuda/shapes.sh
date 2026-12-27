#!/bin/bash
# Nets of other shapes in program 2 (-DNW_ANY=1): 48 whole games each must be the same on the CPU stand-in, on the card, and in program 1's general code on the card.
# cuda/shapes.sh cpu|card|cmp   (build bin/wa and bin/gg first: cuda/v11card.sh wa gg). Nets: shapes.txt, lines "NAME LAYOUT FILE"
cd "$(dirname "$0")/.."; G=${STARTS:-$HOME/agent-runs/gpu-search-speed/day2/starts40k.bin}; A="tt=0 tt8=4096 cont=14 corr=12 keep=7 eval=13"
C="${CXX:-g++} -std=c++17 -O3 -w -ffp-contract=off -DNETW=0 -DNF_GENERAL -DGPU_EMU"; export PATH=$HOME/cuda-12.8/bin:/usr/lib/wsl/lib:$PATH
[ $1 = cpu ] && { $C -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096 -fno-strict-aliasing -DGPU_WARP -DRG_WARPGAME -DNF_CHEAP=1 -DNW_ANY=1 -DW_APART -DW_GROUPS=16 -DW_MGROUPS=8 -x c++ cuda/rdsearch.cu -o bin/ea || exit 1
  $C port/layoutfile.cpp -o bin/layoutfile && bin/layoutfile a > a.layout; }
run() { rm -f $1; timeout -k 3 $2 nice ${@:3} --starts $G --nodes 300 --lanes 48 --games 48 --dump $1 --a "$A" > $1.out 2>&1; [ -s $1 ] || echo "$1: no games: $(tail -1 $1.out | cut -c1-150)"; }
while read -r n l f; do f=${f/#\~/$HOME}; case $1 in
  cpu) run sh-$n.cpu 900 bin/ea --net $f:$l --slots 8 --slice 20 --parts 2:1 ;;
  card) run sh-$n.p2 60 bin/wa --net $f:$l --parts 13:5; run sh-$n.p1 60 bin/gg --net $f:$l --budget 2 ;;
  cmp) for x in cpu p2; do cmp -s sh-$n.$x sh-$n.p1 && echo "$n ($l), $x: 48 games the same as program 1's" || echo "$n ($l), $x: NOT THE SAME"; done ;;
esac; done < cuda/shapes.txt
echo "shapes $1 done"
