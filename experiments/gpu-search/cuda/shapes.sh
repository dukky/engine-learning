#!/bin/bash
# Nets of other shapes in program 2 (-DNW_ANY=1) against program 1's general code, on the CPU stand-ins: whole games must be the same. cuda/shapes.sh NAME LAYOUT FILE ...
cd "$(dirname "$0")/.."; C="${CXX:-g++} -std=c++17 -O3 -w -ffp-contract=off -DNETW=0 -DNF_GENERAL -DGPU_EMU"; T="-DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096"; G=${STARTS:-$HOME/agent-runs/gpu-search-speed/day2/starts40k.bin}
[ -e bin/e1 ] || $C $T -x c++ cuda/rdsearch.cu -o bin/e1 || exit 1
$C $T -fno-strict-aliasing -DGPU_WARP -DRG_WARPGAME -DNF_CHEAP=1 -DNW_ANY=1 -DW_APART -DW_GROUPS=16 -DW_MGROUPS=8 -x c++ cuda/rdsearch.cu -o bin/ea || exit 1
$C port/layoutfile.cpp -o bin/layoutfile || exit 1
A="tt=0 tt8=4096 cont=14 corr=12 keep=7 eval=13"
while [ $# -ge 3 ]; do n=$1 l=$2 f=$3; shift 3; rm -f sh1 sh2
  timeout 900 bin/e1 --net $f:$l --starts $G --nodes 300 --lanes 32 --games 32 --dump sh1 --a "$A" > sh1.out 2>&1
  timeout 900 bin/ea --net $f:$l --starts $G --nodes 300 --lanes 32 --games 32 --dump sh2 --slots 8 --slice 20 --parts 2:1 --a "$A" > sh2.out 2>&1
  if [ -s sh1 ] && cmp -s sh1 sh2; then echo "$n ($l): 32 whole games the same, $(stat -c %s sh1) bytes"; else echo "$n ($l): NOT THE SAME; $(tail -1 sh1.out | cut -c1-90) / $(tail -1 sh2.out | cut -c1-90)"; fi; done
