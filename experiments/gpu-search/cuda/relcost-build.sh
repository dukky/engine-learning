#!/bin/bash
# The four programs of cuda/relcost.sh, a tune's program (two players of 444 KB, 25,000 nodes): r0 as today, r1 finds the changed relations, r256 and r512 also add that many columns. Card, then CPU stand-in, one core.
cd "$(dirname "$0")/.."; mkdir -p bin; export PATH=$HOME/cuda-12.8/bin:$PATH; r="nice -n 19 taskset -c ${CORE:-3}"
T="-DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096 -DRG_MATCH -DRG_SHARE -DRG_TUNE"; W="-DRG_WARPGAME -DNF_CHEAP=1 -DW_GROUPS=16 -DW_MGROUPS=8 -DNF_GENERAL -DNETW=0"
for m in 0 1 256 512; do x=""; [ $m = 0 ] || x=-DNW_REL=$m
  (ulimit -v 7000000; $r nvcc -arch=sm_61 -w -std=c++17 -O3 --fmad=false -Xptxas -v $W $T $x cuda/rdsearch.cu -o bin/r$m > build-r$m.err 2>&1); echo "r$m rc $? $(grep -A4 warp_k build-r$m.err | grep -oE '[0-9]+ registers|[0-9]+ bytes (smem|spill stores)' | tr '\n' ' ') $(grep -i ' error' build-r$m.err | head -2)"
  $r g++ -std=c++17 -O3 -w -DGPU_EMU -DGPU_WARP -DW_APART -fno-strict-aliasing -ffp-contract=off $W $T $x -x c++ cuda/rdsearch.cu -o bin/e$m; echo "stand-in e$m rc $?"
done; echo BUILDS-DONE
