#!/bin/bash
# The whole check of step 3 on the CPU stand-in, threads apart, three processes: every reference file, then 500 whole games of a tune, which the engine repeats.
cd "$(dirname "$0")/.."; G=${STARTS:-$HOME/agent-runs/gpu-search-speed/day2/starts40k.bin}; N=${NET:-$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue}
[ -e bin/ekm ] || ${CXX:-g++} -std=c++17 -O3 -w -DGPU_EMU -DGPU_WARP -DRG_WARPGAME -DNF_GENERAL -DNF_CHEAP=1 -DW_APART -DW_GROUPS=16 -DW_MGROUPS=8 -DNETW=0 -fno-strict-aliasing -ffp-contract=off \
  -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096 -DRG_MATCH -DRG_SHARE -DRG_TUNE -x c++ cuda/rdsearch.cu -o bin/ekm
( cuda/v11exact.sh ek k5k k; cuda/v11exact.sh ek k25k k ) &
( cuda/v11exact.sh es s5k s; cuda/v11exact.sh es s25k s ) &
( rm -f st.log st.dump; bin/ekm --net $N:a+skip --starts $G --lanes 128 --slots 8 --slice 20 --parts 2:1 --a "tt=0 tt8=4096 cont=14 corr=12 keep=7 eval=13 nodes=500" --tune log=st.log,iterations=40,pairs=8,skip=0,dump=st.dump,dumped=500 > st.out 2>&1
  F=tt8=32768,ways=8,cont=16384,corr=12; echo "whole games: $(RD_BRIDGE=$PWD/bin/liblab.so bin/tunereplay st.dump 500 $F 500 $F 500 | tail -1)" | tee -a exact.txt
  cuda/v11exact.sh ekm ksets k; cuda/v11exact.sh ekm kclock k; cuda/v11exact.sh ef f5k f; cuda/v11exact.sh ef f25k f ) &
wait; echo ALL-DONE >> exact.txt
