#!/bin/bash
# build.sh check|warp|card RULES [NAME] [ORDER.json]     RULES: rustduck or toy (rules/RULES.rs). Extra compiler flags in DEFS.
#   check  bin/check-NAME: the recursive form against the state machine, one game at a time
#   warp   bin/warp-NAME: the card's program on a CPU, 32 threads a warp in shuffled order
#   card   bin/card-NAME: for the card (nvcc)        hand  bin/hand-NAME: the hand-written program with the same flags
set -e
cd "$(dirname "$0")"; what=$1; rules=$2; name=${3:-$2}; order=$4; g=gen/$name; mkdir -p bin $g
[ $what = hand ] || { python3 rulec.py rules/$rules.rs $g ${order:+--order $order} ${DUP:+--dup $DUP} ${GROUP:+--group $GROUP} --report; python3 patch_program.py $g/program.cu; }
C="${CXX:-g++} -std=c++17 -w -ffp-contract=off -fno-strict-aliasing"; I="-I$g -I. -I../gpu-search/cuda"
case $what in
  check) $C -O3 -march=native $DEFS $I check.cpp -o bin/check-$name ;;
  warp) $C -O2 -march=native -DNETW=0 -DGPU_EMU -DGPU_WARP -DW_APART $DEFS $I -x c++ $g/program.cu -o bin/warp-$name ;;
  card) (ulimit -v ${VMEM:-7000000}; ${NVCC:-nvcc} -arch=${ARCH:-sm_61} -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL -Xptxas -v $DEFS $I $g/program.cu -o bin/card-$name 2> $g/nvcc.log) || { grep -v "^ptxas info" $g/nvcc.log | head -30; exit 1; } ;;
  hand) (ulimit -v ${VMEM:-7000000}; ${NVCC:-nvcc} -arch=${ARCH:-sm_61} -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL -Xptxas -v $DEFS ../gpu-search/cuda/rdsearch.cu -o bin/hand-$name 2> bin/hand-$name.log) ;;
esac
