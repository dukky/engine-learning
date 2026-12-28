#!/bin/bash
# build.sh check|warp|card RULES [NAME] [ORDER.json]     RULES: rustduck or toy (rules/RULES.rs). Extra compiler flags in DEFS.
#   check  bin/check-NAME: the recursive form against the state machine, one game at a time
#   stand  bin/stand-NAME: the staged program on a CPU, threads apart, each step in shuffled order; PLAYER: k (444 KB, default), s (small), t (444 KB, a tune: two sets of values a game)
#   staged bin/staged-NAME: the same for the card. WENT: counts of a recorded search (check --count), ORDER2: order of the staged steps
#   warp   bin/warp-NAME: the card's program on a CPU, 32 threads a warp in shuffled order
#   card   bin/card-NAME: for the card (nvcc)        hand  bin/hand-NAME: the hand-written program with the same flags
set -e
cd "$(dirname "$0")"; what=$1; rules=$2; name=${3:-$2}; order=$4; g=gen/$name; mkdir -p bin $g
[ $what = hand ] || { python3 rulec.py ${RULES:-rules/$rules.rs} $g ${order:+--order $order} ${DUP:+--dup $DUP} ${GROUP:+--group $GROUP} ${STAGED:+--staged} ${DEAR:+--dear $DEAR} ${FOLD:+--fold $FOLD} ${LAND:+--land $LAND} ${RARE:+--rare $RARE} ${OPS:+--ops $OPS} ${WENT:+--went $WENT} ${ORDER2:+--order2 $ORDER2} --report; python3 patch_program.py $g/program.cu; [ -z "$STAGED" ] || python3 patch_staged.py $g; }
P="-DRG_WARPGAME -DNF_GENERAL -DNF_CHEAP=1 -DW_GROUPS=${WG:-16} -DW_MGROUPS=${MG:-8} -DNETW=0"; T="-DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096"
case ${PLAYER:-k} in k) P="$P $T";; s) P="$P -DRG_SMALL";; t) P="$P $T -DRG_TUNE -DRG_MATCH -DRG_SHARE";; esac
C="${CXX:-g++} -std=c++17 -w -ffp-contract=off -fno-strict-aliasing"; I="-I$g -I. -I../gpu-search/cuda"
case $what in
  stand) $C -O2 -DGPU_EMU -DGPU_WARP -DW_APART $P $DEFS $I -x c++ $g/staged.cu -o bin/stand-$name ;;
  staged) (ulimit -v ${VMEM:-7000000}; ${NVCC:-nvcc} -arch=${ARCH:-sm_61} -w -std=c++17 -O3 --fmad=false -Xptxas -v $P $DEFS $I $g/staged.cu -o bin/staged-$name 2> $g/nvcc.log) || { grep -v "^ptxas info" $g/nvcc.log | head -30; exit 1; } ;;
  check) $C -O3 -march=native $DEFS $I check.cpp -o bin/check-$name ;;
  warp) $C -O2 -march=native -DNETW=0 -DGPU_EMU -DGPU_WARP -DW_APART $DEFS $I -x c++ $g/program.cu -o bin/warp-$name ;;
  card) (ulimit -v ${VMEM:-7000000}; ${NVCC:-nvcc} -arch=${ARCH:-sm_61} -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL -Xptxas -v $DEFS $I $g/program.cu -o bin/card-$name 2> $g/nvcc.log) || { grep -v "^ptxas info" $g/nvcc.log | head -30; exit 1; } ;;
  hand) (ulimit -v ${VMEM:-7000000}; ${NVCC:-nvcc} -arch=${ARCH:-sm_61} -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL -Xptxas -v $DEFS ../gpu-search/cuda/rdsearch.cu -o bin/hand-$name 2> bin/hand-$name.log) ;;
esac
