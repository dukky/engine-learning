#!/bin/bash
# The programs of release 1.1's search for the card, one compile at a time (cuda/rds.sh's caps): cuda/v11card.sh [NAME...]
cd "$(dirname "$0")/.."; mkdir -p bin; export PATH=${CUDA:-$HOME/cuda-12.8}/bin:$PATH; ulimit -v 6000000; exec 8> build.lock; flock 8
T="-DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096"; W="-DRG_WARPGAME -DNF_CHEAP=1 -DW_GROUPS=16 -DW_MGROUPS=8"; M="-DRG_MATCH -DRG_SHARE -DRG_TUNE"
one() { local n=$1; shift; [ -n "$ONLY" ] && [[ " $ONLY " != *" $n "* ]] && return; local s=$(date +%s); rm -f bin/$n
  timeout 240 nice -n 19 taskset -c 8-9 nvcc -arch=${ARCH:-sm_61} -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL -Xptxas -v "$@" cuda/rdsearch.cu -o bin/$n > build-$n.err 2>&1
  echo "$n rc $? $(($(date +%s) - s)) s $(grep -A3 'warp_k\|net_k' build-$n.err | grep -oE '[0-9]+ registers|[0-9]+ bytes smem' | tr '\n' ' ') $(grep -i ' error' build-$n.err | head -2)"; }
ONLY="$*"
one wk $W $T; one ws $W -DRG_SMALL; one wt $W $T $M      # program 2: one player of 444 KB, the small player, a tune
one gk -DNF_CHEAP=5 $T; one gs -DNF_CHEAP=5 -DRG_SMALL; one gt -DNF_CHEAP=5 $T $M  # program 1
one wa $W $T -DNW_ANY=1; one gg $T  # nets of any shape: program 2 and program 1
one wkp $W $T -DRG_WPROF -DRG_WSUB; one wsp $W -DRG_SMALL -DRG_WPROF -DRG_WSUB  # where the cycles go
one n19 ${W/-DW_GROUPS/-DW_WARPS=19 -DW_GROUPS} $T; one n24 ${W/-DW_GROUPS/-DW_WARPS=24 -DW_GROUPS} $T; one ns16 $W $T -DNW_SLOTS=16  # idea B: more warps a processor; more plies' accumulators kept
one f0c2 $W $T -DNW_FAR=0 -DNW_CLIP=2; one f4c2 $W $T -DNW_CLIP=2; one f0c6 $W $T -DNW_FAR=0 -DNW_CLIP=6; one f0c14 $W $T -DNW_FAR=0; one f4c14 $W $T; one f8c14 $W $T -DNW_FAR=8
one s0c2 $W -DRG_SMALL -DNW_FAR=0 -DNW_CLIP=2; one s4c14 $W -DRG_SMALL  # accumulators kept by king block; bias and count
