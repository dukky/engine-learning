#!/bin/bash
# the second pack's programs, one compile at a time
cd ~/agent-runs/gpu-warp; export PATH=$HOME/cuda-12.8/bin:$PATH; ulimit -v 6000000; exec 8> build.lock; flock 8; mkdir -p b2
T="-DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096"; P="-DRG_WARPGAME -DNF_CHEAP=1"; G="-DW_GROUPS=16 -DW_MGROUPS=8"; M="-DRG_MATCH -DRG_SHARE -DRG_TUNE"
one() { n=$1; arch=$2; shift 2; s=$(date +%s); rm -f b2/$n; timeout 400 nice -n 19 taskset -c 4,5 nvcc -arch=$arch -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL -Xptxas -v "$@" cuda/rdsearch.cu -o b2/$n > b2/$n.err 2>&1; echo "$n rc $? $(($(date +%s)-s)) s $(grep -A3 warp_k b2/$n.err | grep -oE '[0-9]+ registers.*|[0-9]+ bytes (cumulative|lmem|smem)[^,]*' | tr '\n' ' ') $(grep -i error b2/$n.err | head -2)"; }
one a sm_120 $P $G $T; one at sm_120 $P $G $T $M; one one sm_120 $P $T; one u sm_120 $P $G $T -Xptxas -dlcm=cg; one ut sm_120 $P $G $T $M -Xptxas -dlcm=cg; one chk sm_120 $P $G $T -DW_CHECK; one a61 sm_61 $P $G $T; one at61 sm_61 $P $G $T $M
echo end
