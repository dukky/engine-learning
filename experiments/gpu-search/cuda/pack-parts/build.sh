#!/bin/bash
# Makes the pack on the machine with the sources (no card needed): build.sh OLD_PACK OUT. OLD_PACK: the pack of 25 December (cuda/pack-cheap), whose programs s5 and
# c5, data and libraries are taken over. ARCH: sm_120 for an RTX 5090. The caps are cuda/rds.sh's.
set -e; cd "$(dirname "$0")/../.."; old=$1; out=$2; NVCC=${NVCC:-nvcc}; ARCH=${ARCH:-sm_120}
mkdir -p $out/bin; cp -r $old/lib $old/data $out/; cp cuda/pack-parts/run.sh $out/; cat COMMIT > $out/VERSION 2>/dev/null || echo "gpu-warp" > $out/VERSION
B="-arch=$ARCH -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL"; T="-DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096"; P="-DRG_WARPGAME -DNF_CHEAP=1 -DW_GROUPS=16 -DW_MGROUPS=8"
one() { local n=$1; shift; (ulimit -v 6000000; timeout 400 nice -n 19 $NVCC $B "$@" cuda/rdsearch.cu -o $out/bin/$n) 2>&1 | grep -i "error" | head -5; [ -x $out/bin/$n ] && echo "built $n" || { echo "FAILED $n"; exit 1; }; }
if [ "$ARCH" = sm_120 ]; then cp $old/bin/s5 $old/bin/c5 $out/bin/; else one s5 -DNF_CHEAP=5 -DRG_SMALL; one c5 -DNF_CHEAP=5 $T; fi
M="-DRG_MATCH -DRG_SHARE -DRG_TUNE"
one parts $P $T; one partss $P -DRG_SMALL; one partst $P $T $M; one t5 -DNF_CHEAP=5 $T $M  # ..t: a tune's
for f in "${@:3}"; do cp $f $out/data/; done
ls -la $out/bin $out/data; du -sh $out
