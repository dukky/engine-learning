#!/bin/bash
# The search of release 1.1: engines, references and the CPU stand-ins with threads that run apart. cuda/v11.sh RUSTDUCK_REPO   (in gpu-search/, Linux; no card)
cd "$(dirname "$0")/.."; R=$1; mkdir -p bin refs; export RUSTFLAGS="-C target-cpu=native"; C="${CXX:-g++} -std=c++17 -O3 -w"
[ -e bin/libsmall.so ] || { FEATURES=tune ./build_rustduck.sh $R ${SMALL:-origin/small-tables-v11} > b1.log 2>&1 && cp bin/librustduck_bridge.dylib bin/libsmall.so || { tail -5 b1.log; exit 1; }; }
[ -e bin/liblab.so ] || gamemem/build_lab.sh $R v1.1 > b2.log 2>&1 || { tail -30 b2.log; exit 1; }
$C port/enginerefs.cpp -o bin/enginerefs -ldl && $C port/tunereplay.cpp -o bin/tunereplay -ldl || exit 1
K=tt8=32768,ways=8,cont=16384,corr=12  # the 444 KB player as gamemem/memlab.rs names it
ref() { local n=$1; shift; [ -s refs/$n.ref ] || echo "$n: $(bin/enginerefs refs/$n.ref "$@")"; }
export RD_BRIDGE=$PWD/bin/libsmall.so
ref s5k --small 1 --n 2000 --nodes 5000 --seed 1101; ref s25k --small 1 --n 2000 --nodes 25000 --seed 1102; ref f5k --n 1000 --nodes 5000 --seed 1103; ref f25k --n 300 --nodes 25000 --seed 1104
export RD_BRIDGE=$PWD/bin/liblab.so
RD_MEM=$K ref k5k --n 2000 --nodes 5000 --seed 1105; RD_MEM=$K ref k25k --n 2000 --nodes 25000 --seed 1106; RD_MEM=$K ref ksets --n 1000 --nodes 5000 --sets 8 --seed 1107
RD_MEM=$K ref kclock --n 300 --clock 1 --nodes 1100000 --seed 1108; RD_MEM=$K ref k2k --n 200 --nodes 2000 --seed 1109; ref ls --n 200 --nodes 2000 --seed 1110 --small 0
sum() { sha256sum refs/*.ref | cut -c1-16,65-; }; sum
G="-DGPU_EMU -DGPU_WARP -DRG_WARPGAME -DNF_GENERAL -DNF_CHEAP=1 -DW_APART -DW_GROUPS=16 -DW_MGROUPS=8 -DNETW=0 -fno-strict-aliasing -ffp-contract=off -x c++"; T="-DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096"
$C $G $T cuda/rdsearch.cu -o bin/ek & $C $G -DRG_SMALL cuda/rdsearch.cu -o bin/es & wait; $C $G $T -DRG_TUNE -DRG_MATCH -DRG_SHARE cuda/rdsearch.cu -o bin/ekm; $C $G cuda/rdsearch.cu -o bin/ef; ls -la bin | awk '{print $5, $9}'
