#!/bin/bash
# The program that tunes the net's last layer (cuda/rdlast.h): last_build.sh emu | cuda. The caps on memory are cuda/rds.sh's.
cd "$(dirname "$0")/.."; mkdir -p bin
F="-DRG_WARPGAME -DNF_CHEAP=1 -DRG_MATCH -DRG_TUNE -DRG_LAST -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096"
case $1 in
  emu) CXX="${CXX:-c++}" TAG=_last DEFS="$F -O3 -fno-strict-aliasing" cuda/build.sh game rds ;;
  cuda) ulimit -v 6000000; ${NVCC:-nvcc} -arch=${ARCH:-sm_61} -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL $F -DW_GROUPS=16 -DW_MGROUPS=8 cuda/rdsearch.cu -o bin/last ;;
  *) echo "emu or cuda"; exit 2 ;;
esac
