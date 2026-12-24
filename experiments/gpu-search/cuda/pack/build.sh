#!/bin/bash
# Builds bin/new and bin/old. Uses no card. NVCC and ARCH may be set from outside.
cd "$(dirname "$0")"; mkdir -p bin; rm -f bin/new bin/old
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}; ARCH=${ARCH:-sm_120}
one() { (cd $1 && $NVCC -arch=$ARCH -w -std=c++17 -O3 -DNETW=0 --fmad=false -DRG_SMALL cuda/rdsearch.cu -o ../bin/$1) > bin/$1.log 2>&1; [ -x bin/$1 ] && echo "built $1" || { echo "FAILED $1"; tail -5 bin/$1.log; }; }
s=$SECONDS; one new & [ -n "$ONE" ] && wait; one old & wait; echo "$((SECONDS - s)) s"
[ -x bin/new ] && [ -x bin/old ]
