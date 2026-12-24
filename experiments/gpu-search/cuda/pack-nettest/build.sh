#!/bin/bash
# Builds bin/nettest. Uses no card. NVCC and ARCH (sm_61 for a GTX 1080 Ti) may be set from outside.
cd "$(dirname "$0")"; mkdir -p bin; rm -f bin/nettest
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}; ARCH=${ARCH:-sm_120}; s=$SECONDS
(cd src && $NVCC -arch=$ARCH -w -std=c++17 -O3 -DNETW=0 --fmad=false -DRG_SMALL -DNF_TEST cuda/rdsearch.cu -o ../bin/nettest) > bin/nettest.log 2>&1
[ -x bin/nettest ] && echo "built nettest for $ARCH in $((SECONDS - s)) s" || { echo FAILED; tail -5 bin/nettest.log; exit 1; }
