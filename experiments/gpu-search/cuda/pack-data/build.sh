#!/bin/bash
# Builds the generator, the converter and the replay check. Uses no card. NVCC and ARCH may be set from outside.
cd "$(dirname "$0")"; mkdir -p bin; rm -f bin/generate bin/dgconvert bin/datacheck
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}; ARCH=${ARCH:-sm_120}; s=$SECONDS
(cd src && $NVCC -arch=$ARCH -w -std=c++17 -O3 -DNETW=0 --fmad=false -DRG_SMALL cuda/rdsearch.cu -o ../bin/generate) > bin/generate.log 2>&1
(cd src && g++ -std=c++17 -O3 -ffp-contract=off -w port/dgconvert.cpp -o ../bin/dgconvert) > bin/dgconvert.log 2>&1
(cd src && g++ -std=c++17 -O3 -ffp-contract=off -w port/datacheck.cpp -o ../bin/datacheck -ldl -lpthread) > bin/datacheck.log 2>&1
rc=0; for p in generate dgconvert datacheck; do [ -x bin/$p ] && echo "built $p" || { echo "FAILED $p"; tail -5 bin/$p.log; rc=1; }; done
if RD_BRIDGE=data/rustduck_bridge.so bin/datacheck replay data/sample.rdg 3; then echo "the replay check works here"; else echo "FAILED: the replay check does not run here (the run itself does not need it)"; fi
echo "$((SECONDS - s)) s"; exit $rc
