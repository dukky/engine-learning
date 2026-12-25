#!/bin/bash
# one-build.sh NAME FLAGS...: rdsearch for the card into bin/NAME, on the desktop: one build at a time, two CPUs, at most 4 GB, registers printed.
cd "$(dirname "$0")/.." || exit 1; n=$1; shift
export PATH=$HOME/cuda-12.8/bin:$PATH:/usr/lib/wsl/lib
mkdir -p bin; rm -f bin/$n; ulimit -v 4000000
timeout 400 nice -n 19 taskset -c 4,5 nvcc -arch=sm_61 -w -std=c++17 -O3 -DNETW=0 --fmad=false -Xptxas -v "$@" cuda/rdsearch.cu -o bin/$n > bin/$n.log 2>&1
[ -x bin/$n ] || { echo "FAILED $n"; grep -E "rror|emory|illed" bin/$n.log | head; exit 1; }
for k in step_k net_k own_k; do echo "$n $k: $(grep -A4 "Compiling.*[0-9]${k}" bin/$n.log | grep -oE 'Used [0-9]+ registers|[0-9]+ bytes spill (stores|loads)|[0-9]+ bytes smem|[0-9]+ bytes cumulative' | tr '\n' ' ')"; done
