#!/bin/sh
# On the desktop: build rdsearch into bin/$1 with extra compiler flags $2...
cd "$(dirname "$0")/.."
export PATH=$HOME/cuda-12.8/bin:$PATH:/usr/lib/wsl/lib
out=$1; shift
nice -n 19 taskset -c 0,1 nvcc -arch=sm_61 -Wno-deprecated-gpu-targets -std=c++17 -O3 -DNETW=0 --fmad=false "$@" cuda/rdsearch.cu -o bin/$out 2>&1 | grep -E "rror" | head
