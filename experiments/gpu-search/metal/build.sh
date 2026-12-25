#!/bin/sh
# Builds bin/rdsearch_metal and copies the sources its kernels are compiled from at run time (an old program must not meet new kernels).
set -e
cd "$(dirname "$0")/.."; mkdir -p bin/metal
cp chess.h port/rd_board.h port/rd_lane.h port/rd_jobs.h metal/prelude.h metal/round.h metal/net.h metal/kernels.metal bin/metal/
clang++ -std=c++17 -O3 -mcpu=native -DNETW=0 -ObjC++ -fobjc-arc -framework Metal -framework Foundation "$PWD/metal/rdsearch.mm" -o bin/rdsearch_metal
