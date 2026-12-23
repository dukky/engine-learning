#!/bin/sh
# Builds the C++ port's exactness test. Needs bin/librustduck_bridge.dylib (../build_rustduck.sh REPO e9f66702).
set -e
cd "$(dirname "$0")/.."; mkdir -p bin
# no contraction: the reduction table must round as Rust computes it
clang++ -std=c++17 -O3 -mcpu=native -ffp-contract=off -ObjC++ -fobjc-arc -framework Foundation "$PWD/port/oracle.mm" -o bin/oracle
