#!/bin/sh
# The simulator. The net: ../gpu-search/bin/rustduck.nnue (engine e9f66702).
set -e
cd "$(dirname "$0")"; mkdir -p bin
clang++ -std=c++17 -O3 -mcpu=native -ffp-contract=off sim.cpp -o bin/sim
clang++ -std=c++17 -O3 -ffast-math -mcpu=native -ffp-contract=off adapt.cpp -o bin/adapt
clang++ -std=c++17 -O3 -ffast-math -mcpu=native -ffp-contract=off amatch.cpp -o bin/amatch
clang++ -std=c++17 -O3 -ffast-math -mcpu=native -ffp-contract=off nettest.cpp -o bin/nettest
clang++ -std=c++17 -O3 -ffast-math -mcpu=native -ffp-contract=off gmatch.cpp -o bin/gmatch
clang++ -std=c++17 -O3 -mcpu=native -ffp-contract=off labelcheck.cpp -o bin/labelcheck
