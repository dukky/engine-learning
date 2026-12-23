#!/bin/sh
# Builds the experiment programs (clang++ + Metal framework, no other dependencies).
set -e
cd "$(dirname "$0")"
mkdir -p bin/kernels
cp chess.h search.h net.h kernels.metal bin/kernels/
clang++ -std=c++17 -O3 -ObjC++ -framework Metal -framework Foundation perft_main.mm -o bin/perft
# one search binary per net width (0 = no net), one compile at a time by default
printf '%s\n' 0 128 512 1024 1536 | xargs -P "${BUILD_JOBS:-1}" -I{} clang++ -std=c++17 -O3 -mcpu=native -DNETW={} -ObjC++ -fobjc-arc -framework Metal -framework Foundation "$PWD/search_main.mm" -o bin/search_w{}
# net-only rates, one binary per width
for w in 128 512 1024 1536; do
  clang++ -std=c++17 -O3 -mcpu=native -DNETW=$w -ObjC++ -fobjc-arc -framework Metal -framework Foundation netbench.mm -o bin/netbench_w$w
done
