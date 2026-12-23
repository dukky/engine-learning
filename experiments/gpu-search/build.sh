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
# trained-net builds: a GPU/CPU program and a player library per width
for w in ${REAL_WIDTHS:-64 128 256 512 768 1024}; do
  f="-std=c++17 -O3 -mcpu=native -DNETW=$w -DREAL_NET -ObjC++ -framework Metal -framework Foundation"
  clang++ $f -fobjc-arc "$PWD/search_main.mm" -o bin/search_n$w
  clang++ $f -dynamiclib player.mm -o bin/player_n$w.dylib
done
clang++ -std=c++17 -O3 -ObjC++ -framework Foundation netcheck.mm -o bin/netcheck
