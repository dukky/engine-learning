#!/bin/sh
# Builds the experiment programs (clang++ + Metal framework, no other dependencies).
set -e
cd "$(dirname "$0")"
mkdir -p bin
clang++ -std=c++17 -O3 -ObjC++ -framework Metal -framework Foundation perft_main.mm -o bin/perft
# one search binary per net width (0 = no net), two compiles at a time
printf '%s\n' 0 128 512 1024 | xargs -P 2 -I{} clang++ -std=c++17 -O3 -mcpu=native -DNETW={} -ObjC++ -framework Metal -framework Foundation search_main.mm -o bin/search_w{}
