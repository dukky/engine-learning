#!/bin/sh
# Builds the experiment programs (clang++ + Metal framework, no other dependencies).
set -e
cd "$(dirname "$0")"
mkdir -p bin
clang++ -std=c++17 -O3 -ObjC++ -framework Metal -framework Foundation perft_main.mm -o bin/perft
clang++ -std=c++17 -O3 -ObjC++ -framework Metal -framework Foundation search_main.mm -o bin/search
