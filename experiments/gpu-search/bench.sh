#!/bin/sh
# Interleaved CPU (2 threads) / GPU nodes/s at each net width, round after round until the time is up.
# usage: bench.sh [seconds] [log]    (run ./build.sh first)
cd "$(dirname "$0")"; T=${1:-540}; LOG=${2:-bin/bench.log}; end=$(($(date +%s) + T)); start=$(date +%s); r=0
while [ $(date +%s) -lt $end ]; do
  r=$((r + 1))
  for w in 0 128 512 1024; do
    lanes=4096; [ $w = 0 ] && lanes=16384
    for side in cpu gpu; do
      [ $(date +%s) -lt $end ] || break 3
      if [ $side = cpu ]; then a="--cpu 2"; else a="--gpu --lanes $lanes --target 12"; fi
      line=$(./bin/search_w$w --n 65536 --nodes 1000 --seed 21 $a | grep -E '^(cpu|gpu)')
      echo "round $r t=$(($(date +%s) - start)) w=$w $line" >> "$LOG"
    done
  done
done
