#!/bin/sh
# commit-check: ~40 min on 2 CPU threads; the node multiplier at which the prototype with Rustduck's own net is
# level with Rustduck, and its blunder rate there. It decides the floor figure in games an hour.
cd "$(dirname "$0")"
F=all,hist,keep,part
while kill -0 "${1:-0}" 2>/dev/null && [ -n "$1" ]; do sleep 20; done
m() { nice ./bin/search_w0 --selfplay --adjudicate --open-plies 8 --cpu 2 --plies 300 "$@"; }
for p in "1000 1500 400" "1000 2000 400" "5000 15000 200" "5000 25000 150" "1000 3000 300"; do
  set -- $p
  echo "rustduck@$1 vs prototype@$2: $(m --paired --rustduck-full --against-eval --seed 51 --n $3 --nodes $1 --opp-nodes $2 \
    --opp-features $F 2>&1 | grep score)" | tee -a bin/level.log
done
for n in 2000 15000; do
  echo "prototype with Rustduck's net, nodes=$n: $(m --rustduck-eval --features $F --seed 77 --n 100 --nodes $n --judge 50000 \
    --judge-games 100 2>&1 | grep -E 'plies a game|judged' | tr '\n' ' ')" | tee -a bin/level.log
done
