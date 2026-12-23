#!/bin/sh
# Strength of feature sets at equal nodes (CPU, 2 threads; the GPU searches the same trees), with Rustduck's
# net on both sides: against the plain search and against Rustduck's full search.
# usage: strength.sh PAIRS NODES LOG set...    (each set: a --features list)
cd "$(dirname "$0")"; n=$1; nodes=$2; log=$3; shift 3
m() { ./bin/search_w0 --selfplay --paired --against-eval --adjudicate --open-plies 8 --seed 41 --cpu 2 \
        --n $n --nodes $nodes --plies 300 "$@"; }
for f in "$@"; do
  [ "$f" = none ] || echo "$f vs plain: $(m --rustduck-eval --features $f --opp-features none | grep -E 'wins|score' | tr '\n' ' ')" | tee -a $log
  # reported from the full search's side
  echo "full vs $f: $(m --rustduck-full --opp-features $f | grep -E 'wins|score' | tr '\n' ' ')" | tee -a $log
done
