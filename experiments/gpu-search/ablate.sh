#!/bin/sh
# Each feature's worth inside the full set: the set without it, against the plain search and Rustduck.
cd "$(dirname "$0")"
for drop in ${@:-tt order null lmr rfp qsee asp lmp fut seep}; do
  set=$(echo tt order null lmr rfp qsee asp lmp fut seep | tr ' ' '\n' | grep -v "^$drop\$" | paste -sd, -)
  echo "without $drop: $(./bin/search_w0 --selfplay --paired --against-eval --adjudicate --open-plies 8 --seed 41 \
    --cpu 2 --n 600 --nodes 2000 --plies 300 --rustduck-full --opp-features $set | grep score)" | tee -a bin/ablate.log
done
