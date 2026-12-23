#!/bin/sh
# One match of a candidate against Rustduck's full search. usage: tune.sh LABEL FEATURES NODES [binary]
cd "$(dirname "$0")"
echo "$1 nodes=$3: $(${4:-./bin/search_w0} --selfplay --paired --against-eval --adjudicate --open-plies 8 --seed 41 \
  --cpu 2 --n ${PAIRS:-600} --nodes $3 --plies 300 --rustduck-full --opp-features $2 | grep score)" | tee -a bin/tune.log
