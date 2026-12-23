#!/bin/bash
# t8.sh PROGRAM "budgets" [lanes]: exactness on the card, then speed by budget, in one hold of the lock
cd "$(dirname "$0")/.."
exec 9> card.lock; flock 9; date -u
for r in ${R:-rslong:1500 rs1k:2048 rs5k:512 rsfull:128}; do timeout 60 bin/$1 --net bin/rustduck.nnue --ref bin/desk/${r%:*}.ref --lanes ${r#*:} --budget ${2%% *} | grep -E "IDENT|DIFF"; done
for b in $2; do for l in ${3:-24000}; do
  timeout 60 bin/$1 --net bin/rustduck.nnue --starts bin/desk/starts.bin --nodes ${N:-1000} --lanes $l --budget $b --seconds 8 --a "${P:-keep=7}" | grep RESULT |
    sed -E "s/RESULT lanes=([0-9]*).*mnps=([0-9.]*).*evals_node=([0-9.]*) fill=([0-9.]*).*overflows=([0-9]*).*/\2 M nodes\/s  $1 lanes \1 budget $b fill \4 evals \3 overflows \5/"; done; done
echo TDONE
