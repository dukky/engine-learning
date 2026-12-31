#!/bin/bash
# writes the pins of rows-0101.sh: run it once, in the folder that will train, after the last change there (build convert first)
cd "$(dirname "$0")/.." || exit 1; E=/mnt/e/mcts-day
sha256sum train.py train2.py train3.py cuda/policy/{train_policy.py,kernels.cu,check4.py,dry4.py,build.sh} cuda/rows-0101.{sh,speed} src/*.rs ../chesscore/src/*.rs target/release/convert > cuda/rows-0101.sha256
packs=$(ls -d $E/old/pack0 $E/old/pack $E/pack2/[1-4] $E/pack3/[12]/[1-4]); for d in $packs; do stat -Lc "%n %s" "$d"/*.pk; done | sha256sum | cut -c1-16 > cuda/rows-0101.data
sha256sum < "$HOME/agent-runs/mcts-policy/val.full" | cut -c1-16 > cuda/rows-0101.val
wc -l cuda/rows-0101.sha256; cat cuda/rows-0101.data cuda/rows-0101.val
