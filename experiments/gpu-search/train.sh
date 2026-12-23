#!/bin/sh
# Trains one plain (768 -> W)x2 -> 8 net per width with Rustduck's Metal trainer: same data, same recipe,
# same seed. usage: train.sh /path/to/rustduck /path/to/data width...
# The data are self-play records; validation files are only reported on, never trained on.
set -e
repo=$1; data=$2; shift 2
cd "$(dirname "$0")"; mkdir -p bin/nets
trainer=$PWD/bin/nnue-trainer-metal
[ -x "$trainer" ] || swiftc -O -swift-version 5 -framework Metal "$repo/tools/nnue-trainer-metal/main.swift" \
  "$repo/tools/nnue-trainer-metal/kernels.swift" -o "$trainer"
for w in "$@"; do
  "$trainer" train --data "$data/fix/s14x2.bin" --data "$data/fix/s15x2.bin" --data "$data/fix/s16x2.bin" \
    --data "$data/fix/s17x2.bin" --val "$data/val-current.bin" --out "bin/nets/w$w.bin" --hidden "$w" \
    --buckets 8 --epochs 16 --epoch-size 25000000 --lr 1e-3 --lr-end 1e-5 --lambda 0.5 --seed 1 --mirror \
    --keep-best > "bin/nets/w$w.log" 2>&1
  grep -E "^epoch 16 |keep-best" "bin/nets/w$w.log"
done
