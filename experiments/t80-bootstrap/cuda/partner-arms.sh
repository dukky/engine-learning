#!/bin/bash
# Value nets that make up for the NNUE's errors: rules in ../vnet-RULES.md ("Partner nets"). partner-arms.sh K05 K10 K186 ...
# One arm is about 2 minutes of the card. Finished arms are skipped, so the same command goes on after a stop.
# SEED: 1 if not set.  DATA: folder with K05.bin, K05-val.bin and so on (`mcts_uci relabel`); INIT: own-B-long-quiet.bin; OUT; TRAINER, TRAINER_SHA.
set -euo pipefail
: "${DATA:?}" "${INIT:?}" "${OUT:?}" "${TRAINER:?}" "${TRAINER_SHA:?}"
here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$OUT"
echo "$TRAINER_SHA  $TRAINER" | sha256sum -c --quiet
run() { # net, net to start from, trainer arguments
  local net=$1 from=$2; shift 2
  nice -n 19 taskset -c 4-7 "$TRAINER" train --data "$DATA/$arm.bin" --val "$DATA/$arm-val.bin" --out "$net" --init "$from" --hidden 512 --buckets 8 \
    --king-buckets kb16m-s4 --factorise --head pairwise --batch 16384 --threads 2 --lambda 0 --half --seed "${SEED:-1}" --shuffle-buffer 16777216 --loader-threads 0 "$@" > "${net%.bin}.log" 2>&1
  grep '^epoch' "${net%.bin}.log" | tail -1
}
for arm in "$@"; do
  [ ! -e "$OUT/own-$arm.bin" ] || { echo "own-$arm is finished"; continue; }
  [ "$(df -Pk "$OUT" | awk 'NR == 2 { print int($4 / 1048576) }')" -ge 25 ] || { echo "disk below the floor"; exit 1; }
  n=$(($(stat -L -c %s "$DATA/$arm.bin") / 32))
  [ "$n" -ge 100000000 ] || { echo "$arm: only $n positions, not trained"; exit 1; }  # (29 December: the size of a link was taken for the file's)
  run "$OUT/$arm-tune.bin" "$INIT" --epochs 1 --epoch-size "$n" --lr 2e-4 --lr-end 1e-6
  run "$OUT/$arm-grid.bin" "$OUT/$arm-tune.bin" --epochs 2 --epoch-size 50000000 --lr 1e-5 --lr-end 1e-6 --ft-step 4
  python3 "$here/pack8.py" "$OUT/$arm-grid.bin" "$OUT/own-$arm.bin.part" 512; mv "$OUT/own-$arm.bin.part" "$OUT/own-$arm.bin"
done
echo "PARTNER ARMS OVER"
