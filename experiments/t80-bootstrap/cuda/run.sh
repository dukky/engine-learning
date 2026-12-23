#!/bin/bash
# One training run (or BENCH=1: a speed test) under the GPU lock. Usage: run.sh NAME [train2.py arguments]
set -euo pipefail
: "${DATA:?}" "${OUT:?}" "${PY_DIR:?}" "${CUDA_LIB:?}" "${LOCK:?}"
name=$1; shift; mkdir -p "$OUT"; cd "$(dirname "$0")/.."
[ -x target/release/convert ] || { echo "build first: cargo build --release"; exit 1; }
[ "$(df --output=avail -BG "$OUT" | tail -1 | tr -dc 0-9)" -ge "${MIN_FREE_GB:-22}" ] || { echo "disk below the floor"; exit 1; }
exec 9>"$LOCK"
export PYTHONPATH="$PY_DIR" LD_LIBRARY_PATH="$CUDA_LIB" UNPACK_THREADS=${UNPACK_THREADS:-3}
common=(--pack "$DATA/pack0,$DATA/pack" --val "${VAL:-$DATA/val200k.w}" --device cuda --out "$OUT/$name.mcn")
if [ "${BENCH:-0}" = 1 ]; then
  flock -n 9 || { echo "GPU lock taken"; exit 1; }
  exec nice -n 10 python3 train2.py "${common[@]}" "$@" --steps 200 --bench
fi
flock 9
# FAST=1: policy nets with fine inputs through the hand-written kernels (policy/README.md), same arguments and files
t=train2.py; if [ "${FAST:-0}" = 1 ]; then t=cuda/policy/train_policy.py; cuda/policy/build.sh; fi
nice -n 10 python3 $t "${common[@]}" --input-layer rows "$@" > "$OUT/$name.log" 2>&1
tail -2 "$OUT/$name.log"
