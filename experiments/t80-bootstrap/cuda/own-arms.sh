#!/bin/bash
# GPU arms for the MCTS engine's own value net: own-arms.sh NAME   (A | A-direct | B | B-long | B-data | B-r25 | B-r00 | C). Nothing starts without a name.
# Rules, fixed before the runs: ../vnet-RULES.md. Rerun the same command to resume: finished stages are skipped, an
# interrupted one goes on from its last epoch (C starts again, it is short).
#
#   A         1024 a side, 16 king buckets x 4 material experts, pairwise, 32-32: from scratch on Rustduck's T80 files
#             (Jan, Feb, Apr, May, Jun 2024; quiet positions; 2.0 G samples), then on own32.bin, every kind of position
#             (3 passes, 0.63 G), then on the 8-bit grid the engine stores (0.1 G).
#   A-direct  the same without the first stage: does the big quiet set help at all?
#   B         A at 512 a side.
#   B-long    B with four times the first stage (8.0 G samples) and ONE pass of own32.bin instead of three: in A and in B the
#             held-out loss was lowest after the first pass and rose with the second and third.
#   B-data    B-long's first stage (its net, not trained again), then ONE pass of own32.bin and own32b.bin together (OWN2), streamed.
#   B-r25, B-r00   B-data with the game's result weighing 0.25 or nothing in the second stage's labels instead of 0.5 (the rest is Lc0's Q).
#   C         DROPPED at step 1 (too slow in the search), kept for the record: v1's threat inputs seen from both sides, 512 a side, 32 outputs (train2.py, PyTorch), 100k steps x 4096.
#
# Environment: TRAINER (nnue-trainer-cuda of Rustduck with kb16m-s4 and H1 = 32; TRAINER_SHA its sha256), RFP (folder of the
# t80-*.rfp files), OWN (folder with own32.bin and val32.bin), OUT, LOCK; for C also DATA, PY_DIR, CUDA_LIB (see run.sh).
set -euo pipefail
: "${1:?arm name}" "${OUT:?}" "${LOCK:?}"
name=$1; here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$OUT"
if [ "$name" = C ]; then
  [ ! -e "$OUT/own-C.done" ] || { echo "own-C is finished"; exit 0; }
  VAL="${VAL_W:-$DATA/val200k.w}" "$here/run.sh" own-C --heads 2 --h1 512 --h2 32 --sides 2 --inputs threat --seed "${SEED:-1}" --steps "${STEPS:-100000}" --batch 4096
  touch "$OUT/own-C.done"; exit 0
fi
: "${TRAINER:?}" "${TRAINER_SHA:?}" "${RFP:?}" "${OWN:?}"
case "$name" in A|A-direct) H=1024;; B|B-long|B-data) H=512;; B-r25) H=512; RESULT=0.25;; B-r00) H=512; RESULT=0;; *) echo "unknown arm $name"; exit 1;; esac
echo "$TRAINER_SHA  $TRAINER" | sha256sum -c --quiet
free() { df -Pk "$1" | awk 'NR == 2 { print int($4 / 1048576) }'; }
[ "$(free "$OUT")" -ge "${MIN_FREE_GB:-22}" ] || { echo "disk below the floor"; exit 1; }
# March 2024 and the held-out hour are never training data
shopt -s nullglob; rfp=("$RFP"/t80-2024-0[12456]-*.rfp); [ "${#rfp[@]}" -gt 0 ] || { echo "no t80 files in $RFP"; exit 1; }
quiet=(); for f in "${rfp[@]}"; do quiet+=(--data "$f"); done
n=$(($(wc -c < "$OWN/own32.bin") / 32))
exec 9>"$LOCK"; flock 9
OKLOSS=' val 0\.0[2-5][0-9]* \(quantized 0\.0[2-5]'
[ -z "${RESULT:-}" ] || OKLOSS=' val 0\.0([1-5]|0[2-9])[0-9]* \(quantized 0\.0([1-5]|0[2-9])'  # Q is easier to predict than results
stage() { # name of the stage, name of the net it starts from ("" = scratch), trainer arguments
  local net=$OUT/own-$name-$1.bin from=$2; local start=(); shift 2
  [ ! -e "$net.done" ] || { echo "$net is finished"; return; }
  if [ -e "${net%.bin}.ckpt" ]; then start=(--resume "${net%.bin}.ckpt")
  elif [ -n "$from" ]; then start=(--init "$OUT/own-$name-$from.bin"); fi
  echo "$(date -u +%H:%M) own-$name: $(basename "$net") ${start[*]:-from scratch}"
  ${PREFIX-nice -n 19 taskset -c 4-7} "$TRAINER" train --val "$OWN/val32.bin" --out "$net" --hidden $H --buckets 8 \
    --king-buckets kb16m-s4 --factorise --head pairwise --batch "${BATCH:-16384}" --threads 2 --lambda ${RESULT:-0.5} --half \
    --seed "${SEED:-1}" "$@" ${start[@]+"${start[@]}"} >> "${net%.bin}.log" 2>&1
  grep " val" "${net%.bin}.log" | tail -1
  grep '^epoch' "${net%.bin}.log" | tail -1 | grep -qE "$OKLOSS" || { echo "$net FAILED: loss out of range"; exit 1; }
  touch "$net.done"; rm -f "${net%.bin}".e[0-9]*.bin "${net%.bin}.ckpt"
}
M=${MILLION:-1000000}
if [[ "$name" =~ ^B-(data|r25|r00)$ ]]; then
  : "${OWN2:?folder with both own32.bin and own32b.bin}"; [ -e "$OUT/own-B-long-quiet.bin.done" ] || { echo "own-B-long-quiet is missing"; exit 1; }
  cp "$OUT/own-B-long-quiet.bin" "$OUT/own-$name-quiet.bin"
  both=$((n + $(wc -c < "$OWN2/own32b.bin") / 32)); mixed=(--data "$OWN2/own32.bin" --data "$OWN2/own32b.bin" --shuffle-buffer 16777216 --loader-threads 0)
  stage tune quiet "${mixed[@]}" --epochs 1 --epoch-size "$both" --lr 2e-4 --lr-end 1e-6
  stage grid tune "${mixed[@]}" --epochs 2 --epoch-size $((50 * M)) --lr 1e-5 --lr-end 1e-6 --ft-step 4
  python3 "$here/pack8.py" "$OUT/own-$name-grid.bin" "$OUT/own-$name.bin" $H; exit 0
elif [ "$name" = B-long ]; then
  stage quiet "" "${quiet[@]}" --epochs 8 --epoch-size $((1000 * M)) --stream-stride 4 --loader-threads 0 --lr 1e-3 --lr-end 1e-5
  stage tune quiet --data "$OWN/own32.bin" --epochs 1 --epoch-size "$n" --lr 2e-4 --lr-end 1e-6
elif [ "$name" = A-direct ]; then
  stage tune "" --data "$OWN/own32.bin" --epochs 3 --epoch-size "$n" --lr 1e-3 --lr-end 1e-6
else
  stage quiet "" "${quiet[@]}" --epochs 4 --epoch-size $((500 * M)) --stream-stride 4 --loader-threads 0 --lr 1e-3 --lr-end 1e-5
  stage tune quiet --data "$OWN/own32.bin" --epochs 3 --epoch-size "$n" --lr 2e-4 --lr-end 1e-6
fi
stage grid tune --data "$OWN/own32.bin" --epochs 2 --epoch-size $((50 * M)) --lr 1e-5 --lr-end 1e-6 --ft-step 4
python3 "$here/pack8.py" "$OUT/own-$name-grid.bin" "$OUT/own-$name.bin" $H
