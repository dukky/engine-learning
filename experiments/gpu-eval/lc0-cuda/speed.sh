#!/bin/bash
# speed.sh [OUT]: nodes a second of Lc0 on the card for each net and batch; ends by itself after at most 15 minutes (about 10 expected)
# Exit 75: not started, the card is in use.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")"; . ./env.sh
if [ -z "${INNER:-}" ]; then card_free; INNER=1 exec timeout -k 5 890 bash "$PWD/speed.sh" "$@"; fi
OUT=${1:-$D/speed-$(date -u +%m%d-%H%M).txt}; exec > >(tee "$OUT") 2>&1
date -u; /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version,power.limit,temperature.gpu,clocks.sm,memory.used --format=csv; cat /proc/loadavg
echo "== search from a game position, 3 positions, 3 s each (nodes a second as Lc0 counts them; speeds.py)"
cd "$M"
for n in 744204 791556 42850; do for o in "" "Threads=2 | MinibatchSize=32" "Threads=2 | MinibatchSize=64" "Threads=2 | MinibatchSize=128" "Threads=2 | MinibatchSize=256" "Threads=3 | MinibatchSize=128"; do
  timeout -k 2 40 python3 speeds.py --ms 3000 --pin "${CPUS:-0,1,2,3}" --cmd "$n ${o:-defaults}: $(LC0 $n)${o:+ | $o}" < /dev/null
done; done
/usr/lib/wsl/lib/nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.sm,memory.used --format=csv,noheader
echo "== the net alone, positions a second by batch (lc0 backendbench)"
for n in 744204 791556 42850; do for b in 1 8 32 64 128 256 512; do
  echo "-- $n batch $b: $(timeout -k 2 20 $(LC0 $n | sed 's/ --/ backendbench --/') --batches=$((b < 128 ? 200 : 60)) --start-batch-size=$b --max-batch-size=$b --batch-step=1 < /dev/null 2>&1 | grep -i "batch" | tail -1)"
done; done
echo "== 16-bit numbers instead of 32-bit"
timeout -k 2 40 python3 speeds.py --ms 3000 --pin "${CPUS:-0,1,2,3}" --cmd "791556 cuda-fp16: $(LC0 791556) | Backend=cuda-fp16 | Threads=2 | MinibatchSize=128" < /dev/null
date -u; echo SPEEDDONE
