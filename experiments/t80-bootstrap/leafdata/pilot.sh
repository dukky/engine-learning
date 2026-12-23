#!/bin/bash
# pilot.sh [train]: held-out batch, 1 M positions, and what own-B can learn from them (RULES.md). The OpenBench worker of the server stands still meanwhile.
cd "$(dirname "$0")" || exit 1
trap 'sudo systemctl start ob-worker; echo "worker: $(systemctl is-active ob-worker) $(date -u +%H:%M)"' EXIT
sudo systemctl stop ob-worker; echo "worker: $(systemctl is-active ob-worker) $(date -u +%H:%M)"
set -e
[ "${1:-}" = train ] || { time ./gen.sh val 0 60 0.01; time ./gen.sh p1 100 ${PAIRS:-450} 0.01; }
# the trainer must be built for our head: cargo build --release --features h1-32
T=./nnue-trainer; $T convert leaves/val.txt val.bin
for n in 250000 500000 1000000; do python3 merge.py tr$n.txt leaves/val.txt $n leaves/p1.txt; $T convert tr$n.txt tr$n.bin; done
A="--val val.bin --hidden 512 --buckets 8 --king-buckets kb16m-s4 --factorise --head pairwise --lambda 0 --threads 4 --seed 1 --init own-B-grid.bin"
$T eval --net own-B-grid.bin --val val.bin --buckets 8 --king-buckets kb16m-s4 --lambda 0 --best-scale
for n in 250000 500000 1000000; do for lr in 1e-4 4e-4; do echo "== $n lr $lr"; $T train $A --data tr$n.bin --out f$n-$lr.bin --epochs 4 --batch 2048 --lr $lr --lr-end 1e-6 > f$n-$lr.log 2>&1 || { tail -5 f$n-$lr.log; exit 1; }
  grep ^epoch f$n-$lr.log | cut -c1-120; $T eval --net f$n-$lr.bin --val val.bin --buckets 8 --king-buckets kb16m-s4 --lambda 0 --best-scale; done; done
echo PILOTDONE
