#!/bin/bash
# wide.sh: (1) the pilot net in the form the engine reads, with its checks; (2) is the rest of the error a matter of net size? own-A, twice as wide,
# trained as own-B, gets the same positions and settings; and the error of Rustduck's NNUE as it stands (no search). CPU, about an hour.
cd "$(dirname "$0")" || exit 1
trap 'sudo systemctl start ob-worker; echo "worker: $(systemctl is-active ob-worker) $(date -u +%H:%M)"' EXIT
sudo systemctl stop ob-worker; echo "worker: $(systemctl is-active ob-worker) $(date -u +%H:%M)"
set -e; T=./nnue-trainer; H=../head/experiments
L="--val val.bin --buckets 8 --king-buckets kb16m-s4 --lambda 0"
[ -e own-B-leaf.bin ] || { $T train $L --hidden 512 --factorise --head pairwise --threads 4 --seed 1 --init f1000000-1e-4.bin --data tr1000000.bin --out leaf-grid.bin --epochs 1 --batch 2048 --lr 1e-5 --lr-end 1e-6 --ft-step 4 | grep ^epoch
  python3 $H/t80-bootstrap/cuda/pack8.py leaf-grid.bin own-B-leaf.bin 512; }
cut -d'|' -f1 leaves/val.txt > val.fen
for n in nets/own-B.bin own-B-leaf.bin; do MCTS_NET=nets/policy-18-more.mcn MCTS_VNET=$n ./mcts_uci values < val.fen > v.$(basename $n); done
$H/chesscore-nnue/target/release/eval_fens < val.fen > v.nnue || true; head -2 v.nnue
MCTS_NET=nets/policy-18-more.mcn python3 $H/t80-bootstrap/score_values.py $H/t80-bootstrap/target/release/convert val200k.f 384 ./mcts_uci nets/own-B.bin ./mcts_uci own-B-leaf.bin
$T eval --net own-A-grid.bin $L --best-scale
for lr in 1e-4 4e-4; do $T train $L --hidden 1024 --factorise --head pairwise --threads 4 --seed 1 --init own-A-grid.bin --data tr1000000.bin --out a1000000-$lr.bin --epochs 4 --batch 2048 --lr $lr --lr-end 1e-6 > a$lr.log 2>&1
  echo "own-A lr $lr"; grep ^epoch a$lr.log | cut -c1-120; $T eval --net a1000000-$lr.bin $L --best-scale; done
echo WIDEDONE
