#!/bin/bash
# commit-check: Monte Carlo nets ordered by the owner; screen of a mirrored policy net, 0.005 to 0.025 less loss hoped for, 35 minutes of the card, alternative is an idle card
# turn.sh mcts-mirror now ./mirror-1229.sh   Rules: vnet-RULES.md, 29 December. Can be killed: the same command goes on from the last state.
exec 2>&1; H=$HOME/agent-runs/mcts-1228/mir/experiments/t80-bootstrap; O=$HOME/agent-runs/mcts-nets/mirror-1229; mkdir -p $O; E=/mnt/e/mcts-day; V=$HOME/agent-runs/mcts-nets/data/val200k.f
export CUDA_HOME=$HOME/cuda-12.8 LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64 PYTHONPATH=/mnt/d/mcts-nets/py UNPACK_THREADS=2
packs=$(ls -d $E/old/pack0 $E/old/pack $E/pack2/[1-4] $E/pack3/[12]/[1-4] | paste -sd,); cd $H || exit 1
[ -e $O/val-mirror.f ] || target/release/convert mirror < $V > $O/val-mirror.f; [ "$(stat -c %s $O/val-mirror.f)" = "$(stat -c %s $V)" ] || { echo "MIRROR STOPPED: held-out file"; exit 1; }
for i in fine finemirror; do
  [ $i = fine ] && v=$V || v=$O/val-mirror.f
  nice -n 5 taskset -c 4-7 python3 cuda/policy/train_policy.py --pack "$packs" --val $v --out $O/$i.mcn --inputs $i --h1 2048 --h2 256 --seed 1 --steps 100000 >> $O/$i.log 2>&1 || { echo "MIRROR STOPPED: $i: $(tail -1 $O/$i.log)"; exit 1; }
  echo "$(date -u +%T) $i $(grep ^eval $O/$i.log | tail -1)"
done; echo MIRROR OVER
