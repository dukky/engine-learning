#!/bin/bash
# commit-check: Monte Carlo nets ordered by the owner; ceiling test of fewer active units, +5 to +12 Elo hoped for, 35 minutes of the card, alternative is an idle card
# turn.sh mcts-l1 now ./l1-1229.sh   Rules: vnet-RULES.md, 29 December. NEW and PARENT: trees with the trainer of 84812a1 and of 8144e6f.
exec 2>&1; H=$HOME/agent-runs/mcts-1228; O=$HOME/agent-runs/mcts-nets/l1-1229; mkdir -p $O; E=/mnt/e/mcts-day; V=$HOME/agent-runs/mcts-nets/data/val200k.f
X=$HOME/agent-runs/mcts-nets/xl-1229/policy-2048-xl.mcn.pt; [ -e $X ] || { echo "L1 STOPPED: no $X"; exit 1; }
export CUDA_HOME=$HOME/cuda-12.8 LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64 PYTHONPATH=/mnt/d/mcts-nets/py UNPACK_THREADS=2
packs=$(ls -d $E/old/pack0 $E/old/pack $E/pack2/[1-4] $E/pack3/[12]/[1-4] | paste -sd,)
t() { d=$1; o=$2; shift 2; nice -n 5 taskset -c 4-7 python3 $d/experiments/t80-bootstrap/cuda/policy/train_policy.py --pack "$packs" --val $V --out $O/$o.mcn --h1 2048 --h2 256 --seed 7 --init $X --lr 2e-4 "$@" > $O/$o.log 2>&1 || { echo "L1 STOPPED: $o: $(tail -1 $O/$o.log)"; exit 1; }; }
date -u; rm -f $O/bytes-*
t $H bytes-parent --steps 2000 --exact-order; t $H/new bytes-new --steps 2000 --exact-order
cmp $O/bytes-parent.mcn $O/bytes-new.mcn && echo "SAME BYTES" || { echo "L1 STOPPED: other bytes"; exit 1; }
for l in 0 1e-4 3e-4 1e-3; do t $H/new l$l --steps 40000 --l1 $l; echo "l1 $l: $(grep ^eval $O/l$l.log | tail -1) | $(grep '^active' $O/l$l.log | sed -n '1p;$p' | paste -sd' ')"; done
python3 $H/new/experiments/t80-bootstrap/cuda/policy/activity.py $V 10 $X $O/l{0,1e-4,3e-4,1e-3}.mcn.pt
date -u; echo L1 OVER
