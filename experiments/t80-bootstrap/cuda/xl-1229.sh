#!/bin/bash
# commit-check: Monte Carlo nets ordered by the owner (29 Dec); policy-2048-xl: +8 to +15 Elo expected, 2.3 h of the card, alternative is an idle card
# One turn of the long policy run (vnet-RULES.md, 29 December). Start: turn.sh mcts-xl now ./xl-1229.sh [MINUTES]. Can be killed at any time: the same command goes on from
# the last saved state (every 20,000 steps, about 3.5 minutes). The net gets its name only when all steps are done.
exec 2>&1; N=policy-2048-xl; E=/mnt/e/mcts-day; O=$HOME/agent-runs/mcts-nets/xl-1229; mkdir -p $O; L=$O/$N.log; S=800000
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }; end() { say "XL STOPPED: $*"; exit 1; }
cd "${ROOT:-$HOME/agent-runs/mcts-1228}/experiments/t80-bootstrap" || exit 1  # ROOT=$HOME/agent-runs/mcts-day/repo: the trainer as reviewed on 23 Dec (c343af5), without resume
[ -e $O/$N.mcn ] && end "$N exists already"
packs=$(ls -d $E/old/pack0 $E/old/pack $E/pack2/[1-4] $E/pack3/[12]/[1-4] | paste -sd,)
for d in ${packs//,/ }; do [ "$(ls $d/*.pk | wc -l)" = 64 ] || end "$d has not 64 files"; done
[ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 25 ] || end "less than 25 GB free on /"
export CUDA_HOME=$HOME/cuda-12.8 LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64 PYTHONPATH=/mnt/d/mcts-nets/py UNPACK_THREADS=2
[ -e cuda/policy/libpolicy.so ] || (cd cuda/policy && ./build.sh) || end "no kernels"
say "XL START $(md5sum cuda/policy/train_policy.py cuda/policy/kernels.cu src/pack.rs | cut -c1-8 | tr "\n" " ")"
nice -n 5 taskset -c 4-7 python3 cuda/policy/train_policy.py --pack "$packs" --val "$HOME/agent-runs/mcts-nets/data/val200k.f" --out $O/$N-running.mcn \
  --h1 2048 --h2 256 --inputs fine --seed 1 --steps $S ${1:+--minutes $1} >> $L 2>&1; rc=$?
if [ $rc = 0 ] && tail -1 $L | grep -q '^done' && grep '^eval' $L | tail -1 | grep -q "^eval $S"; then
  for x in mcn.pt mcn; do mv $O/$N-running.$x $O/$N.$x; done; say "XL DONE $(grep ^eval $L | tail -1)"
else say "XL NOT FINISHED rc $rc: $(grep '^step\|^eval\|^paused' $L | tail -1)"; exit 1; fi
