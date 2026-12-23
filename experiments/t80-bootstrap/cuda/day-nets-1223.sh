#!/bin/bash
# commit-check: 23 Dec day run, ~4.7 h of GPU the owner freed: own-B-long (value) then policy-18-long. The last value and policy nets gave +23 and +13 on the clock; alternative is an idle GPU.
# Must be off the GPU by 18:00 UTC: each run has a time limit, and nothing starts too late. Stop by creating ~/agent-runs/mcts-day/STOP between the runs.
exec 2>&1; cd ~/agent-runs/mcts-day || exit 1; say() { echo "$(date -u +%FT%TZ) $*"; }
LOCK=$HOME/agent-runs/nets-gpu.lock; free() { df --output=avail -BG / | tail -1 | tr -dc 0-9; }
left() { echo $(( $(date -u -d "2026-12-23 17:50" +%s) - $(date -u +%s) )); }  # seconds until the GPU must be free

[ "$(free)" -ge 22 ] || { say "DAY disk below 22 GB"; exit 1; }
[ "$(left)" -gt 9000 ] || { say "DAY too late for B-long"; exit 1; }
export TRAINER=$HOME/agent-runs/ne-kbband/bin/nnue-trainer-cuda TRAINER_SHA=07fa698319b7d223cd10de7c590aaca1759250b72d606c340a309b5b9a69a4df
export RFP=$HOME/rustduck-data/t80 OWN=/mnt/d/mcts-nets/own OUT=/mnt/d/mcts-nets/own-out LOCK NNUE_CUDA_HEAD_CH=1024
say "start B-long"; timeout -k 60 120m ./own-arms.sh B-long; say "DAY B-long rc $?"

[ -e STOP ] && { say "DAY STOP file"; exit 1; }
[ "$(free)" -ge 22 ] || { say "DAY disk below 22 GB"; exit 1; }
STEPS=360000; need=$((STEPS * 4096 / 100000 + 600))   # seconds at 100,000 positions/s (measured 118,000)
[ "$(left)" -gt $need ] || { say "DAY too late for policy-18-long"; exit 1; }
W=$HOME/agent-runs/mcts-nets; export DATA=$W/data OUT=$W/out PY_DIR=$W/py CUDA_LIB=$HOME/cuda-12.8/lib64
say "start policy-18-long, $STEPS steps"
timeout -k 60 "$(left)" nice -n 9 taskset -c 4-7 $W/repo/experiments/t80-bootstrap/cuda/run.sh policy-18-long --heads 1 --h1 1024 --h2 256 --inputs fine --seed 1 --steps $STEPS --val "$DATA/val200k.f"
say "DAY policy-18-long rc $?"; grep ^eval "$OUT/policy-18-long.log" | tail -1; say "DAY OVER"
