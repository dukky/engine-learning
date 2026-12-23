#!/bin/bash
# commit-check: 23 Dec afternoon, ~2 h of a GPU the owner freed: one value run (5 min) and three policy runs (35 min each) with the reviewed fast trainer.
# The last value and policy nets gave +23 and +13 on the clock; alternative is an idle GPU. Rules: ../vnet-RULES.md. Off the GPU by 17:50 UTC.
# Usage: day2-nets-1223.sh RUN...   (policy-18-long own-B-data policy-18-more policy-2048; STEPS2048 for the last). STOP2 file: stop between runs.
exec 2>&1; D=$HOME/agent-runs/mcts-day; cd "$D" || exit 1; say() { echo "$(date -u +%FT%TZ) $*"; }
R=$D/repo/experiments/t80-bootstrap/cuda; W=$HOME/agent-runs/mcts-nets; E=/mnt/e/mcts-day
export LOCK=$HOME/agent-runs/nets-gpu.lock PY_DIR=$W/py CUDA_LIB=$HOME/cuda-12.8/lib64 CUDA_HOME=$HOME/cuda-12.8
left() { echo $(( $(date -u -d "2026-12-23 17:50" +%s) - $(date -u +%s) )); }
policy() { # NAME STEPS H1 PACKS: 40 minutes of time needed, 60 at most
  [ "$(left)" -gt 3000 ] || { say "DAY2 too late for $1"; return 1; }
  [ ! -e "$W/out/$1.mcn" ] || { say "DAY2 $1 exists already"; return 1; }
  t=$(left); [ "$t" -gt "${CAP:-3600}" ] && t=${CAP:-3600}  # waiting for the lock counts
  say "start $1: $2 steps, $3 wide, $4"
  FAST=1 DATA=$W/data OUT=$W/out timeout -k 60 $t nice -n 9 taskset -c 4-7 "$R/run.sh" "$1" --heads 1 --h1 "$3" --h2 256 --inputs fine --seed 1 --steps "$2" --val "$W/data/val200k.f" --pack "$4"
  rc=$?; tail -1 "$W/out/$1.log" | grep -q '^done' || { rc="$rc, NOT FINISHED"; for x in mcn mcn.pt; do mv -f "$W/out/$1.$x" "$W/out/$1.$x.partial" 2> /dev/null; done; }
  say "DAY2 $1 rc $rc $(grep ^eval "$W/out/$1.log" | tail -1)"
}
old=$W/data/pack0,$W/data/pack; new=$E/pack2/1,$E/pack2/2,$E/pack2/3,$E/pack2/4
# the copies on E were checked against SHA256 (written where the files were made) once, before the first run that reads them
data_ok() { for i in $(seq 90); do [ -e "$E/CHECKED" ] && return 0; [ -e STOP2 ] && return 1; sleep 60; done; return 1; }  # set by the copying job after its check
for run in "$@"; do
  [ -e STOP2 ] && { say "DAY2 STOP2 file"; break; }
  [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 22 ] || { say "DAY2 disk below 22 GB"; break; }
  [ "$run" = policy-18-long ] || [ "$run" = policy-2048 ] || data_ok || { say "DAY2 $run: data on E missing or damaged"; continue; }
  case $run in
    policy-18-long) policy $run 360000 1024 "$old";;
    policy-18-more) policy $run 360000 1024 "$old,$new";;
    policy-18-xl) policy $run 720000 1024 "$old,$new";;
    policy-2048-long) policy $run 400000 2048 "$old,$new";;
    policy-2048) policy $run "${STEPS2048:?}" 2048 "$old";;
    own-B-data|own-B-r25|own-B-r00)
      [ "$(left)" -gt 1800 ] || { say "DAY2 too late for $run"; continue; }
      export TRAINER=$HOME/agent-runs/ne-kbband/bin/nnue-trainer-cuda TRAINER_SHA=07fa698319b7d223cd10de7c590aaca1759250b72d606c340a309b5b9a69a4df
      say "start $run"; RFP=$HOME/rustduck-data/t80 OWN=/mnt/d/mcts-nets/own OWN2=$E OUT=/mnt/d/mcts-nets/own-out NNUE_CUDA_HEAD_CH=1024 timeout -k 60 30m "$R/own-arms.sh" "${run#own-}"; say "DAY2 $run rc $?";;
    *) say "DAY2 unknown run $run";;
  esac
done; say "DAY2 OVER"
