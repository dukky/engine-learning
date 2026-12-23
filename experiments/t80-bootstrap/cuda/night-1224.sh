#!/bin/bash
# commit-check: approved by the owner on 23 Dec: policy-2048-xl, 800,000 steps, ~2.2 h of the GTX 1080 Ti after net-heads; each of the last three policy nets gained 13 to 18 Elo on the clock.
# Runs unattended. Starts when (1) net-heads has said ALL DONE after ARMED and its process is gone, (2) the CPU timing after it is over: the file GO in this folder, or 25 minutes without it,
# (3) the new data is there and checked, (4) the card is idle and both locks are free. Every reason to stop is one line with NIGHT in night.log. STOP file: do not start.
exec 2>&1; D=$HOME/agent-runs/mcts-day; cd "$D" || exit 1; say() { echo "$(date -u +%FT%TZ) $*"; }; end() { say "NIGHT STOPPED: $*"; exit 1; }
R=$D/repo/experiments/t80-bootstrap; E=/mnt/e/mcts-day; H=$HOME/agent-runs/net-heads/heads.log; N=policy-2048-xl; OUT=/mnt/d/mcts-nets/out; LATEST=$(date -u -d "2026-12-24 06:00" +%s)
late() { [ -e STOP ] && end "STOP file"; [ "$(date -u +%s)" -lt "$LATEST" ] || end "too late to start: $1"; }
OLDDONE=$(grep -c "ALL DONE" "$H"); HP=$(pgrep -f "heads.p[y] run" | head -1); say "NIGHT ARMED: net-heads process ${HP:-none}, $OLDDONE earlier ALL DONE lines"
[ -n "$HP" ] || [ "$OLDDONE" -gt 0 ] || end "net-heads is neither running nor done"
while [ -n "$HP" ] && kill -0 "$HP" 2> /dev/null; do late "net-heads still runs"; sleep 60; done
# ended without ALL DONE: it may be restarted, by hand or by its own launcher; an hour is given for that
if [ -n "$HP" ]; then for i in $(seq 60); do
  [ "$(grep -c "ALL DONE" "$H")" -gt "$OLDDONE" ] && break; late "net-heads ended without ALL DONE"; sleep 60
  while HP=$(pgrep -f "heads.p[y] run" | head -1); [ -n "$HP" ]; do late "net-heads still runs"; sleep 60; done
done; [ "$(grep -c "ALL DONE" "$H")" -gt "$OLDDONE" ] || say "NIGHT WARNING: net-heads ended without ALL DONE an hour ago and has not come back; going on"; fi
say "net-heads is done"; for i in $(seq 25); do [ -e GO ] && break; late "waiting for GO"; sleep 60; done; say "CPU timing over ($([ -e GO ] && echo GO file || echo '25 minutes waited'))"
while [ ! -e $E/pack3/COMPLETE ] || [ "$(ls $E/pack3/*/CHECKED 2> /dev/null | wc -l)" -lt 5 ]; do late "new data incomplete"; sleep 60; done
packs=$(ls -d $E/old/pack0 $E/old/pack $E/pack2/[1-4] $E/pack3/[1-5]/[1-4] | paste -sd,); k=$(tr , '\n' <<< "$packs" | wc -l); [ "$k" = 26 ] || end "$k data folders instead of 26"
for d in ${packs//,/ }; do [ "$(ls $d/*.pk | wc -l)" = 64 ] || end "$d has not 64 files"; done
b=$(du -LcBM ${packs//,/ } | tail -1 | tr -dc 0-9); say "data: 26 folders, $b MB; new files: $(cat $E/pack3/COMPLETE)"; [ "$b" -gt 40000 ] || end "less data than expected"
exec 8> "$HOME/agent-runs/gpu-search/card.lock"; until flock -n 8; do late "GPU search holds the card"; sleep 60; done
until flock -n "$HOME/agent-runs/nets-gpu.lock" true; do late "nets-gpu.lock is taken"; sleep 60; done
idle=0; while [ $idle -lt 3 ]; do late "the card is busy"; u=$(/usr/lib/wsl/lib/nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | tr -dc 0-9); [ "${u:-100}" -lt 10 ] && idle=$((idle + 1)) || idle=0; sleep 20; done
[ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 25 ] || end "less than 25 GB free on /"
[ ! -e "$OUT/$N.mcn" ] || end "$N exists already"
F=$N; N=$F-running; rm -f "$OUT/$N".*  # the trainer writes its net every 10,000 steps: it gets its name only when all is done
export LOCK=$HOME/agent-runs/nets-gpu.lock PY_DIR=/mnt/d/mcts-nets/py CUDA_LIB=$HOME/cuda-12.8/lib64 CUDA_HOME=$HOME/cuda-12.8 DATA=/mnt/d/mcts-nets/data OUT FAST=1
say "NIGHT START $F: 800000 steps"
timeout -k 60 230m nice -n 9 taskset -c 4-7 "$R/cuda/run.sh" $N --heads 1 --h1 2048 --h2 256 --inputs fine --seed 1 --steps 800000 --val "$DATA/val200k.f" --pack "$packs" 8>&- &
P=$!; sleep 240; s=$(grep ^step "$OUT/$N.log" | tail -1); say "after 4 minutes: ${s:-no step yet}"; v=$(grep -oE '[0-9]+ pos/s' <<< "$s" | tr -dc 0-9); [ "${v:-0}" -gt 290000 ] || say "NIGHT WARNING: slower than expected (or not started)"
wait $P; rc=$?; last=$(grep ^eval "$OUT/$N.log" | tail -1)
if [ $rc = 0 ] && tail -1 "$OUT/$N.log" | grep -q '^done' && grep -q 'eval 800000' <<< "$last" && ! grep -qi nan <<< "$last"; then for x in mcn.pt log mcn; do mv "$OUT/$N.$x" "$OUT/$F.$x" || end "cannot rename $N.$x"; done; say "NIGHT DONE $F $last"
else for x in mcn mcn.pt; do mv -f "$OUT/$N.$x" "$OUT/$N.$x.partial" 2> /dev/null; done; end "training failed, rc $rc, last: ${last:-no eval}; $(tail -1 "$OUT/$N.log" | cut -c1-200)"; fi
