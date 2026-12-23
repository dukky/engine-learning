#!/bin/bash
# commit-check: approved by the owner on 23 Dec: policy-2048-xl, 800,000 steps, ~2.2 h of the GTX 1080 Ti after net-heads; each of the last three policy nets gained 13 to 18 Elo on the clock.
# Runs unattended (coordinator, 23 Dec): starts at 22:00 UTC on 24 December, or earlier when the file GO is in this folder; needs the new data whole and checked, the card idle and both
# locks free; not later than 04:00. Every reason to stop is one line with NIGHT in night.log. STOP file: do not start.
exec 2>&1; D=$HOME/agent-runs/mcts-day; cd "$D" || exit 1; say() { echo "$(date -u +%FT%TZ) $*"; }; end() { say "NIGHT STOPPED: $*"; exit 1; }
R=$D/repo/experiments/t80-bootstrap; E=/mnt/e/mcts-day; N=policy-2048-xl; OUT=/mnt/d/mcts-nets/out; FROM=$(date -u -d "2026-12-24 22:00" +%s) LATEST=$(date -u -d "2026-12-25 04:00" +%s)
late() { [ -e STOP ] && end "STOP file"; [ "$(date -u +%s)" -lt "$LATEST" ] || end "too late to start: $1"; }
say "NIGHT ARMED: from 22:00 UTC on 24 December, or at GO"
until [ -e GO ] || [ "$(date -u +%s)" -ge "$FROM" ]; do late "waiting for the time"; sleep 60; done; say "it is time ($([ -e GO ] && echo GO file || echo 22:00))"
while [ ! -e $E/pack3/COMPLETE ] || [ "$(ls -d $E/pack3/[0-9]* | wc -l)" != "$(ls $E/pack3/*/CHECKED | wc -l)" ]; do late "new data incomplete"; sleep 60; done
packs=$(ls -d $E/old/pack0 $E/old/pack $E/pack2/[1-4] $E/pack3/[0-9]*/[1-4] | paste -sd,); k=$(tr , '\n' <<< "$packs" | wc -l); [ "$k" -ge 15 ] || end "only $k data folders"
for d in ${packs//,/ }; do [ "$(ls $d/*.pk | wc -l)" = 64 ] || end "$d has not 64 files"; done
b=$(du -LcBM ${packs//,/ } | tail -1 | tr -dc 0-9); say "data: $k folders, $b MB; new files: $(cat $E/pack3/COMPLETE)"; [ "$b" -gt 40000 ] || end "less data than expected"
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
