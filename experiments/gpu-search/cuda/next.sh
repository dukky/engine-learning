#!/bin/bash
# commit-check: up to MINUTES of card time (default 150), to firm up tonight's figures: exactness, whole games an
# hour at 1,000 and 5,000 nodes, tiny and small tables at 5,000 nodes, blunder rates on more games.
#
# For the next time the card is free. Nothing starts it by itself:
#   cd ~/agent-runs/gpu-search && nohup setsid cuda/next.sh 150 > /dev/null 2>&1 < /dev/null &
# Progress and results: next/log. To stop: touch next/STOP (ends after the present step, at most 20 minutes).
# It takes the machine's card lock and gives up at once if somebody else has it. It compiles nothing, signals
# no process but its own, changes no power limit, and leaves out any step that would not fit before its end.
cd "$(dirname "$0")/.." || exit 1
mkdir -p next; rm -f next/STOP
log() { echo "$(date -u +%FT%TZ) $*" >> next/log; }
END=$(($(date +%s) + ${1:-150} * 60))
exec 8> "$HOME/agent-runs/nets-gpu.lock"; flock -n 8 || { log "the card is taken (nets-gpu.lock); nothing done"; exit 1; }
exec 9> card.lock; flock -n 9 || { log "the card is taken (card.lock); nothing done"; exit 1; }
export PATH=$PATH:/usr/lib/wsl/lib
SMALL="tt=9 cont=0 corr=10 keep=7"; FULL="tt=14 cont=-1 corr=14 keep=7"
TINY="tt=8 cont=0 corr=10 counter=0 capture=0 threat=0 keep=7"
P="nice -n 19 taskset -c 0,1"
RUN="--net bin/rustduck.nnue --starts bin/desk/starts.bin"
step() {  # minutes it may take, name, command...: runs it if it fits, keeps the last lines
  local min=$1 name=$2; shift 2
  [ -e next/STOP ] && { log "STOP found"; exit 0; }
  [ $(($(date +%s) + min * 60)) -gt $END ] && { log "$name: left out, no time"; return 1; }
  [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -lt 25 ] && { log "less than 25 GB free on /; ending"; exit 1; }
  local out rc; out=$(timeout $((min * 60)) $P "$@" 2>&1); rc=$?
  log "$name (exit $rc): $(echo "$out" | grep -E 'IDENTICAL|DIFF|RESULT|MATCH|JUDGED|rror|out of' | tail -4 | tr '\n' ' ')"
  return $rc
}
log "start, until $(date -u -d @$END +%H:%M), card: $(nvidia-smi --query-gpu=memory.used,memory.free,power.limit --format=csv,noheader)"
for r in rslong0:1500 rs1k:2048; do
  step 3 "exact ${r%:*}" bin/rds10 --net bin/rustduck.nnue --ref bin/desk/${r%:*}.ref --lanes ${r#*:} --budget 1 || { log "not exact: ending"; exit 1; }
done
step 3 "exact rs5k, general build" bin/rds10d --net bin/rustduck.nnue --ref bin/desk/rs5k.ref --lanes 512 --budget 2 || { log "not exact: ending"; exit 1; }
L=24000; [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 7500 ] && L=32000
step 13 "whole games, 1,000 nodes" bin/rds10 $RUN --nodes 1000 --lanes $L --budget 1 --seconds 720 --a "keep=7"
step 19 "small against full, 5,000 nodes, new openings" bin/rds10d $RUN --games 1200 --skip 4000 --lanes 2400 --budget 3 --a "$SMALL nodes=5000" --b "$FULL nodes=5000"
step 19 "tiny against full, 5,000 nodes" bin/rds10d $RUN --games 1200 --lanes 2400 --budget 3 --a "$TINY nodes=5000" --b "$FULL nodes=5000"
for q in "small5000:5000:$SMALL" "full5000:5000:$FULL" "small1000:1000:$SMALL" "full1000:1000:$FULL"; do
  IFS=: read name nodes player <<< "$q"
  step 13 "games $name" bin/rds10d $RUN --lanes 512 --games 512 --nodes $nodes --budget 3 --a "$player" --dump next/$name.games &&
    step 12 "blunders $name, 300 games" bin/rds10d $RUN --lanes 3500 --games 300 --nodes 50000 --budget 3 --a "$FULL keep=0" --judge next/$name.games
done
log "end"
