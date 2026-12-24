#!/bin/bash
# Waits for the training's end line, takes the card's lock and times the existing program with few to many lanes. About 8 minutes.
cd ~/agent-runs/gpu-single/gpu-search
export PATH=$PATH:/usr/lib/wsl/lib
until grep -q MIX_CARD_FREE ~/agent-runs/net-mix/run.log; do sleep 20; done
exec 9> ~/agent-runs/gpu-search/card.lock
flock 9
echo "START $(date -u)"
D=~/agent-runs/gpu-search/bin
one() { # lanes nodes budget seconds
  echo "lanes $1 nodes $2 budget $3: $(timeout 120 nice -n 10 taskset -c 0,1 bin/rdt --net $D/rustduck.nnue --starts $D/desk/starts.bin --lanes $1 --nodes $2 --budget $3 --seconds $4 --profile $5 2>&1 | grep -E 'RESULT|rror|kernel' | tr '\n' ' ')"
}
timeout 100 nice -n 10 bin/rdt --net $D/rustduck.nnue --ref $D/desk/rssmall.ref --lanes 128 --budget 2 2>&1 | tail -1
for r in 1 2; do for l in 32 128 512 1024 2048 4096 8192 16384 30000; do one $l 1000 1 8 0; done; done
for l in 32 1024 8192; do one $l 1000 4 8 0; one $l 1000 1 8 1; done
for l in 1024 4096 16384 30000; do one $l 300 1 8 0; done
echo "CARD1 DONE $(date -u)"
