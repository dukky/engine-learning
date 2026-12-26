#!/bin/bash
# Waits for the end of net 1 of 26 December in the net script's log and takes the gap before net 2: at most 20 minutes.
cd ~/agent-runs/gpu-search-speed/day2; L=~/agent-runs/net-data/run.log
until grep -qE "ARM lc0-2023 (TRAINED|FAILED)" $L 2>/dev/null; do sleep 5; done
export LIMIT=1170 QUIET="ARM lc0-2023 (DONE|FAILED)" QUIETLOG=$L
exec bash ~/agent-runs/gpu-search/turn.sh gpuspeed now timeout -k 5 1200 bash thr/cuda/late.sh
