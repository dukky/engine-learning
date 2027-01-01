#!/bin/bash
# session.sh "YYYY-MM-DD HH:MM": from that UTC time on, plays the steps of chunk.py whenever the card is idle, in turns of at most 20 minutes through turn.sh, and ends when all is played.
# Lowest priority: it starts only after the card, its lock and the trainers have been idle for 10 minutes without a break, and leaves when anybody opens the lock or $L/STOP exists (it waits while that
# file is there, and plays on once it is gone). The desktop's OpenBench worker is stopped for a session and started after it, also if this script is killed (the guard).
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$L" || exit 1
exec 8> session.lock; flock -n 8 || { echo "a session script is running"; exit 1; }
W=ob-worker; MARK=$L/worker-stopped
worker_back() { [ -e "$MARK" ] || return 0; systemctl --user start $W && rm -f "$MARK"; say "OpenBench worker: $(systemctl --user is-active $W)"; }
trap worker_back EXIT; trap 'exit 143' TERM INT HUP
worker_back  # left over from a crash
(trap - EXIT; trap '' HUP; while kill -0 $$ 2>/dev/null; do sleep 5; done; worker_back) 8>&- &
# CPUs in use by others than the worker, over 5 seconds
others() {
  local a b w0 w1; w() { systemctl --user show $W -p CPUUsageNSec --value | tr -dc 0-9; }
  busy() { awk '/^cpu / {print $2 + $3 + $4 + $7 + $8}' /proc/stat; }
  a=$(busy); w0=$(w); sleep 5; b=$(busy); w1=$(w); awk -v a=$a -v b=$b -v p="${w0:-0}" -v q="${w1:-0}" 'BEGIN {x = (b - a) / 500 - (q > p && q < 1e18 ? (q - p) / 5e9 : 0); print x < 0 ? 0 : x}'
}
idle() {
  [ -e STOP ] && return 1; lock_users && return 1; trainer && return 1; [ "$(memory)" -ge 6000 ] || return 1; [ "$(disk)" -ge 27 ] || return 1
  local g; g=$(for i in 1 2 3; do /usr/lib/wsl/lib/nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits; sleep 1; done | sort -n | sed -n 2p); [ "${g:-100}" -le 15 ]
}
say "armed from $1 UTC, pid $$"
while [ $(date +%s) -lt "$(date -u -d "$1" +%s)" ]; do sleep 20; done
while :; do
  [ -s pins.sha ] || { sleep 60; continue; }
  n=0; while [ $n -lt ${QUIET:-20} ]; do if idle; then n=$((n + 1)); else n=0; fi; sleep 24; done
  o=$(others); awk -v o="$o" 'BEGIN {exit !(o > 1.5)}' && { [ "${said:-}" = busy ] || say "the card is idle, but others use $o CPUs: waiting"; said=busy; sleep 120; continue; }
  said=; say "session starts"
  if systemctl --user is-active --quiet $W; then touch "$MARK"; systemctl --user stop $W; else say "the OpenBench worker was not running: it is left as it is"; fi
  while :; do
    bash $G/turn.sh lc0-match now timeout -k 20 1230 $PY "$HERE/chunk.py" >> chunks.log 2>&1 8>&-; c=$?
    [ $c = 0 ] && fails=0 || break
    sleep 25; idle || { c=idle; break; }
  done
  worker_back; say "session ends, code $c (0 more, 10 all played, 11 left for others, 12 CPU busy, 13 stopped for faults, idle: card wanted)"
  [ $c = 10 ] && exit 0; [ $c = 13 ] && exit 1; [ $c = 11 ] || [ $c = 12 ] || [ $c = idle ] || { fails=$((${fails:-0} + 1)); [ $fails -ge 3 ] && { say "three sessions failed: given up"; exit 1; }; }
  sleep 300
done
