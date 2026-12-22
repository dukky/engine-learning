#!/bin/bash
# The 40-minute window: race detector and tests on all cpus, speed, counters, trial matches.
H=$(cd "$(dirname "$0")" && pwd); cd ${MT:-$HOME/agent-runs/mcts-threads}
date -u; ./tsan-par mcts::par > out/tsan-12.log 2>&1; grep -c "WARNING: ThreadSanitizer" out/tsan-12.log; tail -2 out/tsan-12.log
for s in speed limits pilot; do echo "=== $s $(date -u +%T)"; "$H/desk.sh" $s || echo "$s FAILED"; done
echo "WINDOW A DONE $(date -u +%T)"
