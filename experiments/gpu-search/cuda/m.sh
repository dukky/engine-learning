#!/bin/sh
# One card match under the lock: m.sh PAIRS "player A" "player B" [lanes] [log]
cd "$(dirname "$0")/.."
flock card.lock timeout 1800 bin/${PROG:-rdmatch} --net bin/rustduck.nnue --starts bin/desk/starts.bin --games $1 --lanes ${4:-2048} --a "$2" --b "$3" --budget ${BUDGET:-3} 2>&1 | grep -E "^A:|^MATCH|rror|out of|bad" | tr '\n' ' ' | tee -a ${5:-match.log}
echo | tee -a ${5:-match.log}
