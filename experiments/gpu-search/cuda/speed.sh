#!/bin/sh
# speed.sh PROGRAM NODES SECONDS "player" lanes:budget...   self-play speed under the lock, with the card's power
cd "$(dirname "$0")/.."
prog=$1; nodes=$2; secs=$3; player=$4; shift 4
export PATH=$PATH:/usr/lib/wsl/lib
for c in "$@"; do
  flock card.lock sh -c "nvidia-smi --query-gpu=power.draw,clocks.sm,clocks.mem --format=csv,noheader,nounits -l 1 > bin/watts.$$ 2>/dev/null & s=\$!; timeout 300 bin/$prog --net bin/rustduck.nnue --starts bin/desk/starts.bin --nodes $nodes --lanes ${c%:*} --budget ${c#*:} --seconds $secs --a '$player' $EXTRA | grep -E 'RESULT|kernel|rror|memory'; kill \$s"
  awk -v c="$c" -v p="$prog" 'NR > 4 {gsub(",", ""); s += $1; k += $2; n++} END {printf "  %s %s watts %.0f MHz %.0f mem %s\n", p, c, n ? s / n : 0, n ? k / n : 0, $3}' bin/watts.$$; rm -f bin/watts.$$
done
