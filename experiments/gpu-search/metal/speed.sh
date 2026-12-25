#!/bin/bash
# Speed on whole games: every lane starts at a random ply of a finished game with empty tables, the first WARM seconds do not count, searches
# under way do. usage: metal/speed.sh OUT [quick]    needs bin/starts.bin and bin/r1000.games (made with --dump), and says how busy the Mac is.
cd "$(dirname "$0")/.."; out=$1
small="keep=7 eval=14"; mid="tt=0 tt8=8192 cont=14 corr=12 keep=7 eval=14"
run() { # nodes lanes warm seconds player
  local r=$(./bin/rdsearch_metal --net bin/main.nnue --starts bin/starts.bin --resume bin/r1000.games --nodes $1 --lanes $2 --warm $3 --seconds $(($3 + $4)) --budget 3 $5 2>&1)
  echo "$(date -u +%H:%M) load $(uptime | sed 's/.*averages*: \([0-9.]*\).*/\1/') nodes=$1 games=$2 $(echo "$r" | sed -n 's/.*\(mnps=[0-9.]*\).*\(evals_node=[0-9.]*\).*\(overflows=[0-9]*\).*/\1 \2 \3/p') longest $(echo "$r" | sed -n 's/.*longest buffer \([0-9]* ms\).*, \(.* GB\)$/\1, \2/p') [$5]" | tee -a $out
}
for i in 1 2; do
  run 1000 16384 25 20 "$small"; run 5000 8192 40 20 "$small"; run 25000 4096 75 30 "$small"; run 25000 4096 75 30 "$mid"; run 50000 4096 120 45 "$small"; run 50000 4096 120 45 "$mid"
done
