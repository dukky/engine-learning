#!/bin/bash
# commit-check: about 65 min of card work in pieces with gaps: blunder rates, 500 against 1,000 nodes, 5,000 nodes level
cd "$(dirname "$0")/.."
S="tt=9 cont=0 corr=10 keep=7"; F="tt=14 cont=-1 corr=14 keep=7"; T="tt=8 cont=0 corr=10 counter=0 capture=0 threat=0 keep=7"
R="bin/rds7 --net bin/rustduck.nnue --starts bin/desk/starts.bin --budget 10"
quality() { # name, player, nodes
  flock card.lock timeout 900 $R --lanes 512 --games 512 --nodes $3 --a "$2" --dump bin/q-$1.games | grep RESULT | sed "s/^/$1 /" >> quality.log
  sleep 20
  flock card.lock timeout 900 $R --lanes 3500 --games 100 --nodes 50000 --a "$F keep=0" --judge bin/q-$1.games | grep JUDGED | sed "s/^/$1 /" >> quality.log
  sleep 40
}
export PROG=rds7
quality small1000 "$S" 1000
quality full1000 "$F" 1000
cuda/m.sh 2500 "$S nodes=500" "$S nodes=1000" 5000; sleep 60
quality small500 "$S" 500
cuda/m.sh 1200 "$S nodes=5000" "$F nodes=5000" 2400; sleep 60
quality small5000 "$S" 5000
quality full5000 "$F" 5000
echo Q5DONE >> match.log
