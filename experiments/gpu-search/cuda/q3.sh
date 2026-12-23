#!/bin/bash
# commit-check: about 60 min of 4-5 min card matches with gaps: exchange rate and the first cuts, equal nodes
cd "$(dirname "$0")/.."
while pgrep -f cuda/q2.sh > /dev/null; do sleep 5; done
export PROG=rds6
S="tt=9 cont=0 corr=10 keep=7"
run() { cuda/m.sh 3000 "$1" "$2" 6000; sleep ${GAP:-100}; }
run "$S nodes=2000" "$S nodes=1000"
run "$S lazy=150 nodes=1000" "$S nodes=1000"
run "$S see=1 nodes=1000" "$S nodes=1000"
run "$S qcap=4 nodes=1000" "$S nodes=1000"
run "$S singular=0 probcut=0 nodes=1000" "$S nodes=1000"
echo Q3DONE >> match.log
