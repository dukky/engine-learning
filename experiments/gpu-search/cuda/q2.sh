#!/bin/bash
# commit-check: about 40 min of short card matches with gaps for the other agent: what to keep, how small
cd "$(dirname "$0")/.."
F="tt=14 cont=-1 corr=14 keep=7"
for a in "tt=8 cont=0 corr=0 counter=0 capture=0 threat=0 keep=7" "tt=9 cont=0 corr=10 keep=1" "tt=9 cont=0 corr=10 keep=6" "tt=8 cont=0 corr=10 counter=0 capture=0 threat=0 keep=7"; do
  sleep 150
  cuda/m.sh 1500 "$a nodes=1000" "$F nodes=1000" 3000
done
echo Q2DONE >> match.log
