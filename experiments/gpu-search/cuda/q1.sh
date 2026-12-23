#!/bin/bash
# commit-check: about 45 min of card matches in pieces under 10 min: what to keep, how small, and 5,000 nodes
cd "$(dirname "$0")/.."
F="tt=14 cont=-1 corr=14 keep=7"
cuda/m.sh 1200 "tt=9 cont=0 corr=10 keep=7 nodes=5000" "$F nodes=5000" 2400
cuda/m.sh 1800 "tt=8 cont=0 corr=0 counter=0 capture=0 threat=0 keep=7 nodes=1000" "$F nodes=1000" 3600
cuda/m.sh 1800 "tt=9 cont=0 corr=10 keep=1 nodes=1000" "$F nodes=1000" 3600
cuda/m.sh 1800 "tt=9 cont=0 corr=10 keep=6 nodes=1000" "$F nodes=1000" 3600
echo Q1DONE >> match.log
