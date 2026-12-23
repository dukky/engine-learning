#!/bin/bash
# commit-check: about 25 min of card matches: what doubling the nodes is worth, then small against full tables at 5,000
cd "$(dirname "$0")/.."
S="tt=9 cont=0 corr=10 keep=7"
export PROG=rds7
cuda/m.sh 2500 "$S nodes=2000" "$S nodes=1000" 5000
echo Q4DONE >> match.log
