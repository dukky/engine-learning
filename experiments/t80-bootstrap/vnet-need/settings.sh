#!/bin/bash
# settings.sh NAME PART PARTS: 8,000-simulation searches of all roots under one value setting
cd ~/agents/vnet-need; X=src/experiments/t80-bootstrap; N=$X/nets
export MCTS_QMODE=1 MCTS_ROOTPUCT=1 MCTS_REUSE=0 MCTS_EARLYSTOP=0 MCTS_NET=$N/p1b.mcn MCTS_VNET=$N/v1.mcn
case $1 in
  mix35) ;; nnue) export MCTS_VALUE=1;; own) export MCTS_VALUE=0;; v2mix35) export MCTS_VNET=$N/v2.mcn;;
  r5w*) export MCTS_NET=$N/r5.mcn MCTS_VMIX=0.${1#r5w}; unset MCTS_VNET;;
  res35) export MCTS_VRESOLVE=1;; res65) export MCTS_VRESOLVE=1 MCTS_VMIX=0.65;; ownres) export MCTS_VRESOLVE=1 MCTS_VALUE=0;;
  *) exit 1;; esac
awk -F"\t" -v k=$2 -v n=$3 'NR%n==k' src/data/roots.tsv > set.$1.$2.in
exec python3 $X/vnet-need/uci.py search src/experiments/gumbel-search/target/release/mcts_uci 8000 set.$1.$2.in set.$1.$2
