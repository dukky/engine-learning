#!/bin/bash
# after the tree dumps: labels (3 parts), then searches
cd ~/agents/vnet-need; X=src/experiments/t80-bootstrap/vnet-need
until [ "$(cat moves40k.0 moves40k.1 2>/dev/null | wc -l)" -ge 480 ]; do sleep 10; done
cat leaves.0 leaves.1 | awk -F"\t" '$2=="S"{print $7;next} {if(++n[$1]<=10)print $7}' | sort -u | shuf --random-source=<(yes) > lab.fens
split -n r/3 -d -a1 lab.fens lab.in.
awk 'NR<=300' lab.fens > lab1m.in
lab(){ ~/agents/slot.sh python3 $X/uci.py label ./sf $1 $2 $3; }
(for s in mix35 nnue own v2mix35 r5w35 r5w50 r5w65 r5w20 res35 res65 ownres; do ~/agents/slot.sh bash $X/settings.sh $s 0 1; done; lab 1000000 lab1m.in lab1m.out; touch done.set) &
for k in 0 1; do lab 100000 lab.in.$k lab.out.$k & done
wait %2 %3; lab 100000 lab.in.2 lab.out.2 &
wait; touch done.all
