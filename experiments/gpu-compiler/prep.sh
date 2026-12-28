#!/bin/bash
# prep.sh: the recorded search, its counts and the order of the steps, for the rules as they are now; into orders/. One thread, some minutes. NET, REFS as in stand.sh
cd "$(dirname "$0")"; N=${NET:-$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue}; r="nice -n 19 taskset -c ${CPUS:-0-3}"; mkdir -p out orders; export STAGED=1
WENT= $r ./build.sh check rustduck cs 2>&1 | grep error -A3 && exit 1
$r bin/check-cs $N --ref ${REFS:-refs}/k25k.ref --n 24 --count orders/went-k.json --trace out/trace-k tt=0 tt8=4096 cont=14 corr=12 | grep same
$r python3 rulec.py rules/rustduck.rs gen/w --staged --went orders/went-k.json > /dev/null; g++ -O3 -march=native -std=c++17 order2.cpp -o bin/order2
# six tries for the walkers, three at a time; the best model time wins
seq 0 5 | xargs -P 3 -I{} sh -c "SEED={} $r bin/order2 out/trace-k gen/w/rules_staged.h - 16 out/o-walk{}.json ${CLONES:-10} - W_WALK 2> /dev/null > out/o-walk{}.txt"
b=$(for i in 0 1 2 3 4 5; do echo "$(sed 's/.*cycles, \([0-9]*\) cycles a node.*/\1/' out/o-walk$i.txt) $i"; done | sort -n | head -1 | cut -d' ' -f2); sed "s/^/walkers, try $b: /" out/o-walk$b.txt
SEED=0 $r bin/order2 out/trace-k gen/w/rules_staged.h - 8 out/o-moves.json 0 - W_MOVES 2> /dev/null | sed 's/^/moves: /'
python3 -c "import json; json.dump(json.load(open('out/o-walk$b.json')) + json.load(open('out/o-moves.json')), open('orders/staged.json', 'w'))"; tr -d '\n' < out/o-moves.json; echo; echo PREP-DONE
