#!/bin/bash
# round5.sh: orders for steps folded in several ways, then the card programs and the stand-ins. After prep.sh. CPUS, NET as there
cd "$(dirname "$0")"; export CPUS=${CPUS:-4-7} PATH=$HOME/cuda-12.8/bin:$PATH STAGED=1; r="nice -n 19 taskset -c $CPUS"
order() { local n=$1; shift; $r python3 rulec.py rules/rustduck.rs gen/w$n --staged --went orders/went-k.json --folds out/folds-$n.json "$@" > /dev/null || exit 1; $r python3 trace_fold.py out/trace-k out/folds-$n.json out/trace-$n
  seq 0 5 | xargs -P 3 -I{} sh -c "SEED={} $r bin/order2 out/trace-$n gen/w$n/rules_staged.h - 16 out/y-$n-{}.json 10 - W_WALK 2>/dev/null > out/y-$n-{}.txt"
  local b=$(for i in 0 1 2 3 4 5; do echo "$(sed 's/.*cycles, \([0-9]*\) cycles a node.*/\1/' out/y-$n-$i.txt) $i"; done | sort -n | head -1 | cut -d' ' -f2); echo "$n: $(cat out/y-$n-$b.txt)"
  SEED=0 $r bin/order2 out/trace-$n gen/w$n/rules_staged.h - 8 out/ym-$n.json 0 - W_MOVES 2>/dev/null > /dev/null; python3 -c "import json; json.dump(json.load(open('out/y-$n-$b.json')) + json.load(open('out/ym-$n.json')), open('orders/$n.json', 'w'))"; }
order fold --fold 0.9; order both --fold 0.9 --land 0.1; order land --land 0.1; order more --fold 0.6 --land 0.03
card() { WENT=orders/went-k.json ORDER2=orders/$3.json PLAYER=$2 FOLD=$4 LAND=$5 $r ./build.sh staged rustduck $1 > out/build-$1.txt 2>&1; echo "$1 $?: $(grep -A4 warp_k gen/$1/nvcc.log | grep -oE "Used [0-9]+ registers|[0-9]+ bytes spill stores" | tr '\n' ' ')"; }
card fa k staged; card fb k fold 0.9; card fc k both 0.9 0.1; card fd k land "" 0.1; card fe k more 0.6 0.03
card fas s staged; card fcs s both 0.9 0.1; card fds s land "" 0.1; card fes s more 0.6 0.03; card fat t staged; card fct t both 0.9 0.1; card fet t more 0.6 0.03
for x in "both 0.9 0.1" "more 0.6 0.03"; do set -- $x; for p in k s t; do WENT=orders/went-k.json ORDER2=orders/$1.json PLAYER=$p FOLD=$2 LAND=$3 $r ./build.sh stand rustduck st-$1$p > out/b-$1$p.txt 2>&1 || head -5 out/b-$1$p.txt; done; done
for x in both more; do for f in "k5k k k" "s5k s s" "ksets k t"; do set -- $f; echo "$x $1: $(NET=${NET:-$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue} $r ./stand.sh stand-st-$x$3 $1 $2 2>&1 | grep -E "IDENT|NO ANS" | tail -1)"; done; done; echo ROUND5-DONE
