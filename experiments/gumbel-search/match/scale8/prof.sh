#!/bin/bash
# prof.sh ENGINE THREADS MS OUT [EVENT] [COPIES]: perf by function of searches of positions.txt (the build with symbols)
cd "$(dirname "${BASH_SOURCE[0]}")"; . ./env.sh
export MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/vnet.bin MCTS_BIGNET=$EL/bignet.mcn $(cat $T80/played-settings.txt) MCTS_THREADS=$2 MCTS_CREW=1 MCTS_CONVERT=0 MCTS_PARSTAT=1
feed() { echo uci; echo isready; head -${LINES_:-60} ../speed/positions.txt | sed "s/^position.*/&\ngo movetime $3/"; echo quit; }
for k in $(seq 2 ${6:-1}); do feed x x $3 | taskset -c $((k - 1)) "$1" > /dev/null 2>&1 & done
feed x x $3 > $4.in
taskset -c 0-$(($2 - 1)) perf record -q -F 1999 -e ${5:-cycles} -g -o $4.perf "$1" < $4.in > $4.txt 2>&1
wait
perf report -i $4.perf --no-children -g none --percent-limit 0.4 --stdio 2> /dev/null | grep -v '^#' | grep -v '^$' | cut -c1-150 > $4.rep
head -45 $4.rep
