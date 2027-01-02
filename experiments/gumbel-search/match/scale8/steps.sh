#!/bin/bash
# steps.sh THREADS "CPUS" ROUNDS OUT: question 90, the builds m1.. one after the other against the old one (played also as its own control)
cd "$(dirname "${BASH_SOURCE[0]}")"; . ./env.sh; mkdir -p $W/q82; B=$W/bin
export CPUS="$2" MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/vnet.bin MCTS_BIGNET=$EL/bignet.mcn $(cat $T80/played-settings.txt)
a="old=$EL/mcts:$1:1 null=$EL/mcts:$1:1"; for m in ${BUILDS:-m1 m2 m3 m4 m5}; do a="$a $m=$B/$m:$1:1"; done
GAMES=${GAMES:-40} python3 split.py $W/q82/$4.json $3 ${MS:-250} $a; python3 show.py $W/q82/$4.json old
