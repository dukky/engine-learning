#!/bin/bash
# keep.sh WHO THREADS LIMIT PAIRS SLOTS: question 94, THREADS against one thread at equal nodes, all of this shell's CPUs busy. WHO: rd or an engine of ours
cd "$(dirname "${BASH_SOURCE[0]}")"; . ./env.sh; G=$W/games
if [ $1 = rd ]; then
  R=$W/rda/target/release-pgo/rustduck; o="Hash=256,Move Overhead=1"; n=keeprd$2
  a="$R|$2|$3|$o,Threads=$2"; b="$R|1|$3|$o,Threads=1"
else
  c() { echo "env MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/vnet.bin MCTS_BIGNET=$EL/bignet.mcn $(cat $T80/played-settings.txt) MCTS_THREADS={T} $1"; }
  n=keepours$2; a="$(c $1)|$2|$3|"; b="$(c $1)|1|$3|"
fi
python3 lockstep.py $G/games-$n-0.jsonl $OP 200 $4 $5 "$a" "$b" && python3 ../pairs.py $G/games-$n-0.jsonl
