#!/bin/bash
# variant.sh COMMIT NAME [CPUS]: the engine of COMMIT, profile-guided, as ~/scale0101/bin/NAME (nets from the checkout el)
set -eu
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"; mkdir -p $W/bin
V=${VAR:-$W/var}; [ -d $V ] || git -C $EL worktree add -q --detach $V $1
cd $V; git checkout -q --detach $1
cp -n $EL/experiments/chesscore-nnue/net/{nnue,rel}.bin experiments/chesscore-nnue/net/ || true
export RUSTFLAGS="-C target-cpu=native" MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/vnet.bin MCTS_BIGNET=$EL/bignet.mcn $(cat $T80/played-settings.txt)
taskset -c ${3:-4-7} experiments/gumbel-search/pgo.sh $W/bin/$2 > $W/bin/$2.log 2>&1; ls -la $W/bin/$2
