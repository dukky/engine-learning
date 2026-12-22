#!/bin/bash
# The MCTS engine with its match settings. One thread is the ordinary sequential search; needs MT (directory of the experiments tree and builds,
# built with Rustduck's newer NNUE, cc39ca13: that is what MCTS_NNUE_SCALE=309 belongs to).
MT=${MT:-$HOME/agent-runs/mcts-threads}
export MCTS_NET=$MT/t80-bootstrap/nets/p1b.mcn MCTS_VNET=$MT/t80-bootstrap/nets/v1.mcn MCTS_QMODE=1 MCTS_ROOTPUCT=1 MCTS_NRESOLVE=1 MCTS_NNUE_SCALE=309 MCTS_PARSTAT=1
# "shared" as the first argument: one thread, but on the shared tree
[ "$1" = shared ] && { export MCTS_PAR=1; shift; }
exec $MT/target/release/mcts_uci "$@"
