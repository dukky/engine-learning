#!/bin/bash
# The MCTS engine with its match settings; needs MT (directory of the experiments tree and builds).
MT=${MT:-$HOME/agent-runs/mcts-threads}
export MCTS_NET=$MT/t80-bootstrap/nets/p1.mcn MCTS_VNET=$MT/t80-bootstrap/nets/v1.mcn MCTS_QMODE=1 MCTS_ROOTPUCT=1 MCTS_PAR=1
exec $MT/target/release/mcts_uci "$@"
