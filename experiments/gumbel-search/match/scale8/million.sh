#!/bin/bash
# million.sh "CPUS": question 92, the screen; stops and starts again at the setting it was at
cd "$(dirname "${BASH_SOURCE[0]}")"; . ./env.sh; export CPUS="$1" OP OURS="$EL/mcts" RD MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/vnet.bin MCTS_BIGNET=$EL/bignet.mcn $(cat $T80/played-settings.txt); Q=$W/q92; M=1000000; mkdir -p $Q
python3 settle.py run $Q/pos.txt $Q/db.json base=$M half=500000 grow14=$M:MCTS_CGROW=1.4 grow10=$M:MCTS_CGROW=1.0 grow03=$M:MCTS_CGROW=0.34 puct14=$M:MCTS_CPUCT=1.396 puct25=$M:MCTS_CPUCT=2.476 noise=1030000 double=2000000 \
  ptemp15=$M:MCTS_PTEMP=1.5 ptemp20=$M:MCTS_PTEMP=2.05 spread04=$M:MCTS_VSPREAD=0.4 spread10=$M:MCTS_VSPREAD=1.0 fpu25=$M:MCTS_FPU=0.25 fpu50=$M:MCTS_FPU=0.5
