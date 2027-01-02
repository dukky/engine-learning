#!/bin/bash
# writes the pins of corr-0101.sh: once, in the folder that will train, after the last change
cd "$(dirname "$0")" || exit 1; I=/mnt/d/mcts-nets/own-out
sha256sum "$PWD"/{corr-0101.sh,pack8.py} "$HOME/agent-runs/ne-kbband/bin/nnue-trainer-cuda" $I/own-B-long-quiet.bin $I/own-A-quiet.bin /mnt/e/mcts-policy-0101/corr/K186n-val.bin > corr-0101.sha256
sha256sum /mnt/e/mcts-policy-0101/corr/K186n.bin /mnt/e/mcts-policy-0101/corr/K186n-b.bin | tee corr-0101.labels; cat corr-0101.sha256
