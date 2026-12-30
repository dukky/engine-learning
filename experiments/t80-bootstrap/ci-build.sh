#!/bin/bash
# ci-build.sh: our engine with Rustduck's net with attack inputs, profile-guided, gated on this CPU -> ./mcts; the policy net -> ./policy.mcn
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
C=2bfc4f3d8e3228ca7b48bc26876e02886c5b2fd8 N=experiments/chesscore-nnue/net T=experiments/t80-bootstrap
for f in nnue rel; do curl -sSfL -o $N/$f.bin "https://raw.githubusercontent.com/dukky/rustduck/$C/net/$f.bin"; done
echo "4a2e74e1b887d795867b33e03d899ce1  $N/nnue.bin
e886f2ddc33f34d12023a3bf7c4244d8  $N/rel.bin" | md5sum -c
export RUSTFLAGS="-C target-cpu=native"
cargo build -q --release --manifest-path experiments/chesscore/Cargo.toml --bin perft_bench
for x in a b; do curl -sSfL "https://raw.githubusercontent.com/dukky/engine-learning/nets-own/policy-2048-xl.mcn.$x"; done > policy.mcn
echo "ff537cc7fafd4d7e77292df25a4716bf3d9072466150e1012e14fbc6dc9dbe39  policy.mcn" | sha256sum -c
curl -sSfL -o own-K186.bin "https://raw.githubusercontent.com/dukky/engine-learning/nets-own/own-K186.bin"
echo "fdff7948b58b86ad2426d2194c2ddb27b97a0db39b338e7e8b26a77f97691736  own-K186.bin" | sha256sum -c
# built with a profile of its own searches, under the settings that are played (the same searches, a few percent faster)
rustup component add llvm-tools
MCTS_NET=$PWD/policy.mcn MCTS_VNET=$PWD/own-K186.bin MCTS_QMODE=1 MCTS_ROOTPUCT=1 MCTS_NRESOLVE=1 MCTS_NNUE_SCALE=297 \
  MCTS_VSPREAD=1.0 MCTS_VREF=0.25 MCTS_PTEMP=1.2 MCTS_XCLIP=10 experiments/gumbel-search/pgo.sh "$PWD/mcts"
GATE_NNUE=2bfc4f3d python3 experiments/gumbel-search/match/gate.py ./mcts experiments/chesscore/target/release/perft_bench $T/nets
