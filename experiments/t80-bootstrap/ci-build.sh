#!/bin/bash
# ci-build.sh: our engine with Rustduck's net with attack inputs, gated on this CPU -> ./mcts; the policy net -> ./policy.mcn
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
C=2bfc4f3d8e3228ca7b48bc26876e02886c5b2fd8 N=experiments/chesscore-nnue/net T=experiments/t80-bootstrap
for f in nnue rel; do curl -sSfL -o $N/$f.bin "https://raw.githubusercontent.com/dukky/rustduck/$C/net/$f.bin"; done
echo "4a2e74e1b887d795867b33e03d899ce1  $N/nnue.bin
e886f2ddc33f34d12023a3bf7c4244d8  $N/rel.bin" | md5sum -c
export RUSTFLAGS="-C target-cpu=native"
cargo build -q --release --manifest-path experiments/gumbel-search/Cargo.toml --bin mcts_uci
cargo build -q --release --manifest-path experiments/chesscore/Cargo.toml --bin perft_bench
cp experiments/gumbel-search/target/release/mcts_uci mcts
cat $T/nets/policy-2048-long.mcn.a $T/nets/policy-2048-long.mcn.b > policy.mcn
echo "0d0c5e25b191068e500288ad1b9df91a2ce4e6c0512be5ad709ac69a21920a82  policy.mcn" | sha256sum -c
curl -sSfL -o own-K186.bin "https://raw.githubusercontent.com/dukky/engine-learning/nets-own/own-K186.bin"
echo "fdff7948b58b86ad2426d2194c2ddb27b97a0db39b338e7e8b26a77f97691736  own-K186.bin" | sha256sum -c
GATE_NNUE=2bfc4f3d python3 experiments/gumbel-search/match/gate.py ./mcts experiments/chesscore/target/release/perft_bench $T/nets
