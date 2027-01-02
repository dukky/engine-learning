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
# the policy net: rows-full-1024 (question 82); its order of units is in the engine (gumbel-search/orders), and the played settings refuse a net without one
curl -sSfL -o policy.mcn "https://raw.githubusercontent.com/dukky/engine-learning/nets-own/rows-full-1024.mcn"
echo "ac3cc4b982a00d286c135a70d4ffc96976a2df48023c2d5546af418ab9b1fce6  policy.mcn" | sha256sum -c
# the big policy net of the pair, rows-full-2048 (question 107): only the one-thread search asks it; two parts, for a file may have 100 MB there
for x in a b; do curl -sSfL "https://raw.githubusercontent.com/dukky/engine-learning/nets-own/rows-full-2048.mcn.$x"; done > bignet.mcn
echo "d2899d14f6b4ac2b4e007addff48fb1d745bfc888b2c4fab3d5a0708a166140f  bignet.mcn" | sha256sum -c
# the correction net: own-K186n (question 104). The file is called vnet.bin whatever net it is, so that a folder with an older build fails instead of playing the old net
curl -sSfL -o vnet.bin "https://raw.githubusercontent.com/dukky/engine-learning/nets-own/own-K186n.bin"
echo "78a0406d8b59bc136eb6a3d3e03d32df09684e550b26c8acd25c0844a1965511  vnet.bin" | sha256sum -c
# a net under test, if the branch names one (ci-newnet.env: NAME, SHA, ORDERSHA; the net and its order of units lie on nets-own) -> ./new.mcn and ./new.mcn.order
O=${NETS_URL:-https://raw.githubusercontent.com/dukky/engine-learning/nets-own}; export PGO_NETS="$PWD/policy.mcn@"
if [ -s $T/ci-newnet.env ]; then
  . $T/ci-newnet.env
  curl -sSfL -o new.mcn "$O/$NAME.mcn"; curl -sSfL -o new.mcn.order "$O/$NAME.mcn.order"
  echo "$SHA  new.mcn
$ORDERSHA  new.mcn.order" | sha256sum -c
  export PGO_NETS="$PWD/new.mcn@ $PWD/policy.mcn@"  # both sides of the match, each as it plays
fi
# built with a profile of its own searches, under the settings that are played (the same searches, 1 to 2% faster)
rustup component add llvm-tools
MCTS_NET=$PWD/policy.mcn MCTS_BIGNET=$PWD/bignet.mcn MCTS_VNET=$PWD/vnet.bin \
  env $(cat experiments/t80-bootstrap/played-settings.txt) experiments/gumbel-search/pgo.sh "$PWD/mcts"
# the played net under the played settings starts (they refuse a net whose order of units is not known)
printf 'uci\nisready\nposition startpos\ngo nodes 2000\nquit\n' | env MCTS_NET=$PWD/policy.mcn MCTS_BIGNET=$PWD/bignet.mcn MCTS_VNET=$PWD/vnet.bin $(cat $T/played-settings.txt) ./mcts | grep '^bestmove'
GATE_NNUE=2bfc4f3d python3 experiments/gumbel-search/match/gate.py ./mcts experiments/chesscore/target/release/perft_bench $T/nets
