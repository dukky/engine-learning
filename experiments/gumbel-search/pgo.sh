#!/bin/bash
# pgo.sh OUT: mcts_uci built with a profile of its own searches (the same searches as a plain build, only faster).
# The settings that are played (MCTS_NET, MCTS_VNET, ...) come from the environment; the embedded nets must be in place.
# Needs llvm-profdata (rustup component add llvm-tools). The profile is this CPU's: build where the engine will run.
set -euo pipefail
[ $# = 1 ] || { echo "usage: pgo.sh OUT" >&2; exit 2; }
out=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$(dirname "$0")"
prof=$(find "$(rustc --print sysroot)" -name llvm-profdata | head -1)
[ -n "$prof" ] || { echo "no llvm-profdata: rustup component add llvm-tools" >&2; exit 1; }
P=$PWD/target/pgo; rm -rf "$P/raw"
flags=${RUSTFLAGS:--C target-cpu=native}
RUSTFLAGS="$flags -Cprofile-generate=$P/raw" cargo build -q --release --target-dir "$P/gen" --bin mcts_uci
# games from the gate's positions, on one thread and on four (the compact tree's two searches)
for t in 1 4; do
  (printf 'uci\nisready\n'; sed -n "s/^position.*/&\ngo nodes $((15000 * t))/p; /^ucinewgame/p" match/gate/positions.txt; echo quit) |
    MCTS_THREADS=$t "$P/gen/release/mcts_uci" > /dev/null
done
"$prof" merge -o "$P/merged.profdata" "$P/raw"
RUSTFLAGS="$flags -Cprofile-use=$P/merged.profdata" cargo build -q --release --target-dir "$P/use" --bin mcts_uci
cp "$P/use/release/mcts_uci" "$out"
