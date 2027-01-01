#!/bin/bash
# build both engines; the played build, and one with symbols for perf
set -eu
export PATH=$HOME/.cargo/bin:$HOME/scale0101/venv/bin:$PATH
cd ~/scale0101/rd; grep -n "pgo" Makefile | head -5; bash scripts/build-pgo.sh > ../rd-build.log 2>&1; ls -la target/release-pgo/
cd ~/scale0101/el; bash experiments/t80-bootstrap/ci-build.sh > ../el-build.log 2>&1; tail -3 ../el-build.log
cd experiments/gumbel-search
CARGO_PROFILE_RELEASE_DEBUG=line-tables-only CARGO_PROFILE_RELEASE_STRIP=false RUSTFLAGS="-C target-cpu=native -Cprofile-use=$PWD/target/pgo/merged.profdata -Cforce-frame-pointers=yes" cargo build -q --release --target-dir target/sym --bin mcts_uci
cp target/sym/release/mcts_uci ~/scale0101/mcts-sym
echo BUILT
