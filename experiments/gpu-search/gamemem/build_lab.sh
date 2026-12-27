#!/bin/bash
# gamemem/build_lab.sh RUSTDUCK_REPO [REF]: the engine with changeable tables (lab.patch, memlab.rs; now for release 1.1) as a library, bin/liblab.so
set -euo pipefail
repo=$(cd "$1" && pwd); ref=$(git -C "$repo" rev-parse --verify "${2:-v1.1}^{commit}"); cd "$(dirname "$0")/.."; d=$PWD/bin/.lab/$ref; rm -rf "$d/src"; mkdir -p "$d"
git -C "$repo" archive "$ref" Cargo.toml src net/nnue.bin | tar -x -C "$d"
patch -s -d "$d" -p1 < gamemem/lab.patch; cp gamemem/memlab.rs gamemem/coro.rs "$d/src/"
cat gamemem/bridge_clock.rs port/bridge_prim.rs > "$d/src/experiment_bridge.rs"
sed -i.bak -E 's/^fn (see|see_ge|stalemated|clock_limits|threefold|insufficient_material|splitmix64|random_opening)\(/pub(crate) fn \1(/' "$d"/src/{search,datagen}.rs
awk '{print} /^\[package\]$/ {print "autobins = false"}' "$d/Cargo.toml" > "$d/c"; mv "$d/c" "$d/Cargo.toml"
printf '\nmod experiment_bridge;\n' >> "$d/src/main.rs"; printf '\n[lib]\npath = "src/main.rs"\ncrate-type = ["cdylib"]\n' >> "$d/Cargo.toml"
RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-A dead_code -A unused" cargo build --release --lib --offline --features tune -j 1 --manifest-path "$d/Cargo.toml"
l=$d/target/release/librustduck; cp "$l.so" bin/liblab.so 2>/dev/null || cp "$l.dylib" bin/liblab.so
