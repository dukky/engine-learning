#!/bin/bash
# Build the CPU evaluator and full-search adapter from a committed Rustduck ref.
set -euo pipefail
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "usage: $0 /path/to/rustduck [ref]" >&2
    exit 2
fi
repo=$(cd "$1" && pwd)
ref=$(git -C "$repo" rev-parse --verify "${2:-HEAD}^{commit}")
cd "$(dirname "$0")"
dest=$(pwd)/bin
mkdir -p "$dest"
scratch="$dest/.rustduck-build/$ref"
mkdir -p "$scratch"
git -C "$repo" archive "$ref" Cargo.toml src net/nnue.bin | tar -x -C "$scratch"
cat rustduck_bridge.rs port/bridge_prim.rs > "$scratch/src/experiment_bridge.rs"
# The port's primitives need a few private items of the search; visibility only, in this snapshot.
sed -i.bak -E 's/^fn (see|see_ge|stalemated)\(/pub(crate) fn \1(/' "$scratch/src/search.rs"
# Disable the implicit binary target in this snapshot. The library reuses its source.
awk '{print} /^\[package\]$/ {print "autobins = false"}' "$scratch/Cargo.toml" > "$scratch/bridge-Cargo.toml"
mv "$scratch/bridge-Cargo.toml" "$scratch/Cargo.toml"
printf '\nmod experiment_bridge;\n' >> "$scratch/src/main.rs"
printf '\n[lib]\npath = "src/main.rs"\ncrate-type = ["cdylib"]\n' >> "$scratch/Cargo.toml"
RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-A dead_code" cargo build --release --lib --offline ${FEATURES:+--features $FEATURES} -j 1 --manifest-path "$scratch/Cargo.toml"
lib="$scratch/target/release/librustduck.dylib"; [ -e "$lib" ] || lib="${lib%.dylib}.so"  # Linux; the programs do not mind the name
cp "$lib" "$dest/librustduck_bridge.dylib"
printf '%s\n' "$ref" > "$dest/rustduck_bridge.ref"
printf 'Rustduck %s -> %s/librustduck_bridge.dylib\n' "$ref" "$dest"
