#!/bin/bash
# Builds Rustduck (engine source unpacked in $1, as committed) once for each king layout as a library that loads any
# net of that layout (RD_NETFILE). usage: netmatch_bridges.sh SOURCE OUT layout=CONSTANT=netfile...
set -euo pipefail
src=$(cd "$1" && pwd); out=$(mkdir -p "$2" && cd "$2" && pwd); shift 2
here=$(cd "$(dirname "$0")" && pwd)
for spec in "$@"; do
  IFS== read -r name constant net <<< "$spec"
  [ -e "$out/bridge-$name.so" ] && continue
  w="$out/build-$name"; rm -rf "$w"; mkdir -p "$w/net"; cp -r "$src/src" "$src/Cargo.toml" "$w/"
  cat "$here/rustduck_bridge.rs" "$here/port/bridge_prim.rs" > "$w/src/experiment_bridge.rs"
  sed -i.bak -E 's/^fn (see|see_ge|stalemated)\(/pub(crate) fn \1(/' "$w/src/search.rs"
  sed -i.bak -E "s/^(pub\(crate\) const KING_LAYOUT: KingLayout = )LAYOUT_[A-Z0-9_]+;/\1$constant;/" "$w/src/nnue.rs"
  grep -q "^pub(crate) const KING_LAYOUT: KingLayout = $constant;" "$w/src/nnue.rs" || { echo "$name: layout not set"; exit 1; }
  sed -i.bak '/^\[package\]$/a autobins = false' "$w/Cargo.toml"
  printf '\nmod experiment_bridge;\n' >> "$w/src/main.rs"
  printf '\n[lib]\npath = "src/main.rs"\ncrate-type = ["cdylib"]\n' >> "$w/Cargo.toml"
  cp "$net" "$w/net/nnue.bin"  # only its size matters here
  CARGO_PROFILE_RELEASE_LTO=off RUSTFLAGS="-C target-cpu=native -A dead_code" cargo build --release --lib --offline -j 1 --manifest-path "$w/Cargo.toml" > "$out/build-$name.log" 2>&1 || { tail -5 "$out/build-$name.log"; exit 1; }
  cp "$w"/target/release/lib*.so "$out/bridge-$name.so"
  rm -rf "$w"
  echo "$(date -u +%T) built bridge-$name.so"
done
echo BRIDGES DONE
