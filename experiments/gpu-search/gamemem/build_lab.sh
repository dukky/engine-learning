#!/bin/bash
# gamemem/build_lab.sh RUSTDUCK_REPO [REF]: the engine with changeable tables (lab.patch for release 1.1, lab-shared.patch for an engine whose search is src/shared/rules.rs; memlab.rs) as a library, bin/liblab.so
set -euo pipefail
repo=$(cd "$1" && pwd); ref=$(git -C "$repo" rev-parse --verify "${2:-v1.1}^{commit}"); cd "$(dirname "$0")/.."; d=$PWD/bin/.lab/$ref; rm -rf "$d/src"; mkdir -p "$d"
git -C "$repo" archive "$ref" Cargo.toml src net | tar -x -C "$d"
p=gamemem/lab.patch
if [ -e "$d/src/shared/rules.rs" ]; then  # an engine with the shared rules
  p=gamemem/lab-shared.patch
  printf '\npub(crate) fn stalemated(board: &mut Board, moves: &mut Vec<Move>) -> bool {\n    let own = &board.bb.pieces[color_index(board.side_to_move)];\n    own[1] | own[2] | own[3] | own[4] == 0 && no_king_or_pawn_move(board, moves)\n}\n' > "$d/stale.rs"
fi
if grep -q "fn uci_options" "$d/src/tunables.rs"; then  # from 1.1.0 on that function has another name and body
  sed 's/^             pub(crate) fn print_uci_options() {}$/             pub(crate) fn uci_options() -> String {\n                 String::new()\n             }/; s/^@@ -26,26 +26,28 @@/@@ -26,28 +26,30 @@/' $p > "$d/lab.patch"; p=$d/lab.patch
fi
patch -s -d "$d" -p1 < $p; [ ! -e "$d/stale.rs" ] || cat "$d/stale.rs" >> "$d/src/search.rs"
 cp gamemem/memlab.rs gamemem/coro.rs "$d/src/"
cat gamemem/bridge_clock.rs port/bridge_prim.rs > "$d/src/experiment_bridge.rs"
sed -i.bak -E 's/^fn (see|see_ge|stalemated|clock_limits|threefold|insufficient_material|splitmix64|random_opening)\(/pub(crate) fn \1(/' "$d"/src/{search,datagen}.rs
awk '{print} /^\[package\]$/ {print "autobins = false"}' "$d/Cargo.toml" > "$d/c"; mv "$d/c" "$d/Cargo.toml"
printf '\nmod experiment_bridge;\n' >> "$d/src/main.rs"; printf '\n[lib]\npath = "src/main.rs"\ncrate-type = ["cdylib"]\n' >> "$d/Cargo.toml"
RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-A dead_code -A unused" cargo build --release --lib --offline --features tune -j 1 --manifest-path "$d/Cargo.toml"
l=$d/target/release/librustduck; cp "$l.so" bin/liblab.so 2>/dev/null || cp "$l.dylib" bin/liblab.so
