#!/bin/bash
# Tiny strength ladder for the Gumbel-MCTS experiment (fixed sims/move,
# handcrafted value + uniform policy, no net).  Anchors are the weak CCRL
# Blitz 1CPU-rated engines from the eval-only session; adjust EV/GB/FC to
# point at your builds.  One PGN + log per (sims, anchor) in this directory.
set -u
cd "$(dirname "$0")"
EV="${EV:-$HOME/.hermes/cache/scratch/evalonly}"
GB="${GB:-$HOME/.hermes/cache/scratch/engine-learning/experiments/gumbel-mcts/target/release/gumbel_uci}"
FC="${FC:-$HOME/.local/bin/fastchess}"
ROUNDS=8

run() {  # sims anchor cmd tc srand
  local sims=$1 name=$2 cmd=$3 tc=$4 srand=$5
  local pgn="ladder-s${sims}-${name}.pgn"
  local log="ladder-s${sims}-${name}.log"
  if [ -s "$pgn" ]; then
    echo "skip $pgn (exists)"
    return
  fi
  rm -f "$pgn"
  echo "=== sims=$sims vs $name tc=$tc srand=$srand"
  timeout 1200 "$FC" \
    -engine cmd="$GB" name=GumbelMcts option.Sims="$sims" \
    -engine cmd="$cmd" name="$name" \
    -each tc="$tc" \
    -openings file="$EV/openings.pgn" format=pgn order=random plies=10 \
    -srand "$srand" -rounds "$ROUNDS" -repeat -concurrency 2 \
    -resign movecount=3 score=600 \
    -draw movenumber=40 movecount=8 score=10 \
    -pgnout file="$pgn" notation=san >"$log" 2>&1
  grep -E "^Games:|Time forfeit|Finished match" "$log" | tail -3
}

ANCHORS=(
  "Pasteque000|$EV/src/pasteque-000/pasteque|2+0.1"
  "Monchester|$EV/wrappers/monchester.sh|3+1"
  "Algae|$EV/src/algae/src/algae-bmi2|2+0.1"
  "Megalodon|$EV/src/megalodon/megalodon|2+0.1"
  "Quokka|$EV/src/quokka/quokka|2+0.1"
  "Minnow|$EV/src/minnow/minnow|2+0.1"
)

for sims in 64 256 1024; do
  i=0
  for spec in "${ANCHORS[@]}"; do
    i=$((i+1))
    name=${spec%%|*}; rest=${spec#*|}; cmd=${rest%%|*}; tc=${rest#*|}
    run "$sims" "$name" "$cmd" "$tc" "$((1000 + sims / 8 + i))"
  done
done
echo ALL-DONE
