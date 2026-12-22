#!/bin/bash
# One match, both sides the same engine unless a command is given; fastchess, opening pairs, normal rules.
# usage: match.sh NAME CPUS CONCURRENCY GAMES FIRST-OPENING CMD_A "each-A" CMD_B "each-B"
#   "each" = fastchess engine settings, e.g. "tc=5+0.05 option.Threads=4" or "nodes=16000"
# env: FASTCHESS, BOOK (epd), OUT (directory), ADJ (adjudication; the scores of the MCTS engine are not used)
set -e
[ $# = 9 ] || { sed -n 2,6p "$0"; exit 64; }
mkdir -p "$OUT"
taskset -c "$2" "$FASTCHESS" -engine name=A cmd="$6" $7 -engine name=B cmd="$8" $9 \
  -openings file="$BOOK" format=epd order=random start="$5" -srand 2212 -repeat -rounds $(($4 / 2)) -games 2 \
  -concurrency "$3" -maxmoves 200 $ADJ -recover -ratinginterval 20 -report penta=true \
  -pgnout file="$OUT/$1.pgn" notation=uci nodes=true timeleft=true > "$OUT/$1.log" 2>&1
echo "== $1"; grep -A6 "^Results of" "$OUT/$1.log" | tail -6
echo "time losses: $(grep -c 'loses on time' "$OUT/$1.log" || true), other: $(grep -ciE 'disconnect|illegal|crash' "$OUT/$1.log" || true)"
