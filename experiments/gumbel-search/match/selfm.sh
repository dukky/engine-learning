#!/bin/bash
# usage: selfm.sh NAME NODES PAIRS CONC "ENV_A" "ENV_B" [BIN_A BIN_B]  -- self match at equal simulations (laptop, nice'd)
# OUT: directory of the games and logs (default: runs, here). PYTHON: one with python-chess. NET: a file of t80-bootstrap/nets.
cd "$(dirname "$0")/.." || exit 1
OUT=${OUT:-$PWD/match/runs}; mkdir -p "$OUT"
n=$1; nodes=$2; pairs=$3; c=$4; a=$5; b=$6; ba=${7:-$PWD/target/release/mcts_uci}; bb=${8:-$ba}
base="MCTS_NET=$PWD/../t80-bootstrap/nets/${NET:-r3.mcn} MCTS_QMODE=1 MCTS_ROOTPUCT=1"
exec nice -n 15 "${PYTHON:-python3}" match/tc_match.py --a "env $base $a $ba" --b "env $base $b $bb" --nodes "$nodes" --openings ../t80-bootstrap/openings-t80.txt --pairs "$pairs" --skip "${SKIP:-0}" --concurrency "$c" --jsonl "$OUT/$n.jsonl" > "$OUT/$n.log" 2>&1
