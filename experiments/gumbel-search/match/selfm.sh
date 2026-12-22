#!/bin/bash
# usage: selfm.sh NAME NODES PAIRS CONC "ENV_A" "ENV_B" [BIN_A BIN_B]  -- self match at equal simulations (laptop, nice'd)
S=/private/tmp/claude-501/s/808620566713/scratchpad/mcts
cd $S/el/experiments/gumbel-search
n=$1; nodes=$2; pairs=$3; c=$4; a=$5; b=$6; ba=${7:-$S/mcts_uci.pf}; bb=${8:-$S/mcts_uci.pf}
base="MCTS_NET=$S/el/experiments/t80-bootstrap/nets/${NET:-r3.mcn} MCTS_QMODE=1 MCTS_ROOTPUCT=1"
exec nice -n 15 /Users/andreasholley/dev/engine-learning/experiments/policy-net/.venv/bin/python match/tc_match.py --a "env $base $a $ba" --b "env $base $b $bb" --nodes $nodes --openings ../t80-bootstrap/openings-t80.txt --pairs $pairs --skip ${SKIP:-0} --concurrency $c --jsonl $S/runs/$n.jsonl > $S/runs/$n.log 2>&1
