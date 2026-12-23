#!/bin/bash
# gen.sh NAME FIRST PAIRS RATE: leaves from self-play of today's head, then their labels; run on a server, four CPUs.
# NAME: output leaves/NAME.txt; FIRST, PAIRS: block of gen-openings.txt (training hours of T80, never the match openings).
# The engine must hold NNUE cc39ca13 (scale 309). The two sides differ only in simulations (1,600 and 2,400), so that the two games of an opening differ.
set -euo pipefail; cd "$(dirname "$0")"; name=$1; N=$PWD/nets; export PYTHONPATH=$PWD/py; mkdir -p leaves dump/$name
[ ! -e leaves/$name.txt ] || { echo "$name is done"; exit 0; }
rm -rf dump/$name leaves/$name.*; mkdir -p dump/$name  # of an interrupted run
C="MCTS_VNET=$N/own-B.bin MCTS_NET=$N/policy-18-more.mcn MCTS_QMODE=1 MCTS_ROOTPUCT=1 MCTS_NRESOLVE=1 MCTS_NNUE_SCALE=309 MCTS_VSPREAD=1.0 MCTS_VREF=0.25 MCTS_PTEMP=1.2 MCTS_XCLIP=8"
E="env $C MCTS_DUMP_RATE=$4"
python3 match/tc_match.py --a "$E MCTS_DUMP=$PWD/dump/$name/a $PWD/mcts_uci" --b "$E MCTS_DUMP=$PWD/dump/$name/b $PWD/mcts_uci" --nodes 1600 --nodes-b 2400 \
  --openings gen-openings.txt --skip "$2" --pairs "$3" --concurrency 4 --jsonl leaves/$name.jsonl > leaves/$name.log
[ "$(wc -l < leaves/$name.jsonl)" = $((2 * $3)) ] || { echo "$name: $(wc -l < leaves/$name.jsonl) games instead of $((2 * $3)) (openings used up?)"; exit 1; }
ls dump/$name | sort > leaves/$name.files
for k in 0 1 2 3; do awk "NR % 4 == $k" leaves/$name.files | sed "s#^#dump/$name/#" > leaves/$name.list$k; python3 label.py ./rustduck 1000 $k leaves/$name.$k.txt leaves/$name.list$k & done
wait; [ "$(ls leaves/$name.[0-3].txt | wc -l)" = 4 ] || { echo "labelling failed"; exit 1; }
cat leaves/$name.[0-3].txt > leaves/$name.part && mv leaves/$name.part leaves/$name.txt && rm leaves/$name.[0-3].txt leaves/$name.list?
echo "$name: $(wc -l < leaves/$name.txt) labelled leaves of $((2 * $3)) games, $(cat dump/$name/* | wc -l) dumped"; rm -r dump/$name
