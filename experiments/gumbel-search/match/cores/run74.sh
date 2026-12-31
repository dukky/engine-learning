#!/bin/bash
# run74.sh NAME THREADS SHARE SKIP PAIRS: Rustduck (A) with SHARE of our clock (10+0.1)
cd ~/cores1231/el/experiments/gumbel-search/match; . cores/env.sh; mkdir -p ~/cores1231/games
if [ $2 = 1 ]; then P="0;1;2;3;4;5;6;7"; C=8; else P="0,1,2,3,4,5,6,7"; C=1; fi
python3 tc_match.py --a "$RD" --b "$(OURS $2)" --a-option Threads=$2 --a-option Hash=256 --a-option "Move Overhead=1" --a-time $3 --tc 10+0.1 \
  --openings $T80/openings-l.txt --skip $4 --pairs $5 --concurrency $C --pin "$P" --jsonl ~/cores1231/games/games-$1-0.jsonl > ~/cores1231/games/$1.log 2>&1
