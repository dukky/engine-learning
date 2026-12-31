#!/bin/bash
# run75.sh NAME TC SHARE SKIP PAIRS NET: ours (A, SHARE of Lc0's clock) against Lc0 (B), 8 threads each, one game at a time
cd ~/cores1231/el/experiments/gumbel-search/match; . cores/env.sh; export OMP_NUM_THREADS=1
python3 tc_match.py --a "$(OURS 8)" --b "$W/el/opp/lc0-dnnl --weights=$W/el/opp/$6.pb.gz" --a-time $3 --tc $2 --b-option Threads=8 --b-option MinibatchSize=32 \
  --openings $T80/openings-l.txt --skip $4 --pairs $5 --concurrency 1 --pin 0,1,2,3,4,5,6,7 --jsonl ~/cores1231/games/games-$1-0.jsonl > ~/cores1231/games/$1.log 2>&1
