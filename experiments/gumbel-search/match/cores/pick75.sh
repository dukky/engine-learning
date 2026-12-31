#!/bin/bash
cd ~/cores1231/el/experiments/gumbel-search/match; . cores/env.sh; export OMP_NUM_THREADS=1; O=$W/el/opp
p() { python3 tc_match.py --a "$O/lc0-dnnl --weights=$O/744204.pb.gz" --b "$O/lc0-dnnl --weights=$O/$1.pb.gz" --tc 60+0.6 --a-option Threads=1 --b-option Threads=1 --openings $T80/openings-l.txt --skip 800 --pairs 16 --concurrency 4 --pin "$2" --jsonl ~/cores1231/games/games-pick-$1-0.jsonl > ~/cores1231/games/pick-$1.log 2>&1; }
p 791556 "0;1;2;3" & p 42850 "4;5;6;7" & wait; echo done > ~/cores1231/pick.done
