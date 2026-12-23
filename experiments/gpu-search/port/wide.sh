#!/bin/sh
# The wide exactness check of rd_lane.h on the CPU: searches at several budgets and table sizes, then games
# with kept state. Prints one line a set; any DIFF or a count short of the total is a failure (exit 1).
cd "$(dirname "$0")/.."
bad=0
c() { nice ./bin/lanecheck bin/rustduck.nnue "$@" > bin/c.out 2>&1 || bad=1; echo "$(grep -c DIFF bin/c.out) diffs; $(tail -1 bin/c.out)"; }
c --n 400 --nodes 1000 tt=9 cont=0 corr=10
c --n 400 --nodes 2000 --plies 250 --seed 3 tt=9 cont=12 corr=10
c --n 60 --nodes 8000 tt=12
c --n 100 --nodes 5000 --seed 12 tt=8 cont=0 corr=0 counter=0 capture=0 threat=0
c --n 100 --nodes 0 --depth 8 --seed 13
nice ./bin/rdsearch_emu --net bin/rustduck.nnue --starts bin/desk/starts.bin --nodes 300 --lanes 24 --games 24 --budget 9 keep=7 --dump bin/t.games | tail -1
c --nodes 300 --games bin/t.games --starts bin/desk/starts.bin tt=9 cont=0 corr=10 keep=7
[ $bad = 0 ] && echo "WIDE CHECK PASSED" || { echo "WIDE CHECK FAILED"; exit 1; }
