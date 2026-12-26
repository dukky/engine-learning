#!/bin/bash
# How many nodes do the node rules ("settled") save at equal strength, at 25,000 nodes a move? Card turn of 26 December after net 2, at most 25 minutes.
# FIXED BEFORE THE FIRST GAME
#   A: settled, soft 16,900, hard stop 59,150, about 0.70 of B's average. B: hard 25,000. 444 KB players, today's constants, 1,500 pairs, openings searched and at
#   most 170 (starts40k-170.bin, 0 to 1,499, used nowhere before). End rule 600:8:20:16:80:200:250: in the 6,000 games of settled, finish and hard at 25,000
#   nodes it changed 30 results in 10,000 and moved the score by 0. It is needed to finish in the slot: the longest games decide the length of a match.
#   Reading: interval contains 0: 30% fewer nodes play as well, within that error. A clearly ahead: 0.6 next. A clearly behind: 0.8. Both averages are reported and the
#   result is corrected for the difference from 0.70 (2 Elo a per cent at 25,000, an estimate). If the time runs out, the first pairs dealt count, and only as far as they go.
#   Exactness first: the engine's reference searches; afterwards the engine replays the first 24 games.
# Known: settled at 5,000 with 0.71 of the nodes -22.7 (-30.0 to -15.4); at 25,000 with 1.04 of the nodes about +89 (two matches added).
D=${D:-$HOME/agent-runs/gpu-search-speed/day2}; cd "$D" || exit 1
NET=$D/n3/A.nnue:a+skip; REF=$HOME/agent-runs/gpu-net-cheaper/ref; O=$HOME/agent-runs/gpu-search/data-1224/level25.txt; R="nice -n 10 taskset -c 4,5"
T="tt=0 tt8=4096 cont=14 corr=12 keep=7"; G=$HOME/agent-runs/gpu-search/games/1226-gpuspeed-level25
if [ "$1" = build ]; then PLAYER=" " bash bld.sh lev level -DRG_TUNE -DRG_MATCH -DRG_SHARE -DNF_GENERAL -DNF_CHEAP=5 -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096; exit; fi
if [ "$1" = arm ]; then  # in the line for the card only when net 2 is on it, so that the gap before it is not taken
  on_card() { local p; for p in $(pgrep nnue-trainer); do grep -q "libcuda" /proc/$p/maps 2>/dev/null && return 0; done; return 1; }
  until [ $(date +%s) -ge $(date -u -d "2026-12-26 18:00" +%s) ] && on_card; do sleep 20; done
  exec bash ~/agent-runs/gpu-search/turn.sh gpuspeed now timeout -k 5 1490 bash lev/cuda/level25.sh
fi
say() { echo "$*" >> "$O"; }
trap 'say "LEVELDONE $(date -u +%FT%TZ)"' EXIT
say "# $(cat lev/COMMIT), $(date -u +%FT%TZ), $(/usr/lib/wsl/lib/nvidia-smi --query-gpu=power.limit,memory.free --format=csv,noheader)"
for q in "g5k 2000" "g2k 1000"; do set -- $q; l=$(timeout 60 $R bin/level --net $NET --ref $REF/$1.ref --lanes $2 --budget 2 --a "$T eval=15" 2>&1 | grep IDENT); say "exact $1: $l"; [[ "$l" == "IDENTICAL $2 of $2 "*" 0 overflows" ]] || { say "NOT EXACT: ending"; exit 1; }; done
{ sed -n '/^set A/p' late.list; echo "match level25 1500 0 n59150:16900:1 n25000:0:0 A A"; } > level25.list; rm -f level25.log
timeout -k 5 1450 $R bin/level --net $NET --starts starts40k-170.bin --lanes 3008 --budget 2 --end 600:8:20:16:80:200:250 --a "$T eval=16 nodes=25000" --tune log=level25.log,matches=level25.list,seconds=1380,dump=$G,dumped=100000 2> level25.err | grep "BOUT\|OVER\|STOPPED\|NOT FIN" | cut -c1-300 >> "$O"
