#!/bin/bash
# Card turn of at most 20 minutes: (1) exactness, (2) the growing list of matches (--follow), (3) which openings say most, (4) briefly, the clock check
# before a warp's second pass (--late), which concerns this step kernel only.
#   Run by turn.sh, which holds card.lock. Programs come from `late.sh build` beforehand, on the CPU. Output: $O.
# FIXED BEFOREHAND
#   1. Exactness: the engine's reference searches, and one small match whose games must be the same, move, score, depth and nodes. A failure ends it.
#   2. Openings: A with 5,000 nodes a move against B with 3,500, a known and large difference, 1,500 pairs on each of three sets: as today (the net alone, at most 80),
#      searched and at most 170, searched and from 60 to 140. Information a pair = (Elo / its standard error) squared / pairs; an hour: divided by the plies a pair.
#      60 to 140 becomes the rule if its information an hour is 10% or more above that of "at most 170"; else at most 170. Two sets differ by about +-10% from
#      noise alone (1 standard error), so a small gain cannot be shown; a large difference between players is assumed to rank the sets as a small one would.
#   3. The clock check: one screen of three settings, the best against today's twice in turn. Kept if it is 2% or more ahead both times.
#   27,000 small games are not tried: with four waves of warps a launch the check can gain little.
D=${D:-$HOME/agent-runs/gpu-search-speed/day2}; cd "$D" || exit 1
NET=$D/n3/A.nnue:a+skip; REF=$HOME/agent-runs/gpu-net-cheaper/ref; O=${O:-$HOME/agent-runs/gpu-search/data-1224/late.txt}; R="nice -n 10 taskset -c 4,5"
T="tt=0 tt8=4096 cont=14 corr=12 keep=7"; X="-DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096"
if [ "$1" = build ]; then
  PLAYER=" " bash bld.sh thr late -DRG_TUNE -DRG_MATCH -DRG_SHARE -DNF_GENERAL -DNF_CHEAP=5 $X
  PLAYER=" " bash bld.sh thr lnet -DRG_MATCH -DNF_GENERAL -DNF_CHEAP=5 $X
  exit
fi
END=$(($(date +%s) + ${LIMIT:-1200})); left() { echo $((END - $(date +%s))); }
say() { echo "$*" >> "$O"; }
trap 'say "LATEDONE $(date -u +%FT%TZ)"' EXIT
run() { local s=$1; shift; [ $s -gt $(left) ] && { say "out of time"; exit 1; }; timeout -k 5 $s $R "$@"; }
say "# $(cat thr/COMMIT), $(date -u +%FT%TZ), $(/usr/lib/wsl/lib/nvidia-smi --query-gpu=power.limit,memory.free --format=csv,noheader)"
ref() { local l=$(run 60 bin/late --net $NET --ref $REF/$1.ref --lanes $2 --budget $3 --late $4 --a "$T eval=15" 2>&1 | grep IDENT); say "exact $1, passes $3, limit $4: $l"; set -- $l; [[ "$l" == *" 0 overflows" ]] && [ "$2" = "$4" ] || { say "NOT EXACT: ending"; exit 1; }; }
ref g5k 1000 2 0; ref g5k 1000 2 60000; ref g5k 1000 4 120000; ref g2k 1000 3 90000
S=$(sed -n 's/^set A //p' late.list)
small() { rm -f late.$1*; run 100 bin/late --net $NET --starts starts45k.bin --lanes 256 --budget $2 --late $3 --tune log=late.$1.log,matches=late.list,dump=late.$1,dumped=200 --a "$T eval=15 nodes=1000" > late.$1.out 2>&1; python3 thr/cuda/dumpsum.py late.$1.one late.$1.two; }
a=$(small a 2 0); b=$(small b 4 100000); say "256 games, no limit: $a"; say "256 games, 4 passes and a limit: $b"; [ -n "$a" ] && [ "$a" = "$b" ] || { say "GAMES DIFFER: ending"; exit 1; }
# the growing list: two matches at the start, a third written while they are played
n="$D/n3/A.nnue:a+skip"; { echo "A1 A2 200 44000 $n $n"; echo "A3 A4 200 44200 $n $n"; } > follow.list
(sleep 15; echo "A5 A6 100 44400 $n $n" >> follow.list) &
run 150 bin/lnet --matches follow.list --follow 1 --starts starts45k.bin --nodes 1000 --lanes 600 --budget 2 --a "$T eval=15" 2>&1 | grep "MATCH\|ADDED\|^ALL" | cut -c1-200 >> "$O"
run 720 bin/late --net $NET --starts openings3.bin --lanes 6016 --budget 2 --tune log=open3.log,matches=open3.list,dump=$HOME/agent-runs/gpu-search/games/1226-gpuspeed-openings,dumped=100000 --end-study 600:8:20:16:80,600:4:20:16:60,500:8:20:16:60,400:8:20:16:60 --a "$T eval=15 nodes=5000" 2>/dev/null | grep "BOUT\|END RULE\|OVER\|NOT FIN" | cut -c1-260 >> "$O"
# the net script still counts losses and builds an engine on our cores for some minutes: no timing before it is through
[ -n "$QUIET" ] && for i in $(seq 1 50); do grep -qE "$QUIET" "$QUIETLOG" && ! pgrep -f '[n]et_data_engine.sh' > /dev/null && break; sleep 6; done; say "timing begins $(date -u +%T), $(left) s left"
speed() { rm -f late.sp; local v=$(run 58 ${BIN:-bin/late} --net $NET --starts starts45k.bin --lanes ${4:-5504} --budget $2 $([ -z "$BIN" ] && echo "--late $3") --tune log=late.sp,iterations=1500,pairs=8,every=10,seconds=40 --a "$T eval=16 nodes=25000" 2>&1 | grep "^exact" | tail -1 | cut -d' ' -f2); say "$1 passes $2 limit $3 games ${4:-5504}: ${v:-0} M nodes/s"; echo "${v:-0}"; }
best=0; at=""
speed today 2 0 > /dev/null
for c in "2 90000" "2 140000" "3 140000"; do set -- $c; v=$(speed screen $1 $2); awk "BEGIN{exit !($v > $best)}" && { best=$v; at=$c; }; done
for i in 1 2; do speed new $at > /dev/null; speed today 2 0 > /dev/null; done
