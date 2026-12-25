#!/bin/bash
# Is the search faster with steps and net evaluations in one long kernel (cuda/own.h, --one), for few games on the GTX 1080 Ti?
# LIMITS   At most 25 minutes from the moment the card is ours. Every program has a timeout. Holds card.lock; ends at once if nets-gpu.lock
#          is held. Two CPU threads, nice 10. Nothing is compiled, the power limit is not touched. Under 10.5 GB of the card's memory.
# START    touch GO_ONE in ~/agent-runs/gpu-one-kernel, after the coordinator's yes. STOP_ONE there ends it. ONEDONE closes the log, also after an error.
# CASES    full: 2,112 games, 1 MB of hash and all histories a player. mid: 5,600 games, 700 KB a player. 50,000 nodes a move. small: 4,096 and 30,000
#          games of the small player at 5,000 nodes. TIMING 32 s, the first 8 s left out (full, mid); 25 s (small).
# FIXED BEFOREHAND (25 December, before any run)
#   Forecast for the one kernel against the two in turn, from the card's timings of 25 December (few-games.txt): full 1.1 to 1.25x, mid 0.95 to
#   1.1x, small 30,000 games 0.85x. Two halves with a stream each were forecast at 1.1x too and measured 0.95x, so less is quite possible.
#   1. Exactness first: reference searches, and small matches whose 96 results must be the same line for line. What fails is not timed.
#   2. One round of settings. The best is only a proposal: if it is 3% or more above today's, it is timed again in step 3, three times in turn with today's.
#   3. Kept if the mean is 3% or more above today's and it is ahead in all three rounds. 1.1x was the goal.
cd ~/agent-runs/gpu-one-kernel/src || exit 1
O=~/agent-runs/gpu-one-kernel/onekernel.txt
until [ -e ../GO_ONE ]; do sleep 5; done
say() { echo "$*" >> $O; }
trap 'say "ONEDONE $(date -u +%FT%TZ)"' EXIT
exec 9> ~/agent-runs/gpu-search/card.lock; flock -w 600 9 || { say "card.lock is held: ending"; exit 1; }
END=$(($(date +%s) + 1500))
left() { echo $((END - $(date +%s))); }
ours() { [ ! -e ../STOP_ONE ] || { say "STOP_ONE: ending"; exit 1; }; flock -n -s ~/agent-runs/nets-gpu.lock true || { say "nets-gpu.lock is held: ending"; exit 1; }; [ $(left) -gt $1 ] || { say "out of time: ending"; exit 1; }; }
S=~/agent-runs/gpu-search-speed; D=$S/day2; R="nice -n 10 taskset -c 4,5"; N=$D/n3/A.nnue:a+skip; mkdir -p tr
F="tt=14 cont=-1 corr=14 keep=7 eval=14"; M="tt=0 tt8=8192 cont=14 corr=12 keep=7 eval=14"; ONE=${ONE:-16000}
TODAY_FULL=${TODAY_FULL:-of2 2}; TODAY_MID=${TODAY_MID:-om1 2}  # program and passes, from few-games.txt
run() { local s=$1; shift; ours $((s + 5)); timeout -k 5 $s $R "$@" 9>&-; }
say "# engine-learning $(cat COMMIT), $(date -u +%FT%TZ), $(/usr/lib/wsl/lib/nvidia-smi --query-gpu=power.limit,memory.free --format=csv,noheader), --one $ONE, today's: full $TODAY_FULL, mid $TODAY_MID"
declare -A bad
ref() { local l=$(run 60 bin/$1 --net $N --ref $2 --lanes $4 --budget 2 --one $ONE ${3:+--a "$3"} 2>&1 | grep -v "^bytes\|^card" | tail -1); say "exact $1 one kernel $(basename $2): $l"; set -- $1 $l; [ "$2" = IDENTICAL ] && [ "$3" = "$5" ] && [[ "$l" == *" 0 overflows" ]] || bad[$1]=1; }
for b in of1 of2; do for r in d1k s5k slong; do ref $b $D/tr/$r.ref "" 160; done; done
ref om1 ~/agent-runs/gpu-gamemem/rules/card/off5k.ref "$M" 1000
[ -n "${bad[of1]}${bad[of2]}${bad[om1]}" ] && { say "NOT EXACT: ending"; exit 1; }
printf '%s\n%s\n' "21 2240 1040 4608 90 249 75 17 28 1024 0 0 1056 1143 1940 -260 48" "21 2240 1040 4608 90 249 40 17 28 1024 0 0 1056 1143 1940 0 48" > one.sets
games() { rm -f tr/g.log; run 60 bin/$1 --net $N --starts $D/starts40k.bin --lanes 96 --budget 2 $4 --tune log=tr/g.log,fixed=one.sets,pairs=48,skip=39500 --a "$3 nodes=1000" > /dev/null 2>&1; grep "^I" tr/g.log | cut -d' ' -f3- | sort -n > tr/g.$2; say "match $2: $(wc -l < tr/g.$2) pairs, $(sha256sum < tr/g.$2 | cut -c1-12)"; }
same() { cmp -s tr/g.$1 tr/g.$2 && [ $(wc -l < tr/g.$1) = 48 ] || { say "DIFFERENT GAMES: $1 and $2: ending"; exit 1; }; }
games of2 full "$F"; games of2 full-one "$F" "--one $ONE"; games om1 mid "$M"; games om1 mid-one "$M" "--one $ONE"
same full full-one; same mid mid-one
# t GAMES PLAYER PROGRAM PASSES [OPTIONS]: M nodes/s into V
t() { local g=$1 p=$2 b=$3 u=$4; shift 4; rm -f tr/sp.log
  V=$(run 62 bin/$b --net $N --starts $D/starts40k.bin --lanes $g --budget $u $* --tune log=tr/sp.log,iterations=1500,pairs=8,skip=0,every=8,seconds=32 --a "$p nodes=50000" 2>&1 | tee tr/last.out | grep "^exact" | tail -1 | cut -d' ' -f2)
  say "speed games $g $b passes $u ${*:-two kernels}: ${V:-failed} M nodes/s"; V=${V:-0}; }
small() { local v=$(run 50 bin/os1 --net $N --starts $S/bin/desk/starts.bin --resume $S/q-small5000.games --nodes 5000 --lanes $1 --budget 1 --seconds 25 ${@:2} --a keep=7 2>&1 | grep RESULT | sed 's/.*mnps=\([0-9.]*\).*/\1/'); say "speed small player games $1 ${*:2}: ${v:-failed} M nodes/s"; }
better() { awk "BEGIN{exit !($1 > $2)}"; }
say "== where the time goes in the one kernel"
for x in "2112 of1c 2" "2112 of2c 2" "5600 om1c 2"; do set -- $x; [ $1 = 2112 ] && p=$F || p=$M; t $1 "$p" $2 $3 --one $ONE; grep "^OWN" tr/last.out | sed "s/^/  $1 $2: /" >> $O; done
say "== settings"
t 2112 "$F" $TODAY_FULL; tf=$V; bf=""; best=0
for x in "of1 1" "of1 2" "of2 1" "of2 2"; do t 2112 "$F" $x --one $ONE; better $V $best && { best=$V; bf="$x --one $ONE"; }; done
t 5600 "$M" $TODAY_MID; tm=$V; bm=""; bestf=$best; best=0
for x in "om1 1" "om1 2"; do t 5600 "$M" $x --one $ONE; better $V $best && { best=$V; bm="$x --one $ONE"; }; done
say "best: full $bf, mid $bm"
small 4096; small 4096 --one $ONE; small 30000; small 30000 --one $ONE
say "== the best against today's, in turn"
better $bestf "1.03 * $tf" && af=1 || say "full: not 3% ahead, no second look"; better $best "1.03 * $tm" && am=1 || say "mid: not 3% ahead, no second look"
for i in 1 2 3; do
  [ -n "$af" ] && { t 2112 "$F" $TODAY_FULL; t 2112 "$F" $bf; }
  [ -n "$am" ] && { t 5600 "$M" $TODAY_MID; t 5600 "$M" $bm; }
done
say "$(left) s left"
