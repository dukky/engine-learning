#!/bin/bash
# How much of the GTX 1080 Ti goes unused when memory limits the games, and can it be used at no cost? All variants give identical results.
# LIMITS   At most 48 minutes from the moment the card is ours, and never beyond 14:05 UTC (net training at 14:15). Every program has a timeout.
#          Holds card.lock; ends at once if nets-gpu.lock is held. Two CPU threads, nice 10. Nothing is compiled here.
# START    touch GO_FEW, after the coordinator's yes. FEWDONE at the end of the log, also after an error.
# CASES    full: 2,112 games, 1 MB of hash and all histories a player (the tune's). mid: 5,600 games, 700 KB a player (gamemem). 50,000 nodes a move.
# TIMING   32 s from the openings, the first 8 s left out, searches under way counted.
# FIXED BEFOREHAND
#   1. Exactness first: reference searches, and one small match whose 96 results must be the same line for line. A variant that fails is not timed.
#   2. Gaps and passes: two rounds, the second in reverse order. The best is only a proposal; it is timed again in step 3 against today's.
#   3. A change is worth keeping if its mean is 3% or more above today's program and it is ahead in every round.
#   4. Share of the attainable speed = today's program at 2,112 games / the small player with 30,000 games, same nodes a move.
cd ~/agent-runs/gpu-search-speed/day2
O=~/agent-runs/gpu-search/data-1224/few-games.txt; rm -f FEW_ENDED
until [ -e GO_FEW ]; do sleep 5; done
say() { echo "$*" >> $O; }
trap 'say "FEWDONE $(date -u +%FT%TZ)"' EXIT
exec 9> ~/agent-runs/gpu-search/card.lock; flock 9
stop=$(date -u -d "14:05" +%s); END=$(($(date +%s) + 2880)); [ $END -gt $stop ] && END=$stop
left() { echo $((END - $(date +%s))); }
ours() { flock -n -s ~/agent-runs/nets-gpu.lock true || { say "nets-gpu.lock is held: ending"; exit 1; }; [ $(left) -gt ${1:-5} ] || { say "out of time: ending"; exit 1; }; }
R="nice -n 10 taskset -c 4,5"; N=$PWD/n3/A.nnue:a+skip; MIDREF=~/agent-runs/gpu-gamemem/rules/card/off5k.ref
F="tt=14 cont=-1 corr=14 keep=7 eval=14"; M="tt=0 tt8=8192 cont=14 corr=12 keep=7 eval=14"
run() { local s=$1; shift; ours $((s + 5)); timeout -k 5 $s $R "$@" 9>&-; }
say "# engine-learning $(cat few1/COMMIT), $(date -u +%FT%TZ), $(/usr/lib/wsl/lib/nvidia-smi --query-gpu=power.limit,memory.free --format=csv,noheader)"
declare -A bad
ref() { ours 65; local l=$(run 60 bin/$1 --net $N --ref $2 --lanes ${4:-160} --budget 2 ${3:+--a "$3"} 2>&1 | grep -v "^bytes\|^card" | tail -1); say "exact $1 $(basename $2): $l"; set -- $1 $l; [ "$2" = IDENTICAL ] && [ "$3" = "$5" ] && [[ "$l" == *" 0 overflows" ]] || bad[$1]=1; }
for b in xf1 xf2 xf3 xf4 xf2t; do for r in d1k s5k slong; do ref $b tr/$r.ref; done; done
for b in xm1 xm2 xm3 xm1t; do ref $b $MIDREF "$M" 1000; done
D="21 2240 1040 4608 90 249 75 17 28 1024 0 0 1056 1143 1940 -260"; printf '%s\n%s\n' "$D" "21 2240 1040 4608 90 249 40 17 28 1024 0 0 1056 1143 1940 0" > few.sets
games() { ours 105; rm -f tr/few.log; run 100 bin/$1 --net $N --starts starts40k.bin --lanes 96 --budget 2 $4 --tune log=tr/few.log,fixed=few.sets,pairs=48,skip=39500 --a "$3 nodes=1000" > /dev/null 2>&1; grep "^I" tr/few.log | cut -d' ' -f3- | sort -n > tr/few.$2; say "match $2: $(wc -l < tr/few.$2) pairs, $(sha256sum < tr/few.$2 | cut -c1-12)"; }
same() { cmp -s tr/few.$1 tr/few.$2 && [ $(wc -l < tr/few.$1) = 48 ] || { bad[$2]=1; say "DIFFERENT GAMES: $1 and $2"; }; }
games xf2 xf2 "$F"; games xf2 xf2h "$F" "--halves 1"; games xf3 xf3m "$F"; games xf2t xf2tm "$F"; games xm1 xm1 "$M"; games xm1 xm1h "$M" "--halves 1"
same xf2 xf2h; same xf2 xf3m; same xf2 xf2tm; same xm1 xm1h
[ -n "${bad[xf2]}" ] && { say "today's program is not exact: ending"; exit 1; }
# t LABEL PROGRAM GAMES BUDGET PLAYER [OPTIONS]: M nodes/s
t() { [ -n "${bad[$1]}${bad[$2]}${bad[${1}m]}" ] && return; ours 67; rm -f tr/sp.log
  local v=$(run 62 bin/$2 --net $N --starts starts40k.bin --lanes $3 --budget $4 $6 --tune log=tr/sp.log,iterations=1500,pairs=8,skip=0,every=8,seconds=32 --a "$5 nodes=50000" 2>&1 | grep "^exact" | tail -1 | cut -d' ' -f2)
  say "speed $1 games $3 budget $4: ${v:-failed} M nodes/s"; }
ceiling() { ours 65; local v=$(run 60 bin/xs --net $N --starts ../bin/desk/starts.bin --resume ../q-small5000.games --nodes 50000 --lanes 30000 --budget 1 --seconds 35 --a "keep=7" 2>&1 | grep RESULT | sed 's/.*mnps=\([0-9.]*\).*/\1/'); say "speed ceiling, small player, 30000 games: ${v:-failed} M nodes/s"; }
say "== where the time goes"
ceiling
prof() { ours 67; run 62 bin/$1 --net $N --starts starts40k.bin --lanes $2 --budget $3 $5 --tune log=tr/sp.log,iterations=1500,pairs=8,every=8,seconds=24 --a "$4 nodes=50000" 2>&1 | grep -E "^STEP|kernel seconds|^cycles|%$|^exact" | tail -34 | sed "s/^/  $1 $2 budget $3: /" >> $O; rm -f tr/sp.log; }
prof xf2p 2112 1 "$F"; prof xf2p 2112 2 "$F"; prof xf2 2112 2 "$F" "--profile 1"
prof xm1p 5600 2 "$M"; prof xm1 5600 2 "$M" "--profile 1"
say "== gaps and passes"
A=("xf1 2" "xf2 2" "xf3 2" "xf4 2" "xf1 4" "xf2 4" "xf3 4" "xf2 1" "xf2 8"); B=("xm1 2" "xm1 4" "xm1 6" "xm2 2" "xm2 4" "xm3 4")
for x in "${A[@]}"; do set -- $x; t $1 $1 2112 $2 "$F"; done; for x in "${B[@]}"; do set -- $x; t $1 $1 5600 $2 "$M"; done
for ((i = ${#B[@]}; i--;)); do set -- ${B[$i]}; t $1 $1 5600 $2 "$M"; done; for ((i = ${#A[@]}; i--;)); do set -- ${A[$i]}; t $1 $1 2112 $2 "$F"; done
best() { grep "^speed $1[0-9] games $2 " $O | awk '{k=$2" "$6;sub(":","",k);s[k]+=$7;n[k]++}END{for(k in s)if(n[k]==2)print s[k]/2,k}' | sort -rn | head -1 | cut -d' ' -f2-; }
bf=$(best xf 2112); bm=$(best xm 5600); say "best of step 2: full $bf, mid $bm"
say "== changes against today's (full: xf2 2; mid: xm1 6)"
three() { t xf2 xf2 2112 2 "$F"; set -- $bf; [ "$bf" = "xf2 2" ] || t "again-$1" $1 2112 $2 "$F"; t xf2t xf2t 2112 2 "$F"; t xf2h xf2 2112 2 "$F" "--halves 1"; }
for i in 1 2 3; do three; done
for i in 1 2; do t xm1 xm1 5600 6 "$M"; set -- $bm; [ "$bm" = "xm1 6" ] || t "again-$1" $1 5600 $2 "$M"; t xm1t xm1t 5600 6 "$M"; t xm1h xm1 5600 6 "$M" "--halves 1"; done
ceiling
say "$(left) s left"
