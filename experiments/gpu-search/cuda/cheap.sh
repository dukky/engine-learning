#!/bin/bash
# Is the cheaper net kernel (cuda/net_cheap.h) faster on the card, and which of its parts? And do larger evaluation caches speed up
# training games? At most 38 minutes from getting the card, 33 expected.
#   touch GO_CHEAP starts it. Environment as gamemem.sh: LOCKS, NETLOCK, NET, STARTS, RUN; WAIT_PID: a process that must have ended before;
#   RESUME, RSTARTS: games to go on with and their openings (whole games as in the README);
#   STOP_AT: UTC time by which it ends; AFTER: a file touched at the end. cuda/prebuild.sh cuda/cheap.sh compiles beforehand (no card needed).
#   ref/: g5k.ref, g2k.ref, g1000.games, starts.bin (this player, from the Metal program), e1k.ref, e5k.ref, e25k.ref (the engine itself)
# FIXED BEFOREHAND
#   1. Exactness first: 3,000 searches a program, 1,728 of the engine's own with its full tables, 512 whole games. A program that fails is not timed.
#   2. Two rounds of all variants, the second in reverse order, 6,016 games at 25,000 nodes a move, as cuda/why.sh, whose 9.0 M is the
#      same measurement. A part is worth keeping if with it the mean is 1.5% or more higher and it is ahead in both rounds.
#   3. The best of step 2 is then timed again against today's program, three times in turn: that is the result, not step 2.
cd "$(dirname "$0")/.."; O=cheap.txt; mkdir -p bin
until [ -e GO_CHEAP ]; do sleep 5; done
trap '[ -n "$AFTER" ] && touch "$AFTER"' EXIT
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 2; done
exec 9> "$LOCKS/card.lock"; flock 9
[ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 5; done
END=$(($(date +%s) + ${LIMIT:-2280}))
[ -n "$STOP_AT" ] && s=$(date -u -d "$STOP_AT" +%s) && [ $END -gt $s ] && END=$s
left() { echo $((END - $(date +%s))); }
say() { echo "$*" | tee -a $O; }
run() { local s=$1 l=$(left); shift; [ $s -gt $l ] && s=$l; [ $s -lt 5 ] && return 1; timeout -k 5 $s $RUN "$@"; }
say "# $(cat COMMIT 2>/dev/null), $(date -u +%FT%TZ), $(nvidia-smi --query-gpu=power.limit,memory.free --format=csv,noheader)"
B="-arch=sm_61 -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL"
build() { local out=$1; shift; [ -x bin/$out ] || (ulimit -v 6000000; run 300 ${NVCC:-nvcc} $B "$@" cuda/rdsearch.cu -o bin/$out >> build.err 2>&1); [ -x bin/$out ] || say "BUILD FAILED $out"; }
X="-DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096"
build c0 $X
build c1 $X -DNF_CHEAP=1
build c5 $X -DNF_CHEAP=5
build c7 $X -DNF_CHEAP=7
build c15 $X -DNF_CHEAP=15
build c15b5 $X -DNF_CHEAP=15 -DNF_BLOCKS=5
build c15b6 $X -DNF_CHEAP=15 -DNF_BLOCKS=6
build f15 -DRG_FULL -DNF_CHEAP=15
build s0 -DRG_SMALL
build s15 -DRG_SMALL -DNF_CHEAP=15
build s15b5 -DRG_SMALL -DNF_CHEAP=15 -DNF_BLOCKS=5
build s15b6 -DRG_SMALL -DNF_CHEAP=15 -DNF_BLOCKS=6
build t0 $X -DRG_MATCH -DRG_SHARE -DRG_TUNE
build t15 $X -DRG_MATCH -DRG_SHARE -DRG_TUNE -DNF_CHEAP=15
build t15b5 $X -DRG_MATCH -DRG_SHARE -DRG_TUNE -DNF_CHEAP=15 -DNF_BLOCKS=5
T="tt=0 tt8=4096 cont=14 corr=12 keep=7"; S="tt=9 cont=0 corr=10 keep=7"
build t15b6 $X -DRG_MATCH -DRG_SHARE -DRG_TUNE -DNF_CHEAP=15 -DNF_BLOCKS=6
declare -A bad
last() { grep -v "^bytes\|^card\|^hash" | tail -1; }
ref() { local l=$(run 60 bin/$1 --net $NET --ref ref/$2.ref --lanes ${4:-1000} --budget 2 ${3:+--a "$3"} 2>&1 | last); say "exact $1 $2: $l"; [[ "$l" == IDENTICAL*" 0 overflows" ]] && [ "$(echo $l | cut -d' ' -f2)" = "$(echo $l | cut -d' ' -f4)" ] || bad[$1]=1; }
say "== exactness"
for b in c0 c1 c5 c7 c15 c15b5 c15b6 t0 t15 t15b5 t15b6; do [ -x bin/$b ] || bad[$b]=1; ref $b g5k "$T eval=13"; done
ref c15 g2k "$T eval=13"; ref c15b5 g2k "$T eval=13"; ref t15 g2k "$T eval=13"; ref t15b5 g2k "$T eval=13"; for b in s0 s15 s15b5 s15b6; do ref $b h5k "$S eval=11"; done; ref s15 h5k "$S eval=15"
ref f15 e1k; ref f15 e5k "" 512; ref f15 e25k "" 192
run 90 bin/c15 --net $NET --starts ref/starts.bin --nodes 1000 --lanes 512 --games 512 --budget 2 --dump t.games --a "$T eval=13" > /dev/null 2>&1
cmp t.games ref/g1000.games && say "exact c15: 512 whole games the same as the Metal program's" || { say "WHOLE GAMES DIFFER"; bad[c15]=1; }
rm -f t.games
[ -n "${bad[c15]}" ] && { bad[c15b5]=1; bad[c15b6]=1; }
[ -n "${bad[f15]}${bad[c0]}" ] && { say "not exact: ending"; exit 1; }
# one LABEL PROGRAM GAMES NODES PLAYER [WORDS]: M nodes/s with searches under way, evaluations a node, watts and MHz
one() {
  [ -n "${bad[$2]}" ] && return
  nvidia-smi --query-gpu=power.draw,clocks.sm,memory.used --format=csv,noheader,nounits -l 2 > watts.txt 2>/dev/null & local w=$!
  run 75 bin/$2 --net $NET --starts $STARTS --lanes $3 --budget 2 --seconds ${SECS:-24} $6 --a "$5 nodes=$4" > run.log 2>&1
  kill $w; wait $w 2>/dev/null
  local p=$(awk -F, 'NR > 6 {a += $1; b += $2; if ($3 > c) c = $3; n++} END {printf "%.0f W, %.0f MHz, %d MB", n ? a / n : 0, n ? b / n : 0, c}' watts.txt)
  if [[ "$6" == *profile* ]]; then say "kernels $1 games $3 nodes $4: $(grep "^kernel" run.log)"
  else say "speed $1 games $3 nodes $4: $(sed -n 's/^RESULT.*mnps=\([0-9.]*\).*evals_node=\([0-9.]*\) fill=\([0-9.]*\).*/\1 M nodes\/s, \2 evaluations a node, \3 of the games in a batch/p' run.log), $p"; fi
}
v() { one $1 $1 6016 25000 "$T eval=13"; }
say "== parts: 1 only what the net has, 2 the parent's accumulator, 4 packed, 8 list from a mask; b: blocks of the net on a processor at once, at least"
A=(c0 c1 c5 c7 c15 c15b5 c15b6)
for x in "${A[@]}"; do v $x; done; for ((i = ${#A[@]}; i--;)); do v ${A[$i]}; done
best=$(grep "^speed c[0-9b]* games 6016 " $O | awk '{s[$2] += $7; n[$2]++} END {for (k in s) if (n[k] == 2 && k != "c0") print s[k] / 2, k}' | sort -rn | head -1 | cut -d' ' -f2); best=${best:-c15}
say "== best of the parts: $best"
one "$best-profile" $best 6016 25000 "$T eval=13" "--profile 1"; one c0-profile c0 6016 25000 "$T eval=13" "--profile 1"
for i in 1 2 3; do one again-c0 c0 6016 25000 "$T eval=13"; one "again-$best" $best 6016 25000 "$T eval=13"; done
k=15; [[ "$best" == *b[56] ]] && k=15${best#c15}
say "== training games at 5,000 nodes a move, whole games: larger evaluation caches (11: 16 KB a game, 13: 64, 14: 128, 15: 256)"
# whole EVAL GAMES PASSES [PROGRAM NODES]: goes on from random plies of finished games; 24 s to fill the tables, then 20 s that count
whole() { local b=${4:-s$k} n=${5:-5000}; [ -n "${bad[$b]}" ] && return
  run 85 bin/$b --net $NET --starts $RSTARTS --resume $RESUME --lanes $2 --budget $3 --warm 24 --seconds 44 --a "$S eval=$1 nodes=$n" > run.log 2>&1
  local x=$(sed -n 's/^RESULT.*mnps=\([0-9.]*\).*evals_node=\([0-9.]*\) fill=.*/\1 \2/p' run.log); set -- $1 $2 $3 ${x:-0 0}
  [ "$4" = 0 ] && say "  $(grep -i "out of\|refused\|error" run.log | head -1)"
  say "whole $b nodes $n eval=$1 games $2 passes $3: $4 M nodes/s, $5 evaluations a node, $(sed -n 's/^card memory: \([0-9]*\) MB of.*in place$/\1/p' run.log) MB of the card left"; }
whole 11 30016 2 s0; whole 11 30016 2; whole 13 30016 2; whole 14 25984 2; whole 14 20000 2; whole 15 19200 2
top() { grep "^whole s$k nodes 5000" $O | sed 's/eval=//' | awk '{print $10, $5, $7}' | sort -rn | head -1 | cut -d' ' -f2-; }
set -- $(top); whole $1 $2 1; whole 11 30016 1
set -- $(top); whole $1 $2 $(grep "^whole s$k nodes 5000 eval=$1 games $2 " $O | sed 's/://' | awk '{print $10, $9}' | sort -rn | head -1 | cut -d' ' -f2); whole 11 30016 2 s0
say "== 256 KB of evaluation cache at 25,000 nodes; a tune's program"
one cache-c0 c0 6016 25000 "$T eval=15"; one "cache-$best" $best 6016 25000 "$T eval=15"
one tune-t0 t0 6016 25000 "$T eval=13"; one "tune-t$k" t$k 6016 25000 "$T eval=13"; one "tune-t$k-cache" t$k 6016 25000 "$T eval=15"
say "== training games at 1,000 nodes, if time is left"
[ $(left) -gt 240 ] && { whole 11 30016 2 s0 1000; whole 11 30016 2 s$k 1000; whole 13 30016 2 s$k 1000; whole 15 19200 2 s$k 1000; }
rm -f run.log watts.txt; say "end $(date -u +%T), $(left) s left"
