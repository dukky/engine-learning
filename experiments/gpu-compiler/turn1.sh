#!/bin/bash
# One turn on the card, at most LIMIT seconds: exactness, then speed in turn, generated against hand-written. Programs that fail are not timed.
#   turn1.sh "PROGRAM:PLAYER ..." ROUNDS      PLAYER s: small player, 5,000 nodes; k: 444 KB player, 25,000 nodes. bin/PROGRAM; run by ~/agent-runs/gpu-search/turn.sh
cd "$(dirname "$0")"; export PATH=$HOME/cuda-12.8/bin:/usr/lib/wsl/lib:$PATH; D=~/agent-runs/gpu-search-speed; NET=$D/day2/n3/A.nnue:a+skip; begin=$SECONDS; LIMIT=${LIMIT:-840}
O=out/speeds.txt; echo "== $(date -u +%FT%TZ) $*" | tee -a $O; declare -A bad
left() { echo $((LIMIT - (SECONDS - begin))); }
args() { case $1 in s) echo "tt=9 cont=0 corr=10 keep=7";; k) echo "tt=0 tt8=4096 cont=14 corr=12 keep=7";; esac; }
exact() { local r=s5k; [ $2 = k ] && r=k5k; [[ $1 == *toy* ]] && r=toy5k; local x=$(timeout -k 3 60 nice taskset -c 8,9 bin/$1 --net $NET --ref ../../$r.ref --lanes 2000 --budget ${B:-2} --a "$(args $2) eval=13" 2>&1 | grep -E "^IDENTICAL|DIFF|rror" | tail -1); echo "$1 $r: $x" | tee -a $O; set -- "$1" $x; [ "$2" = IDENTICAL ] && [ "$3" = "$5" ] || bad[$1]=1; }
speed() {  # program player passes games eval
  [ -n "${bad[$1]}" ] && return; [ $(left) -gt 45 ] || { echo "no time: $*"; return; }
  local n=5000 w=${WARM:-8} s=${COUNT:-12}; [ $2 = k ] && { n=25000; w=${WARM:-12}; }
  nvidia-smi --query-gpu=power.draw,clocks.sm --format=csv,noheader,nounits -l 1 > out/watts.txt 2>/dev/null & local k=$!
  timeout -k 3 $((w + s + 40)) nice taskset -c 8,9 bin/$1 --net $NET --starts ~/agent-runs/gpu-net-cheaper/ref/starts.bin --resume $D/q-small5000.games --lanes $4 --budget $3 --warm $w --seconds $((w + s)) --a "$(args $2) eval=$5 nodes=$n" > out/run.log 2>&1
  kill $k; wait $k 2>/dev/null
  local x=$(sed -n 's/^RESULT.*mnps=\([0-9.]*\).*evals_node=\([0-9.]*\) fill=.*overflows=\([0-9]*\).*/\1 M nodes\/s, \2 evals a node, \3 overflows/p' out/run.log)
  echo "$1 nodes=$n eval=$5 games=$4 passes=$3: ${x:-FAILED $(tail -1 out/run.log)}; $(awk -F, 'NR > 8 {a += $1; b += $2; n++} END {if (n) printf "%.0f W %.0f MHz", a / n, b / n}' out/watts.txt)" | tee -a $O
  grep -A200 "^cycles a warp" out/run.log > out/profile-$1.txt; [ -s out/profile-$1.txt ] || rm out/profile-$1.txt
}
for p in $1; do exact ${p%:*} ${p#*:}; done
for i in $(seq ${2:-1}); do for P in ${PASSES:-1}; do for p in $1; do if [ ${p#*:} = s ]; then speed ${p%:*} s $P ${GAMES:-27520} 14; else speed ${p%:*} k $P 12288 15; fi; done; done; done
echo "== end after $((SECONDS - begin)) s" | tee -a $O
