#!/bin/bash
# Net against net at 25,000 nodes a move: can the card judge training data and recipes? Rule and order: README.md, "Screening recipes at 25,000 nodes".
# STARTS  by itself when the net training in $TRAIN has written its DONE line and its done.json names a net that is there, no trainer runs and
#         nets-gpu.lock is free. A training that failed or paused starts nothing. Then the exactness gate; one difference and no match is played.
# CARD    card.lock is let go after every block (four matches overlapping: the lanes one match leaves free play the next). No block begins that would
#         end after $LAST. `touch SCREENSTOP` ends the running block, its unfinished matches are lost.
# CPU     two threads, nice. OUTPUT $O; SCREENDONE at its end, also after an error.
D=${D:-$HOME/agent-runs/gpu-search-speed/day2}; TRAIN=${TRAIN:-$HOME/agent-runs/kb64a-mix/second}; LOCKS=${LOCKS:-$HOME/agent-runs}
O=${O:-$HOME/agent-runs/gpu-search/data-1224/screen.txt}; LAST=${LAST:-2026-12-26 08:20}; PAIRS=${PAIRS:-1600}; TICK=${TICK:-30}
cd "$D" || exit 1
LAST=$(date -u -d "$LAST" +%s); SMI=${SMI:-/usr/lib/wsl/lib/nvidia-smi}; R="nice -n 10 taskset -c 4,5"; STARTS=starts45k.bin
P="tt=0 tt8=4096 cont=14 corr=12 keep=7 eval=15"; RULES="soft=25250 rule=1"; M="tt8=32768,ways=8,cont=16384,corr=12"
say() { echo "$*" >> "$O"; }
trap 'say "SCREENDONE $(date -u +%FT%TZ)"' EXIT
finished() { grep -q " DONE " "$TRAIN/summary.log" && [ -s "$(sed -n 's/.*"net": *"\([^"]*\)".*/\1/p' "$TRAIN/done.json" 2>/dev/null)" ] && ! pgrep -f '[n]nue-trainer' > /dev/null && flock -n -s "$LOCKS/nets-gpu.lock" true; }
until finished; do sleep "$TICK"; done
sleep "$TICK"; finished || { say "the training is not over after all"; exit 1; }
card() { exec 9> "$LOCKS/gpu-search/card.lock"; flock 9; until flock -n -s "$LOCKS/nets-gpu.lock" true; do sleep 20; done; }
free_card() { exec 9>&-; }
card
say "# engine-learning $(cat scr/COMMIT), $(date -u +%FT%TZ), $($SMI --query-gpu=power.limit,memory.free --format=csv,noheader)"
[ "$($SMI --query-gpu=power.limit --format=csv,noheader,nounits | cut -d. -f1)" = 150 ] || { say "the power limit is not 150 W: ending"; exit 1; }

# ---- gate: the engine's own searches with every net, hard limit (as in the matches: 62,500 of 87,500 nodes used up beforehand) and node rules
ok=1
exact() { [ "$1" = IDENTICAL ] && [ "$2" = "$4" ] && [[ "$*" == *" 0 overflows" ]]; }
ref() { local l=$($R timeout 120 bin/netm --net $PWD/screen/$1.bin:kb16 --ref screen/refs/$1-$2.ref --lanes 200 --budget 2 $4 --a "$P $3" 2>&1 9>&- | grep -v "^bytes\|^card" | tail -1); say "exact $1 $2: $l"; exact $l || ok=0; }
for n in l05 h1536-s1 len15 schC schB sub102 t80only schD schA ownonly ws0 mixg15; do ref $n h "$RULES" "--used 62500"; ref $n l; ref $n r "$RULES"; done
# whole games of two nets at 1,000 nodes, searched again by the engine, and a net against itself, which must be exactly level; hard and with the rules
net() { echo "$PWD/screen/$1.bin:kb16"; }
line() { echo "$1 $2 $3 $4 $(net $1) $(net $2) $5"; }  # A B PAIRS FIRST-OPENING [NODES NODES]
{ line len15 len15 100 44000 "1000 1000"; line len15 l05 100 44100 "1000 1000"; line schC schC 100 44200; line schC schB 100 44300; } > screen/gate.list
$R timeout 400 bin/netm --matches screen/gate.list --starts $STARTS --nodes 3500 --lanes 800 --budget 2 --dump screen/gate --games 40 --a "$P soft=1010 rule=1" > screen/gate.out 2>&1 9>&- || ok=0
grep MATCH screen/gate.out | sed 's/^/gate /' >> "$O"
[ $(grep -c "^\(len15 v len15\|schC v schC\) .*pairs 0 0 100 0 0;" screen/gate.out) = 2 ] || { say "a net against itself is not level"; ok=0; }
replay() { # FILE A B MEM LIMIT GAMES
  RD_BRIDGE=$PWD/lab16/a.so RD_BRIDGE_B=$PWD/lab16/b.so RD_NETFILE=$PWD/screen/$2.bin RD_NETFILE_B=$PWD/screen/$3.bin $R bin/netreplay $1 $6 "$4" $5 "$4" $5 2>&1 9>&- | tail -3; }
again() { local l=$(replay "$@"); say "engine replays $(basename $1) $2 v $3: $l"; [[ "$l" == "$6 of $6 games identical"* ]]; }
again screen/gate.1 len15 l05 $M 1000 40 || ok=0
again screen/gate.3 schC schB $M,soft=1010,tm=7 3500 40 || ok=0
[ $ok = 1 ] || { say "NOT EXACT: no match is played"; exit 1; }
free_card

# ---- matches: hard H, rules R. Each comparison has its own openings, the same in both modes.
declare -A first=([len15]=0 [schC]=5000 [sub102]=10000 [t80only]=15000 [schD]=20000 [ownonly]=25000 [ws0]=30000 [mixg15]=35000)
declare -A other=([len15]=l05 [schC]=schB [sub102]=l05 [t80only]=h1536-s1 [schD]=schA [ownonly]=h1536-s1 [ws0]=l05 [mixg15]=h1536-s1)
took=5700  # of a block of four, until one has been timed
block() { # NUMBER NET:MODE...
  local k=$1 x n t0; shift
  while [ $# -gt 0 ] && [ $(($(date +%s) + took * $# / 4)) -gt $LAST ] && [ ! -e GO_ON ]; do say "no time left for ${*: -1}"; set -- "${@:1:$#-1}"; done
  [ $# = 0 ] && return
  : > screen/$k.list
  for x in "$@"; do n=${x%:*}; line $n ${other[$n]} $PAIRS ${first[$n]} "$([ ${x#*:} = H ] && echo "25000 25000")" >> screen/$k.list; done
  rm -f SCREENSTOP; card; t0=$(date +%s); say "== block $k: $*, $(date -u +%T)"
  $R timeout -k 20 14400 bin/netm --matches screen/$k.list --starts $STARTS --nodes 87500 --lanes 6016 --budget 2 --stop SCREENSTOP --dump screen/b$k --games 24 --a "$P $RULES" > screen/$k.out 2> screen/$k.err 9>&-
  local code=$?; free_card
  grep "MATCH\|^ALL\|stopped" screen/$k.out >> "$O"; say "== block $k over, $(date -u +%T), code $code"
  [ $code = 0 ] || { tail -3 screen/$k.err >> "$O"; return; }
  took=$((($(date +%s) - t0) * 4 / $#))
  (i=0; for x in "$@"; do n=${x%:*}; if [ ${x#*:} = H ]; then again screen/b$k.$i $n ${other[$n]} $M 25000 24; else again screen/b$k.$i $n ${other[$n]} $M,soft=25250,tm=7 87500 24; fi || say "GAMES DIFFER: $x of block $k does not count"; i=$((i + 1)); done) &
}
block 1 len15:H len15:R schC:H schC:R
block 2 sub102:H sub102:R t80only:H schD:H
block 3 ownonly:H ws0:H mixg15:H ws0:R
wait
