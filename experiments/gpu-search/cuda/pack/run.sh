#!/bin/bash
# The timing of the exact search on a new card, TOTAL seconds at most (480). Every line is printed as soon as it is known and
# kept in results.txt; every run ends by itself and has a hard timeout; a run for which no time is left is left out, and a
# number of games that does not fit into the card's memory is skipped.
#   SIZES, OLDSIZES: games in parallel to try; "max" is what leaves KEEP MB free.
cd "$(dirname "$0")"
TOTAL=${TOTAL:-480}; SIZES=${SIZES:-65536 90000 110000 125000 max}; OLDSIZES=${OLDSIZES:-110000 max}; KEEP=${KEEP:-1500}
TRY=${TRY:-15}; LONG=${LONG:-30}
export RG_KEEP_FREE_MB=$((KEEP * 2 / 3))   # what the program itself insists on
SMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)
[ -x bin/new ] && [ -x bin/old ] || { echo "run build.sh first"; exit 1; }
exec > >(tee -a results.txt) 2>&1
begin=$SECONDS
left() { echo $((TOTAL - (SECONDS - begin))); }
free=$($SMI --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "== $(date -u +%FT%TZ) $(cat VERSION) | $($SMI --query-gpu=name,driver_version,power.limit,memory.used,memory.total --format=csv,noheader)"
for r in rs1k rs5ks;  # rs5k itself is for a player with a continuation history, which this program cannot run
do
  t=$SECONDS
  timeout -k 2 40 bin/new --net data/rustduck.nnue --ref data/$r.ref --lanes 2048 --budget 1 > ref.tmp 2>&1
  echo "-- $r, new: $(tail -2 ref.tmp | cut -c1-200 | tr '\n' ' ')| $((SECONDS - t)) s"
done
games_of() {  # program size
  [ $2 != max ] && { echo $2; return; }
  each=$(timeout -k 2 20 bin/$1 --net data/rustduck.nnue --starts data/starts.bin --nodes 100 --lanes 64 --budget 1 --seconds 0.1 --a keep=7 2>/dev/null | sed -n 's/^bytes a lane: \([0-9]*\).*/\1/p')
  echo $(((free - KEEP - 600) * 1048576 / ${each:-241684} / 64 * 64))   # 600: the net and the program's other memory
}
speed=0
play() {  # program games nodes seconds; sets speed
  speed=0
  [ $(left) -ge $(($4 + 8)) ] || { echo "-- left out, $(left) s left: $1 games $2 nodes $3"; return 1; }
  limit=$(($4 + 25)); [ $limit -le $(left) ] || limit=$(left)
  $SMI --query-gpu=power.draw,clocks.sm,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 500 > smi.tmp 2>&1 & w=$!
  t=$SECONDS
  timeout -k 2 $limit bin/$1 --net data/rustduck.nnue --starts data/starts.bin --resume data/games.$([ $3 -lt 3000 ] && echo 1000 || echo 5000) --nodes $3 --lanes $2 --budget 1 --seconds $4 --a keep=7 > run.tmp 2>&1; rc=$?
  kill $w 2> /dev/null; wait $w 2> /dev/null
  speed=$(sed -n 's/^RESULT.* mnps=\([0-9.]*\).*/\1/p' run.tmp); speed=${speed:-0}
  if [ $rc = 0 ] && [ $speed != 0 ]; then
    f() { sed -n "s/^RESULT.* $1=\([0-9.]*\).*/\1/p" run.tmp; }
    echo "-- $1, $2 games, $3 nodes: $speed M nodes/s, $(f plies_s) moves/s, $(awk "BEGIN{printf \"%.1f\", $2/($(f plies_s)+.001)}") s a move, $(tail -$((2 * $4 - 4)) smi.tmp | awk -F, '{p+=$1;c+=$2;if($3>m)m=$3}END{if(NR)printf "%.0f W, %.0f MHz, card memory %d MB", p/NR, c/NR, m}'), host $(f host)%, evaluations a node $(f evals_node), overflows $(f overflows), $(f seconds) s timed of $((SECONDS - t))"
  else
    speed=0; echo "-- $1, $2 games, $3 nodes: SKIPPED, code $rc: $(tail -1 run.tmp | cut -c1-200)"
  fi
}
best_of() {  # program sizes...; sets best
  p=$1; shift; best=0; top=0; seen=" "
  for s in "$@"; do
    n=$(games_of $p $s); case "$seen" in *" $n "*) continue;; esac; seen="$seen$n "
    play $p $n 1000 $TRY
    if awk "BEGIN{exit !($speed > $top)}"; then top=$speed; best=$n; fi
  done
  echo "== $p is fastest with $best games: $top M nodes/s"
}
best_of new $SIZES; new=$best
best_of old $OLDSIZES; old=$best
for round in 1 2; do
  for nodes in 1000 5000; do
    [ $new != 0 ] && play new $new $nodes $LONG
    [ $old != 0 ] && play old $old $nodes $LONG
  done
done
[ $new != 0 ] && play new $new 10000 ${LONGEST:-70}
rm -f *.tmp
echo "== end after $((SECONDS - begin)) s"
