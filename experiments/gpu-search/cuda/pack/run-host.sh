#!/bin/bash
# What the host's work costs on a fast card: old and new program against the one whose host work is spread over threads.
# TOTAL seconds at most (720); every line is printed at once and kept in results-host.txt; every run ends by itself and has a
# hard timeout; a run that does not fit into the memory or the time left is left out with a line.
cd "$(dirname "$0")"
TOTAL=${TOTAL:-720}; GAMES=${GAMES:-110000}; THREADS=${THREADS:-1 2 4 8}; ROUNDS=${ROUNDS:-2}; S1=${S1:-15}; S5=${S5:-20}
export RG_KEEP_FREE_MB=${RG_KEEP_FREE_MB:-1000}
SMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)
for p in old new host; do [ -x bin/$p ] || { echo "run build.sh first"; exit 1; }; done
exec > >(tee -a results-host.txt) 2>&1
begin=$SECONDS
left() { echo $((TOTAL - (SECONDS - begin))); }
echo "== $(date -u +%FT%TZ) $(cat VERSION) | $($SMI --query-gpu=name,driver_version,power.limit,memory.used,memory.total --format=csv,noheader) | $(nproc) CPU threads, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
for r in rs1k rs5ks; do
  t=$SECONDS; timeout -k 2 40 bin/host --net data/rustduck.nnue --ref data/$r.ref --lanes 2048 --budget 1 > ref.tmp 2>&1
  echo "-- $r, host: $(tail -2 ref.tmp | cut -c1-200 | tr '\n' ' ')| $((SECONDS - t)) s"
done
f() { sed -n "s/^RESULT.* $1=\([0-9.]*\).*/\1/p" run.tmp; }
play() {  # program nodes seconds options...
  p=$1; n=$2; s=$3; shift 3
  [ $(left) -ge $((s + 8)) ] || { echo "-- left out, $(left) s left: $p nodes $n $*"; return; }
  limit=$((s + 25)); [ $limit -le $(left) ] || limit=$(left)
  $SMI --query-gpu=power.draw,clocks.sm,memory.used --format=csv,noheader,nounits -lms 500 > smi.tmp 2>&1 & w=$!
  t=$SECONDS
  timeout -k 2 $limit bin/$p --net data/rustduck.nnue --starts data/starts.bin --resume data/games.$([ $n -lt 3000 ] && echo 1000 || echo 5000) --nodes $n --lanes $GAMES --budget 1 --seconds $s --a keep=7 "$@" > run.tmp 2>&1; rc=$?
  kill $w 2> /dev/null; wait $w 2> /dev/null
  if [ $rc = 0 ] && [ -n "$(f mnps)" ]; then
    echo "-- $p $*, $GAMES games, $n nodes: $(f mnps) M nodes/s, $(f plies_s) moves/s, $(tail -$((2 * s - 4)) smi.tmp | awk -F, '{p+=$1;c+=$2;if($3>m)m=$3}END{if(NR)printf "%.0f W, %.0f MHz, card memory %d MB", p/NR, c/NR, m}'), host $(f host)%, evaluations a node $(f evals_node), overflows $(f overflows), $(f seconds) s timed of $((SECONDS - t)) $(sed -n 's/^HOST/| host:/p' run.tmp)"
  else echo "-- $p $*, $GAMES games, $n nodes: SKIPPED, code $rc: $(tail -1 run.tmp | cut -c1-200)"; fi
}
for round in $(seq 1 $ROUNDS); do
  for n in 1000 5000; do
    s=$S1; [ $n = 5000 ] && s=$S5
    play old $n $s; play new $n $s
    for k in $THREADS; do play host $n $s --gaps 1 --threads $k; done
  done
done
rm -f *.tmp
echo "== end after $((SECONDS - begin)) s"
