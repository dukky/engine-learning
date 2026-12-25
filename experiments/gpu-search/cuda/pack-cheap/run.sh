#!/bin/bash
# The cheaper net kernel on a rented card (prebuilt: s0 the program before, s5 with NF_CHEAP=5, c5 the same for the 444 KB player). Ends by itself
# within TOTAL seconds (230). Every line is printed as soon as it is known and kept in results.txt. Whole games, 1 pass, WARM seconds that do not
# count and then COUNT that do. A run that does not fit into the card's memory or the time left is left out with a line.
cd "$(dirname "$0")"
TOTAL=${TOTAL:-230}; WARM=${WARM:-8}; COUNT=${COUNT:-12}; THREADS=${THREADS:-4}
export RG_KEEP_FREE_MB=${RG_KEEP_FREE_MB:-500}
SMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi); NET=data/net.nnue:a+skip
begin=$SECONDS
left() { echo $((TOTAL - (SECONDS - begin))); }
say() { echo "$*" | tee -a results.txt; }
chmod +x bin/* lib/ld-linux-x86-64.so.2 2>/dev/null
# The programs want glibc 2.38; on a machine with an older one they run with the libraries in lib/, and the driver's from where they are.
X=; bin/s5 --lanes 2>&1 | grep -q GLIBC && { D=$(dirname "$(ldconfig -p 2>/dev/null | sed -n 's/.*=> \(.*libcuda.so.1\)$/\1/p' | head -1)" 2>/dev/null); X="lib/ld-linux-x86-64.so.2 --library-path lib:${D:-/usr/lib/x86_64-linux-gnu}:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/lib64"; say "older glibc here: with the libraries of the pack"; }
free=$($SMI --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
say "== $(date -u +%FT%TZ) $(cat VERSION) | $($SMI --query-gpu=name,driver_version,power.limit,memory.free,memory.total --format=csv,noheader | head -1) | $(nproc) CPU threads"
S="tt=9 cont=0 corr=10 keep=7"; T="tt=0 tt8=4096 cont=14 corr=12 keep=7"
fit() { echo $(((${free:-0} - 1100) * 1048576 / $1 / 64 * 64)); }  # games of so many bytes; 1,100 MB for the net, the driver and to spare
good=1
ref() { local l=$(timeout -k 2 20 $X bin/$1 --net $NET --ref data/$2.ref --lanes 2000 --budget 1 --a "$3" 2>&1 | tail -1 | cut -c1-200); say "exact $1: $l"; set -- $l; [ "$1" = IDENTICAL ] && [ "$2" = "$4" ]; }
speed=0
play() {  # program nodes games player eval counted
  local n=$3 try t w rc; speed=0
  for try in 1 2; do
    [ $(left) -ge $((WARM + $6 + 9)) ] || { say "left out, $(left) s left: $1 nodes $2 games $n $5"; return; }
    $SMI --query-gpu=power.draw,clocks.sm,memory.used --format=csv,noheader,nounits -lms 500 > smi.tmp 2>/dev/null & w=$!
    t=$SECONDS
    timeout -k 2 $(($(left) - 3)) $X bin/$1 --net $NET --starts data/starts.bin --resume data/games.$([ $2 -lt 3000 ] && echo 1000 || echo 5000) --nodes $2 --lanes $n --budget 1 --threads $THREADS --warm $WARM --seconds $((WARM + $6)) --a "$4 $5" > run.tmp 2>&1; rc=$?
    kill $w 2>/dev/null; wait $w 2>/dev/null
    f() { sed -n "s/^RESULT.* $1=\([0-9.]*\).*/\1/p" run.tmp; }
    speed=$(f mnps); speed=${speed:-0}
    [ $rc = 0 ] && [ $speed != 0 ] && { say "$1 nodes $2 $5 games $n : $speed M nodes/s, $(f plies_s) moves/s, $(f evals_node) evaluations a node, $(f overflows) overflows, host $(f host)%, $(tail -$((2 * $6 - 4)) smi.tmp | awk -F, '{p+=$1;c+=$2;if($3>m)m=$3}END{if(NR)printf "%.0f W, %.0f MHz, card memory %d MB", p/NR, c/NR, m}'), $((SECONDS - t)) s in all, $(left) s left"; return; }
    say "FAILED $1 nodes $2 $5 games $n, code $rc: $(tail -1 run.tmp | cut -c1-160)"
    grep -qi "memory\|refused" run.tmp || return
    n=$((n * 9 / 10 / 64 * 64))
  done
}
ref s5 h5k "$S eval=13" || { say "NOT EXACT: ending"; exit 1; }
n0=$(fit 243300); [ $n0 -gt 110000 ] && n0=110000
play s0 5000 $n0 "$S" eval=11 $COUNT; before=$speed
n3=$(fit 280100); n4=$(fit 345700)
play s5 5000 $n3 "$S" eval=13 $COUNT; a=$speed
play s5 5000 $n4 "$S" eval=14 $COUNT; b=$speed
if awk "BEGIN{exit !($a >= $b)}"; then e=13 n=$n3; else e=14 n=$n4; fi
play s5 5000 $n "$S" eval=$e $COUNT
play s5 1000 $n "$S" eval=$e 10
play c5 25000 $(fit 790000) "$T" eval=15 $COUNT
rm -f *.tmp; say "== end after $((SECONDS - begin)) s"
