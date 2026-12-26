#!/bin/bash
# The engine with parts against today's program on a rented card, 444 KB and small player, 5,000 / 25,000 / 50,000 nodes a move, whole games. Ends by itself within
# TOTAL seconds (500). Programs, prebuilt: parts, partss (small player): the new one, which finds its split of processors itself; c5, s5: today's.
# Each line is printed when it is known and kept in results.txt. FIXED BEFOREHAND: exactness first; a program that fails is not timed, the other goes on. A number of
# games is looked for with short runs (rough), then new and today's in turn, twice, at the best found: those are the results. What does not fit in is left out with a line.
cd "$(dirname "$0")"
TOTAL=${TOTAL:-500}; WARM=${WARM:-7}; COUNT=${COUNT:-9}; THREADS=${THREADS:-4}; export RG_KEEP_FREE_MB=${RG_KEEP_FREE_MB:-400}
SMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi); NET=data/net.nnue:a+skip; begin=$SECONDS
left() { echo $((TOTAL - (SECONDS - begin))); }
say() { echo "$*" | tee -a results.txt; }
chmod +x bin/* lib/ld-linux-x86-64.so.2 2>/dev/null
X=; bin/parts --lanes 2>&1 | grep -q GLIBC && { D=$(dirname "$(ldconfig -p 2>/dev/null | sed -n 's/.*=> \(.*libcuda.so.1\)$/\1/p' | head -1)" 2>/dev/null); X="lib/ld-linux-x86-64.so.2 --library-path lib:${D:-/usr/lib/x86_64-linux-gnu}:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/lib64"; say "older glibc here: with the libraries of the pack"; }
free=$($SMI --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
say "== $(date -u +%FT%TZ) $(cat VERSION) | $($SMI --query-gpu=name,driver_version,power.limit,memory.free,memory.total --format=csv,noheader | head -1) | $(nproc) CPU threads"
S="tt=9 cont=0 corr=10 keep=7"; T="tt=0 tt8=4096 cont=14 corr=12 keep=7"; declare -A bad
fit() { echo $(((${free:-0} - 1300) * 1048576 / $1 / 64 * 64)); }  # games of so many bytes
least() { [ $1 -lt $2 ] && echo $1 || echo $2; }
ref() { local how="--budget 1"; [[ $1 == parts* ]] && how="--parts auto"; local l=$(timeout -k 2 25 $X bin/$1 --net $NET --ref data/$2.ref --lanes ${4:-2000} $how --a "$3" 2>&1 | grep -E "IDENTICAL|rror|emory|DIFF" | tail -1 | cut -c1-200); say "exact $1 $2: ${l:-no answer}"; set -- $l; [ "$1" = IDENTICAL ] && [ "$2" = "$4" ]; }
speed=0
play() {  # program nodes games player eval counted
  local n=$3 w rc how="--budget 1"; speed=0
  [ -n "${bad[$1]}" ] && { say "not exact, left out: $1"; return; }
  [[ $1 == parts* ]] && how="--parts auto"; [ $1 = c5 ] && how="--budget 2"
  [ $(left) -ge $((WARM + $6 + 10)) ] || { say "left out, $(left) s left: $1 nodes $2 games $n"; return; }
  $SMI --query-gpu=power.draw,clocks.sm,memory.used --format=csv,noheader,nounits -lms 500 > smi.tmp 2>/dev/null & w=$!
  timeout -k 2 $((WARM + $6 + 25)) $X bin/$1 --net $NET --starts data/starts.bin --resume data/games.5000 --nodes $2 --lanes $n $how --threads $THREADS --warm $WARM --seconds $((WARM + $6)) --a "$4 $5" > run.tmp 2>&1; rc=$?
  kill $w 2>/dev/null; wait $w 2>/dev/null
  f() { sed -n "s/^RESULT.* $1=\([0-9.]*\).*/\1/p" run.tmp; }
  speed=$(f mnps); speed=${speed:-0}
  [ $rc = 0 ] && [ $speed != 0 ] || { say "FAILED $1 nodes $2 games $n, code $rc: $(tail -1 run.tmp | cut -c1-160)"; speed=0; return; }
  say "$1 nodes $2 $5 games $n : $speed M nodes/s, $(f evals_node) evaluations a node, $(f overflows) overflows, $(tail -$((2 * $6 - 4)) smi.tmp | awk -F, -v v=$speed '{p+=$1;c+=$2;if($3>m)m=$3}END{if(NR)printf "%.0f W, %.0f MHz, %.0f thousand nodes a joule, card memory %d MB", p/NR, c/NR, v*1000/(p/NR), m}'), $(sed -n 's/^SPLIT \(.*\) of .*/split \1, /p' run.tmp)$(left) s left"
}
best() {  # program nodes player eval games...: the best of short runs in $won
  local p=$1 k=$2 a=$3 e=$4 top=0; shift 4; won=$1
  for g in "$@"; do play $p $k $g "$a" "$e" 5; awk "BEGIN{exit !($speed > $top)}" && { top=$speed; won=$g; }; done
}
ref parts g5k "$T eval=13" || bad[parts]=1; ref partss h5k "$S eval=13" || bad[partss]=1; ref c5 g5k "$T eval=13" || bad[c5]=1; ref s5 h5k "$S eval=14" || bad[s5]=1
[ -n "${bad[parts]}${bad[partss]}" ] || ref parts g2k "$T eval=13" 1000 || bad[parts]=1
if [ -z "${bad[parts]}" ]; then  # 512 whole games as the CPU-checked program played them
  timeout -k 2 40 $X bin/parts --net $NET --starts data/whole.bin --nodes 1000 --lanes 512 --games 512 --dump whole.tmp --parts auto --a "$T eval=13" > run.tmp 2>&1
  cmp -s whole.tmp data/whole.games && say "exact parts: 512 whole games" || { say "WHOLE GAMES DIFFER"; bad[parts]=1; bad[partss]=1; }
fi
mt=$(fit 860000); mu=$(fit 790000); ms=$(fit 340000)  # 444 KB player with 256 KB of evaluation cache: the new one's games, today's; the small player
warps=$(timeout 25 $X bin/parts --net $NET --ref data/g2k.ref --lanes 64 --parts auto --a "$T eval=13" 2>/dev/null | sed -n 's/^warps: \([0-9]*\),.*/\1/p'); warps=${warps:-2720}; say "warps at once: $warps"
games() { least $((warps * $1 / 64 * 64)) $2; }  # so many a warp, if they fit
best parts 25000 "$T" eval=15 $(games 10 $mt) $(games 14 $mt); a=$won
for i in 1 2; do play c5 25000 $mu "$T" eval=15 $COUNT; play parts 25000 $a "$T" eval=15 $COUNT; done
best partss 5000 "$S" eval=13 $(games 14 $ms) $(games 22 $ms); b=$won
for i in 1 2; do play s5 5000 $(least 116000 $(fit 280100)) "$S" eval=13 $COUNT; play partss 5000 $b "$S" eval=13 $COUNT; done
play c5 50000 $mu "$T" eval=15 $COUNT; play parts 50000 $a "$T" eval=15 $COUNT
play parts 5000 $a "$T" eval=15 $COUNT
rm -f *.tmp; say "== end after $((SECONDS - begin)) s"
