#!/bin/bash
# The engine with parts against today's program on a rented card: a tune's games (two players of 444 KB) at 25,000 and 50,000 nodes a move, training games of the small
# player at 5,000, one-player games at 25,000. Ends by itself within TOTAL seconds (540). Programs, prebuilt: partst, partss, parts: the new one, which finds its split of
# processors itself; t5, s5, c5: today's. Each line is printed when it is known and kept in results.txt.
# FIXED BEFOREHAND: exactness first; a program that fails is not timed, the other goes on. Each program's number of games is looked for with short runs (rough: they
# only choose), then both in turn at their own best, over at least one whole move of every game: those lines, marked RESULT, count. The order is that of importance;
# what no longer fits into the time is left out with a line.
cd "$(dirname "$0")"
TOTAL=${TOTAL:-540}; THREADS=${THREADS:-4}; ROUNDS=${ROUNDS:-2}; export RG_KEEP_FREE_MB=${RG_KEEP_FREE_MB:-300}
SMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi); NET=data/net.nnue:a+skip; begin=$SECONDS
left() { echo $((TOTAL - (SECONDS - begin))); }
say() { echo "$*" | tee -a results.txt; }
chmod +x bin/* lib/ld-linux-x86-64.so.2 2>/dev/null
X=; bin/parts --lanes 2>&1 | grep -q GLIBC && { D=$(dirname "$(ldconfig -p 2>/dev/null | sed -n 's/.*=> \(.*libcuda.so.1\)$/\1/p' | head -1)" 2>/dev/null); X="lib/ld-linux-x86-64.so.2 --library-path lib:${D:-/usr/lib/x86_64-linux-gnu}:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/lib64"; say "older glibc here: with the libraries of the pack"; }
free=$($SMI --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
say "== $(date -u +%FT%TZ) $(cat VERSION) | $($SMI --query-gpu=name,driver_version,power.limit,memory.free,memory.total --format=csv,noheader | head -1) | $(nproc) CPU threads"
S="tt=9 cont=0 corr=10 keep=7"; T="tt=0 tt8=4096 cont=14 corr=12 keep=7"; declare -A bad
new() { [[ $1 == parts* ]]; }
how() { new $1 && echo "--parts auto" || { [ $1 = s5 ] && echo "--budget 1" || echo "--budget 2"; }; }
ref() { local l=$(timeout -k 2 25 $X bin/$1 --net $NET --ref data/$2.ref --lanes 2000 $(how $1) --a "$3" 2>&1 | grep -E "IDENTICAL|rror|emory|DIFF" | tail -1 | cut -c1-160); say "exact $1 $2: ${l:-no answer}"; set -- $l; [ "$1" = IDENTICAL ] && [ "$2" = "$4" ]; }
# the memory of a game, told by the program, and with it how many fit (700 MB left for the net and the driver); as many a warp, if they fit
fits() { local spare=${3:-1000} each=$(timeout 20 $X bin/$1 --net $NET --ref data/g2k.ref --lanes 64 $(how $1) --a "$2" 2>&1 | sed -n 's/^bytes a lane: \([0-9]*\).*/\1/p' | head -1); echo $(((${free:-0} - spare) * 1048576 / ${each:-99999999} / 64 * 64)); }
games() { local n=$((warps * $1 / 64 * 64)); [ $n -lt $2 ] && echo $n || echo $2; }
speed=0
play() {  # LABEL program nodes games player eval warm counted: M nodes/s in $speed; 0 when it failed
  local lab=$1 p=$2 k=$3 n=$4 a=$5 e=$6 warm=$7 count=$8 w rc x; speed=0
  [ -n "${bad[$p]}" ] && { say "not exact, left out: $p"; return; }
  [ $(left) -ge $((warm + count + 9)) ] || { say "left out, $(left) s left: $lab $p nodes $k games $n"; return; }
  $SMI --query-gpu=power.draw,clocks.sm,memory.used --format=csv,noheader,nounits -lms 500 > smi.tmp 2>/dev/null & w=$!
  if [[ $p == *t || $p == t5 ]]; then  # a tune, no constant moved by hand; counted between two looks `warm` and `count` seconds apart
    rm -f tune.tmp; timeout -k 2 $((warm + count + 25)) $X bin/$p --net $NET --starts data/starts.bin --lanes $n $(how $p) --a "$a eval=$e nodes=$k" --tune log=tune.tmp,iterations=1000,pairs=8,skip=0,every=$warm,seconds=$((2 * warm)) > run.tmp 2>&1; rc=$?
    x=$(sed -n 's/^exact \([0-9.]*\) M nodes.*/\1/p' run.tmp | tail -1); count=$warm
  else
    timeout -k 2 $((warm + count + 25)) $X bin/$p --net $NET --starts data/starts.bin --resume data/games.5000 --nodes $k --lanes $n $(how $p) --threads $THREADS --warm $warm --seconds $((warm + count)) --a "$a eval=$e" > run.tmp 2>&1; rc=$?
    x=$(sed -n 's/^RESULT.* mnps=\([0-9.]*\).*/\1/p' run.tmp)
  fi
  kill $w 2>/dev/null; wait $w 2>/dev/null; speed=${x:-0}
  [ "$speed" != 0 ] || { say "FAILED $lab $p nodes $k games $n, code $rc: $(grep -v "^bytes\|^card" run.tmp | tail -1 | cut -c1-140)"; return; }
  say "$lab $p nodes $k eval=$e games $n : $speed M nodes/s, $(tail -$((2 * count - 4)) smi.tmp | awk -F, -v v=$speed '{p+=$1;c+=$2;if($3>m)m=$3}END{if(NR)printf "%.0f W, %.0f MHz, %.0f thousand nodes a joule, %d MB", p/NR, c/NR, v*1000/(p/NR), m}'), $(sed -n 's/^SPLIT \(.*\) of .*/split \1, /p' run.tmp)$(left) s left"
}
best() { local p=$1 k=$2 a=$3 e=$4 top=0 g; shift 4; won=$1; for g in $(echo $* | tr ' ' '\n' | sort -nu); do play look $p $k $g "$a" $e ${LOOK:-6} 5; awk "BEGIN{exit !($speed > $top)}" && { top=$speed; won=$g; }; done; at=$top; }
whole() { awk "BEGIN{t = $1 * $2 / ($3 > 0 ? $3 : 50) / 1e6; if (t < 8) t = $2 < 10000 ? 14 : 8; if (t > 45) t = 45; printf \"%d\", t + 1}"; }  # seconds in which every game gets a whole move: games, nodes, speed
pair() {  # nodes, then for today's and the new one: program player eval games speed; and rounds
  local k=$1 i; for i in $(seq ${12}); do
    play RESULT $2 $k $5 "$3" $4 $(whole $5 $k $6) $(whole $5 $k $6); play RESULT $7 $k ${10} "$8" $9 $(whole ${10} $k ${11}) $(whole ${10} $k ${11}); done; }

ref partst g5k "$T eval=13" || bad[partst]=1; ref partss h5k "$S eval=13" || bad[partss]=1; ref parts g2k "$T eval=13" || bad[parts]=1
ref t5 g2k "$T eval=13" || bad[t5]=1; ref s5 h5k "$S eval=14" || bad[s5]=1
if [ -z "${bad[parts]}" ]; then  # 512 whole games as the program checked on the CPU played them
  timeout -k 2 40 $X bin/parts --net $NET --starts data/whole.bin --nodes 1000 --lanes 512 --games 512 --dump whole.tmp --parts auto --a "$T eval=13" > run.tmp 2>&1
  cmp -s whole.tmp data/whole.games && say "exact parts: 512 whole games" || { say "WHOLE GAMES DIFFER"; bad[parts]=1; bad[partss]=1; bad[partst]=1; }
fi
warps=$(timeout 25 $X bin/parts --net $NET --ref data/g2k.ref --lanes 64 --parts auto --a "$T eval=13" 2>/dev/null | sed -n 's/^warps: \([0-9]*\),.*/\1/p'); warps=${warps:-2720}
mt=$(fits t5 "$T eval=15"); mn=$(fits partst "$T eval=15"); say "warps at once $warps; a tune's games that fit: today's $mt, new $mn"
best t5 25000 "$T" 15 $((mt * 7 / 10 / 64 * 64)) $mt; g0=$won v0=$at
best partst 25000 "$T" 15 $(games 10 $mn) $(games 14 $mn); g1=$won v1=$at
pair 25000 t5 "$T" 15 $g0 $v0 partst "$T" 15 $g1 $v1 $ROUNDS
pair 50000 t5 "$T" 15 $g0 $v0 partst "$T" 15 $g1 $v1 1
ms=$(fits s5 "$S eval=13"); mp=$(fits partss "$S eval=14")
best partss 5000 "$S" 14 $(games 14 $mp) $(games 22 $mp); g3=$won v3=$at
pair 5000 s5 "$S" 13 $ms 120 partss "$S" 14 $g3 $v3 1
mc=$(fits c5 "$T eval=15" 1500); mo=$(fits parts "$T eval=15")
pair 25000 c5 "$T" 15 $mc $v0 parts "$T" 15 $(games 14 $mo) $v1 1
rm -f *.tmp; say "== end after $((SECONDS - begin)) s"
