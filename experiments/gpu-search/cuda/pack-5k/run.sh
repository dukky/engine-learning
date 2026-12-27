#!/bin/bash
# Program 2 with the small player at 5,000 nodes a move on a rented card (written for an RTX 5090).
#   bash run.sh                   test, at most TOTAL (200) seconds: 2,000 searches exact, then the speed with three numbers of games, the best once more
#   bash run.sh data MINUTES GAMES SEED    training games for MINUTES (default 25; finished games are on disk every 30 s, the ones in play at the end are lost)
# Nothing is timed unless exact. Everything a program says is kept in out/; results.txt has the lines that count.
cd "$(dirname "$0")"; mkdir -p out; export RG_KEEP_FREE_MB=${RG_KEEP_FREE_MB:-300}; TOTAL=${TOTAL:-200}; THREADS=${THREADS:-4}; begin=$SECONDS
SMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi); N=data/net.nnue:a+skip; P="tt=9 cont=0 corr=10 keep=7"; k=0
left() { echo $((TOTAL - (SECONDS - begin))); }
say() { echo "$*" | tee -a results.txt; }
chmod +x bin/* lib/ld-linux-x86-64.so.2 2>/dev/null; X=
bin/ws --lanes 2>&1 | grep -q GLIBC && { D=$(dirname "$(ldconfig -p 2>/dev/null | sed -n 's/.*=> \(.*libcuda.so.1\)$/\1/p' | head -1)" 2>/dev/null); X="lib/ld-linux-x86-64.so.2 --library-path lib:${D:-/usr/lib/x86_64-linux-gnu}:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/lib64"; say "older glibc: with the libraries of the pack"; }
free=$($SMI --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
say "== $(date -u +%FT%TZ) $(cat VERSION) | $($SMI --query-gpu=name,driver_version,power.limit,memory.free --format=csv,noheader | head -1) | $(nproc) CPU threads"
timeout -k 2 25 $X bin/ws --net $N --ref data/s5k.ref --lanes 2000 --parts auto --slice 25000 --a "$P eval=15" > out/exact.txt 2> out/exact.err; rc=$?
l=$(grep ^IDENTICAL out/exact.txt); say "exact: code $rc: ${l:-NO ANSWER; $(tail -n 3 out/exact.err | tr '\n' ' ' | cut -c1-300)}"
case $l in "IDENTICAL 2000 of 2000 "*) ;; *) say "NOT EXACT: nothing is timed"; exit 1 ;; esac
each=$(sed -n 's/^bytes a lane: \([0-9]*\).*/\1/p' out/exact.txt); warps=$(sed -n 's/^warps: \([0-9]*\),.*/\1/p' out/exact.txt); most=$(((free - 1000) * 1048576 / each / 64 * 64)); say "warps $warps, room for $most games"
if [ "$1" = data ]; then
  m=${2:-25} g=${3:-$((warps * 23 / 64 * 64))} seed=${4:-1227101}; [ $g -le $most ] || g=$most
  timeout -k 5 $((m * 60 + 180)) $X bin/ws --net $N --depth 64 --datagen out/games.rdg --seed $seed --nodes 5000 --lanes $g --halt $((m * 60)) --parts auto --slice 25000 --threads $THREADS --a "$P eval=15" > out/data.txt 2>&1; say "data: code $?, $g games at a time, seed $seed: $(tail -n 3 out/data.txt | tr '\n' ' ' | cut -c1-500)"; ls -la out/games.rdg; exit
fi
play() { local n=$1 s=$2 w x o; k=$((k + 1)); o=out/$k-$n; [ $(left) -ge $((2 * s + 7)) ] || { say "no time left for $n games"; return; }
  $SMI --query-gpu=power.draw,clocks.sm,memory.used --format=csv,noheader,nounits -lms 500 > smi.tmp 2>/dev/null & w=$!
  timeout -k 2 $((2 * s + 20)) $X bin/ws --net $N --starts data/starts.bin --resume data/games.5000 --nodes 5000 --lanes $n --parts auto --slice 25000 --threads $THREADS --warm $s --seconds $((2 * s)) --a "$P eval=15" > $o.txt 2> $o.err; rc=$?
  kill $w 2>/dev/null; wait $w 2>/dev/null; x=$(sed -n 's/^RESULT.* mnps=\([0-9.]*\).*/\1/p' $o.txt); at=${x:-0}
  say "$n games at a time: ${x:-FAILED, code $rc: $(tail -n 1 $o.err | cut -c1-200)} M nodes/s, $(tail -n $((2 * s - 4)) smi.tmp | awk -F, -v v=$at '{p+=$1;c+=$2;if($3>m)m=$3}END{if(NR)printf "%.0f W, %.0f MHz, %.0f thousand nodes a joule, %d MB", p/NR, c/NR, v*1000/(p/NR), m}'), $(sed -n 's/^SPLIT \(.*\) of .*/split \1, /p' $o.txt)$(left) s left"; }
top=0; for t in 14 19 23; do g=$((warps * t / 64 * 64)); [ $g -le $most ] || g=$most; [ "$g" = "$last" ] && continue; last=$g; play $g 12; awk "BEGIN{exit !($at > $top)}" && { top=$at; best=$g; }; done
[ -n "$best" ] && play $best 15
rm -f smi.tmp; say "== end after $((SECONDS - begin)) s"
