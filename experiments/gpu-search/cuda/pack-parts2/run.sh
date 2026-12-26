#!/bin/bash
# Third try of the engine with parts on a rented RTX 5090. Ends by itself within TOTAL seconds (235). First a diagnosis, then speed, and only of a program that is exact.
#   a, at  the parts with a longer ring (one player; a tune)    old  as a, with the ring that failed    chk  as a, and the card checks itself    one  a game a warp
# Everything a failing program says is shown, with its exit code (124 or 137: it hung until the time limit). All output is kept in out/.
cd "$(dirname "$0")"; mkdir -p out
TOTAL=${TOTAL:-235}; THREADS=${THREADS:-4}; export RG_KEEP_FREE_MB=${RG_KEEP_FREE_MB:-300}
SMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi); NET=data/net.nnue:a+skip; begin=$SECONDS; T="tt=0 tt8=4096 cont=14 corr=12 keep=7"; k=0
left() { echo $((TOTAL - (SECONDS - begin))); }
say() { echo "$*" | tee -a results.txt; }
chmod +x bin/* lib/ld-linux-x86-64.so.2 2>/dev/null
X=; command -v stdbuf > /dev/null && X="stdbuf -oL"
bin/a --lanes 2>&1 | grep -q GLIBC && { D=$(dirname "$(ldconfig -p 2>/dev/null | sed -n 's/.*=> \(.*libcuda.so.1\)$/\1/p' | head -1)" 2>/dev/null); X="lib/ld-linux-x86-64.so.2 --library-path lib:${D:-/usr/lib/x86_64-linux-gnu}:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/lib64"; say "older glibc here: with the libraries of the pack"; }
free=$($SMI --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
say "== $(date -u +%FT%TZ) $(cat VERSION) | $($SMI --query-gpu=name,driver_version,power.limit,memory.free --format=csv,noheader | head -1)"
exact() {  # LABEL seconds program ref lanes arguments: true if every search is the same
  local lab=$1 s=$2 p=$3 r=$4 n=$5 o rc l t=$SECONDS; shift 5; k=$((k + 1)); o=out/$k-$p-$r
  [ $(left) -gt $((s + 3)) ] || { say "$lab: no time left"; return 1; }
  timeout -k 2 $s $X bin/$p --net $NET --ref data/$r.ref --lanes $n --a "$T eval=13" "$@" > $o.txt 2> $o.err; rc=$?
  l=$(grep -E "^IDENTICAL" $o.txt | tail -1); say "$lab: $p $r, code $rc, $((SECONDS - t)) s: ${l:-NO ANSWER}"; set -- $l
  [ "$1" = IDENTICAL ] && [ "$2" = "$4" ] && return 0
  tail -n 6 $o.err | cut -c1-300 | sed 's/^/    err: /' | tee -a results.txt; tail -n 8 $o.txt | cut -c1-300 | sed 's/^/    out: /' | tee -a results.txt; return 1
}
fits() { local each=$(timeout 15 $X bin/$1 --net $NET --ref data/s16.ref --lanes 16 --parts auto --a "$T eval=$2" 2>/dev/null | sed -n 's/^bytes a lane: \([0-9]*\).*/\1/p' | head -1); echo $(((${free:-0} - 1000) * 1048576 / ${each:-99999999} / 64 * 64)); }
play() {  # program tune(1/0) games eval seconds: a window of so many seconds after as many to get going
  local p=$1 n=$3 e=$4 s=$5 w rc x o; k=$((k + 1)); o=out/$k-$p-speed
  [ $(left) -ge $((2 * s + 7)) ] || { say "no time left for: $p games $n eval=$e"; return; }
  $SMI --query-gpu=power.draw,clocks.sm,memory.used --format=csv,noheader,nounits -lms 500 > smi.tmp 2>/dev/null & w=$!
  if [ $2 = 1 ]; then
    timeout -k 2 $((2 * s + 20)) $X bin/$p --net $NET --starts data/starts.bin --lanes $n --parts auto --a "$T eval=$e nodes=25000" --tune log=$o.log,iterations=1000,pairs=8,skip=0,every=$s,seconds=$((2 * s)) > $o.txt 2> $o.err; rc=$?
    x=$(cat $o.txt $o.err | sed -n 's/^exact \([0-9.]*\) M nodes.*/\1/p' | tail -1)
  else
    timeout -k 2 $((2 * s + 20)) $X bin/$p --net $NET --starts data/starts.bin --resume data/games.5000 --nodes 25000 --lanes $n --parts auto --threads $THREADS --warm $s --seconds $((2 * s)) --a "$T eval=$e" > $o.txt 2> $o.err; rc=$?
    x=$(sed -n 's/^RESULT.* mnps=\([0-9.]*\).*/\1/p' $o.txt)
  fi
  kill $w 2>/dev/null; wait $w 2>/dev/null
  [ -n "$x" ] || { say "FAILED $p games $n eval=$e, code $rc: $(tail -n 2 $o.err $o.txt | tr '\n' ' ' | cut -c1-400)"; return; }
  say "RESULT $p nodes 25000 eval=$e games $n, window $s s: $x M nodes/s, $(tail -n $((2 * s - 4)) smi.tmp | awk -F, -v v=$x '{p+=$1;c+=$2;if($3>m)m=$3}END{if(NR)printf "%.0f W, %.0f MHz, %.0f thousand nodes a joule, %d MB", p/NR, c/NR, v*1000/(p/NR), m}'), $(sed -n 's/^SPLIT \(.*\) of .*/split \1, /p' $o.txt)$(left) s left"
}
# 1. diagnosis. The suspect: places in a ring (2 x games + 8,192) fewer than the groups of threads waiting at it, so that two take the same game
export RG_SHORT_RING=1  # lets the control start: else it refuses
one=; tune=
exact "longer ring" 15 a g2k 1000 --parts auto && exact "longer ring" 20 a g5k 2000 --parts auto && one=a
exact "longer ring, a tune's program" 20 at g5k 2000 --parts auto && tune=at
exact "control: old ring, half the warps, so the places suffice" 15 old g2k 1000 --parts auto --slots 1360
exact "control: old ring, all warps (must fail)" 10 old g2k 1000 --parts auto
[ -n "$one" ] || {  # by the way of a game: 1 processor of each kind; then the kinds' numbers changed; then fewer games a warp; the card checks itself
  export RG_TELL=3; exact "checks itself, 1 net, 1 moves, few warps" 10 chk s16 16 --parts 1:1 --slots 170; exact "checks itself, all" 10 chk g2k 1000 --parts auto; unset RG_TELL
  exact "most processors for the net" 10 a g2k 1000 --parts 150:10; exact "most for the moves" 10 a g2k 1000 --parts 10:150; exact "most walk" 10 a g2k 1000 --parts 10:10
  exact "1 game a warp, parts" 10 one g2k 1000 --parts auto; exact "old ring, a quarter of the warps" 10 old g2k 1000 --parts auto --slots 680; }
if [ -n "$one" ]; then  # whole games, as the program checked on the CPU played them
  timeout -k 2 25 $X bin/$one --net $NET --starts data/whole.bin --nodes 1000 --lanes 512 --games 512 --dump out/whole.games --parts auto --a "$T eval=13" > out/whole.txt 2> out/whole.err; rc=$?
  cmp -s out/whole.games data/whole.games && say "exact $one: 512 whole games" || say "512 WHOLE GAMES NOT CONFIRMED, code $rc: $(tail -n 2 out/whole.err | cut -c1-200); speeds below need a second look"
fi
# 2. speed. Today's program on such a card (26 December): 69.3 M nodes/s in a tune, 106.7 with one player
if [ -n "$tune" ]; then n15=$(fits $tune 15); play $tune 1 $n15 15 11; fi
if [ -n "$one" ]; then m15=$(fits $one 15); play $one 0 $m15 15 11; fi
[ -z "$tune" ] || play $tune 1 $n15 15 11
[ -z "$one" ] || play $one 0 $m15 15 11
[ -z "$tune" ] || play $tune 1 $(fits $tune 14) 14 11  # a smaller cache and more games
rm -f smi.tmp; say "== end after $((SECONDS - begin)) s"
