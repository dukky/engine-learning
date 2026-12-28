#!/bin/bash
# bash run.sh : the search made from the shared rules (c) against the hand-written one (h) on a rented card, written for an RTX 5090.
# At most TOTAL seconds (570) and gone at once when a file STOP appears beside this script. Uses one processor thread. Lines that count: results.txt; everything a program says: out/.
#   k  444 KB player, 25,000 nodes a move   s  small player, 5,000   t  a tune at 25,000   ..w  the same program, which can say in which step it hangs
cd "$(dirname "$0")" || exit 2; mkdir -p out; begin=$SECONDS; TOTAL=${TOTAL:-570}; pid=; smi=; n=0
export RG_KEEP_FREE_MB=${RG_KEEP_FREE_MB:-300} RG_STUCK=${RG_STUCK:-5}
SMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi); NET=data/net.nnue:a+skip; K="tt=0 tt8=4096 cont=14 corr=12 keep=7 eval=15"; S="tt=9 cont=0 corr=10 keep=7 eval=15"
say() { echo "$*" | tee -a results.txt; }
left() { echo $((TOTAL - (SECONDS - begin))); }
off() { [ -n "$pid" ] && { kill -9 $pid; wait $pid; } 2>/dev/null; pid=; }
finish() { off; [ -z "$smi" ] || kill $smi 2>/dev/null; rm -f smi.tmp; summary; say "== $1 after $((SECONDS - begin)) s"; trap - EXIT; exit 0; }
trap off EXIT; trap 'finish "INTERRUPTED"' INT TERM HUP
gate() { [ -e STOP ] && finish "STOPPED by the file STOP"; [ $(left) -gt 0 ] || finish "TIME IS OVER"; }
go() {  # SECONDS OUT command: looks five times a second whether to stop. Code 124: its time was over
  local end=$((SECONDS + $1)) o=$2 rc; shift 2; gate; $X "$@" > $o.txt 2> $o.err & pid=$!
  while kill -0 $pid 2>/dev/null; do [ -e STOP ] || [ $(left) -le 0 ] && gate; [ $SECONDS -lt $end ] || { off; return 124; }; sleep 0.2; done
  wait $pid; rc=$?; pid=; return $rc; }
alone() { local used=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${used:-0}" -lt ${MOST_USED:-1500} ] || finish "ANOTHER PROGRAM IS ON THE CARD ($used MB in use)"; }
job() { case ${1:1:1} in k) P=$K R=k5k N=25000;; s) P=$S R=s5k N=5000;; t) P=$K R=ksets N=25000;; esac; }
exact() {  # program: true if all its searches are the engine's
  local p=$1 rc l o a; job $p; n=$((n + 1)); o=out/$n-$p-exact; alone; go ${LIMIT:-25} $o bin/$p --net $NET --ref data/$R.ref --lanes 2000 --parts auto --slice 25000 --a "$P"; rc=$?
  l=$(grep ^IDENTICAL $o.txt | tail -1); say "exact $p: code $rc: ${l:-NO ANSWER}"; set -- $l; [ "$1" = IDENTICAL ] && [ "$2" = "$4" ] && [ "$4" -gt 0 ] && return 0
  say "NOT EXACT: $p is not timed. What it said:"; { tail -n 4 $o.err; tail -n 12 $o.txt; } | cut -c1-400 | sed 's/^/    /' | tee -a results.txt
  for a in "auto" "1:1 --slots 340"; do n=$((n + 1)); o=out/$n-$p-where; RG_TELL=3 go 20 $o bin/${p}w --net $NET --ref data/$R.ref --lanes 2000 --parts $a --slice 25000 --a "$P"; say "  where: ${p}w, processors $a: code $?"; { tail -n 3 $o.err; tail -n 40 $o.txt; } | cut -c1-600 | sed 's/^/    /' | tee -a results.txt; done; return 1; }
speed() {  # program split warm window label: sets V (M nodes/s) and SPLIT
  local p=$1 q=$2 a=$3 b=$4 o rc; job $p; [ -z "$NODES" ] || N=$NODES; [ $(left) -ge $((a + b + 6)) ] || { say "no time left for $5 $p"; V=; return 1; }
  alone; n=$((n + 1)); o=out/$n-$p-speed; $SMI --query-gpu=power.draw,clocks.sm,memory.used --format=csv,noheader,nounits -lms 500 > smi.tmp 2>/dev/null & smi=$!
  if [ ${p:1:1} = t ]; then go $((a + b + 25)) $o bin/$p --net $NET --starts data/openings.bin --lanes ${G[t]} --parts $q --slice 25000 --a "$P nodes=$N" --tune log=$o.log,iterations=5000,pairs=8,skip=0,every=$b,seconds=$((2 * b - 1)); rc=$?; V=$(cat $o.txt $o.err | sed -n 's/^exact \([0-9.]*\) M nodes.*/\1/p' | tail -1)
  else go $((a + b + 25)) $o bin/$p --net $NET --starts data/starts.bin --resume data/games.5000 --lanes ${G[${p:1:1}]} --parts $q --slice 25000 --threads 1 --warm $a --seconds $((a + b)) --a "$P nodes=$N"; rc=$?; V=$(sed -n 's/^RESULT.* mnps=\([0-9.]*\).*/\1/p' $o.txt); fi
  kill $smi 2>/dev/null; wait $smi 2>/dev/null; smi=; SPLIT=$(sed -n 's/^SPLIT net \([0-9]*\), moves \([0-9]*\),.*/\1:\2/p' $o.txt)
  [ -n "$V" ] || { say "FAILED $5 $p, code $rc: $({ grep -hE "STUCK|CUDA|REFUSED" $o.err $o.txt | head -2; tail -n 2 $o.err; } | tr '\n' ' ' | cut -c1-500)"; return 1; }
  say "$5 $p nodes $N games ${G[${p:1:1}]} split $SPLIT: $V M nodes/s, $(tail -n $((2 * b - 2)) smi.tmp | awk -F, -v v=$V '{p+=$1;c+=$2;if($3>m)m=$3}END{if(NR)printf "%.0f W, %.0f MHz, %.0f thousand nodes a joule, %d MB",p/NR,c/NR,v*1000/(p/NR),m}'), $(left) s left"; }
summary() { [ -s speeds.tmp ] || return; say "-- made from the rules (c) against hand-written (h), M nodes/s, mean of the rounds"
  awk '{s[$1" "$2]+=$3;m[$1" "$2]++;j[$1]=1}END{for(x in j){h=s[x" h"]/(m[x" h"]?m[x" h"]:1);c=s[x" c"]/(m[x" c"]?m[x" c"]:1);printf "%s: c %.2f (%d), h %.2f (%d)%s\n",x,c,m[x" c"],h,m[x" h"],(h*c>0)?sprintf(", c is %.1f%% of h",100*c/h):""}}' speeds.tmp | sort | tee -a results.txt; rm -f speeds.tmp; }
rm -f speeds.tmp; chmod +x bin/* lib/ld-linux-x86-64.so.2 2>/dev/null; X=
bin/hk --lanes 2>&1 | grep -q GLIBC && { D=$(dirname "$(ldconfig -p 2>/dev/null | sed -n 's/.*=> \(.*libcuda.so.1\)$/\1/p' | head -1)" 2>/dev/null); X="lib/ld-linux-x86-64.so.2 --library-path lib:${D:-/usr/lib/x86_64-linux-gnu}:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/lib64"; }
say "== $(date -u +%FT%TZ) $(cat VERSION) | $($SMI --query-gpu=name,driver_version,power.limit,memory.free --format=csv,noheader | head -1)"; gate; alone
free=$($SMI --query-gpu=memory.free --format=csv,noheader,nounits | head -1); declare -A ok G at
# 1. exactness
for p in ck hk ct ht cs hs; do exact $p && ok[$p]=1; done
# games at a time, the same for both programs: so many a warp, if the card's memory holds them
for j in k:16 t:14 s:22; do g=${j#*:} j=${j%:*}; for p in c$j h$j; do f=$(ls out/*-$p-exact.txt | tail -1); e=$(sed -n 's/^bytes a lane: \([0-9]*\).*/\1/p' $f | head -1); w=$(sed -n 's/^warps: \([0-9]*\),.*/\1/p' $f | head -1)
  m=$(((free - 1000) * 1048576 / ${e:-99999999} / 64 * 64)); q=$((${w:-448} * g / 64 * 64)); [ $q -le $m ] || q=$m; [ -n "${G[$j]}" ] && [ ${G[$j]} -le $q ] || G[$j]=$q; done; done
# 2. a short run in which each finds its split of the processors (net:moves), then two rounds in turn with it
for p in ck hk ct ht cs hs; do [ -n "${ok[$p]}" ] && speed $p auto 6 ${LOOK:-9} "look" && at[$p]=$SPLIT; done
for r in 1 2; do for j in k t s; do o="c h"; [ $r = 2 ] && o="h c"; for x in $o; do p=$x$j; [ -n "${at[$p]}" ] && speed $p ${at[$p]} 7 10 "round $r" && echo "$j $x $V" >> speeds.tmp; done; done; done
# 3. if time is left: 1,000 nodes a move with the small player; the split finds itself
for x in c h h c; do p=${x}s; [ -n "${at[$p]}" ] && NODES=1000 speed $p auto 9 9 "1,000 nodes" && echo "s-1000-nodes $x $V" >> speeds.tmp; done
finish "END"
