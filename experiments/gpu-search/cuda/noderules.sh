#!/bin/bash
# The two node rules on the card (finish the depth; spend by how settled the move is): exactness, what uneven search lengths cost in
# speed, and a match on against off at equal average nodes. At most 60 minutes, counted from the moment the card is ours.
# Fixed before the start:
#   PLAYER  tt8=8192 cont=14 corr=12, one evaluation cache for both (700 KB a player), as many games as fit, 5,600 at most
#   RULES   on: no new depth after SOFT5 = 3,575 nodes moved by the clock's rules, hard stop at 17,500; off: hard stop at 5,000. Set on the
#           CPU with this player so that both spend the same on average: 4,946 and 4,965 a move over 800 games. At 25,000 nodes SOFT25 =
#           25,250 and hard stops of 87,500 and 25,000 (24,500 gave 24,029 against 24,787 over 200 games, hence 3% more).
#   MATCH   3,000 pairs at 5,000 nodes, openings 20,000 to 22,999 of STARTS, no early stopping. If it does not end in its time there is no result:
#           the games that end first are not a fair sample.
#   touch GO_RULES starts it. Environment as gamemem.sh, and TR: folder of the reference files with full tables.
cd "$(dirname "$0")/.."; O=noderules.txt; mkdir -p bin
until [ -e GO_RULES ]; do sleep 5; done
trap '[ -n "$AFTER" ] && touch "$AFTER"' EXIT
SOFT5=3575; SOFT25=25250
exec 9> "$LOCKS/card.lock"; flock 9
[ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 5; done
END=$(($(date +%s) + 3480)); left() { echo $((END - $(date +%s))); }
say() { echo "$*" | tee -a $O; }
# run SECONDS COMMAND...: never beyond the hour
run() { local s=$1 l=$(left); shift; [ $s -gt $l ] && s=$l; [ $s -lt 5 ] && return 1; timeout -k 5 $s $RUN "$@"; }
say "# $(cat COMMIT 2>/dev/null), SOFT5 $SOFT5, SOFT25 $SOFT25, $(date -u +%FT%TZ)"
B="-arch=sm_61 -w -std=c++17 -O3 -DNETW=0 --fmad=false -DRG_TUNE -DRG_MATCH -DNF_GENERAL"
build() { local out=$1; shift; rm -f bin/$out; (ulimit -v 6000000; run 300 ${NVCC:-nvcc} $B "$@" cuda/rdsearch.cu -o bin/$out >> build.err 2>&1); [ -x bin/$out ] || { say "BUILD FAILED $out"; exit 1; }; }
build rules -DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=8192 -DRG_SHARE
build rfull -DRG_FULL -DRG_GAP=2
T="tt=0 tt8=8192 cont=14 corr=12 keep=7 eval=14"; ok=1
ref() { local l=$(run 90 bin/$1 --net $NET --ref $2 --lanes $4 --budget 6 ${3:+--a "$3"} 2>&1 | grep -v "^bytes\|^card" | tail -1); say "exact $(basename $2) [$3]: $l"; set -- $l; [[ "$l" == IDENTICAL*" 0 overflows" ]] && [ "$2" = "$4" ] || ok=0; }
for f in d1k s5k slong s50k; do ref rfull $TR/$f.ref "" 160; done                       # rules off, full tables: as before the change
ref rules card/off5k.ref "$T" 1000                                                      # rules off, this player
ref rules card/on5k.ref "$T soft=$SOFT5 rule=1" 1000
ref rules card/on25k.ref "$T soft=$SOFT25 rule=1" 200
[ $ok = 1 ] || { say "NOT EXACT: nothing more is run"; exit 1; }
each=$(run 60 bin/rules --net $NET --starts $STARTS --lanes 32 --games 1 --a "$T nodes=100" 2>&1 | sed -n 's/^bytes a lane: \([0-9]*\).*/\1/p')
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
L=$(((free - 900) * 1048576 / ${each:-1700000} / 32 * 32)); [ $L -gt 5600 ] && L=5600
say "games at once: $L ($each bytes each, $free MB free)"
speed() { rm -f sp.log; local v=$(run $(($3 + 25)) bin/rules --net $NET --starts $STARTS --lanes $L --budget 6 --tune log=sp.log,iterations=1500,pairs=8,skip=0,every=$(($3 / 3)),seconds=$3 --a "$T $2" 2>&1 | grep "^exact" | tail -1); say "speed $1: ${v:-failed}"; }
on5="nodes=17500 soft=$SOFT5 rule=1"; off5="nodes=5000"
speed "off 5,000" "$off5" 75; speed "on 5,000" "$on5" 75; speed "on 5,000" "$on5" 75; speed "off 5,000" "$off5" 75
speed "off 25,000" "nodes=25000" 120; speed "on 25,000" "nodes=87500 soft=$SOFT25 rule=1" 120
say "== match on (A) against off (B), $(left) s left, $(date -u +%T)"
D="21 2240 1040 4608 90 249 75 17 28 1024 0 0 1056 1143 1940 -260"; printf '%s\n%s\n' "$D" "$D" > same.sets
rm -f rules-match.log rules-match.dump
run 2400 bin/rules --net $NET --starts $STARTS --lanes $L --budget 6 --tune log=rules-match.log,fixed=same.sets,pairs=3000,skip=20000,spendA=17500:$SOFT5:1,spendB=5000:0:0,dump=rules-match.dump,dumped=100 --a "$T nodes=5000" > rules-match.out 2> rules-match.err
code=$?
grep "MATCH\|average nodes" rules-match.out | tee -a $O; [ $code = 0 ] || say "the match did not end (code $code): no result"
say "end $(date -u +%T), $(left) s left"
