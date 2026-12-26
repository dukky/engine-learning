#!/bin/bash
# Run 3 of LIMITS.md and the size of the worse set for KNOWN2.md, in one turn on the card. Environment as known.sh; needs card.lock held (cuda/turn.sh)
# and bin/tune, bin/tunereplay built beforehand. SECONDS_MAX: the matches are stopped then; a match that has not ended has no result.
cd "$(dirname "$0")/.."; mkdir -p "$OUT"; O=$OUT/limits.txt
say() { echo "$*" | tee -a "$O"; }
. cuda/limits.conf   # B5 C5 D5 B25 C25: the limits, D25 the clock
T="tt=0 tt8=4096 cont=14 corr=12 keep=7 eval=16"
nvidia-smi --query-gpu=power.limit --format=csv,noheader >> "$O"; say "== limits, $(cat COMMIT), $(date -u +%FT%TZ)"
ref() { local l=$(timeout -k 5 200 $RUN bin/tune --net $NET --ref $REFS/$1.ref --lanes $2 --budget 2 --a "$T" 2>&1 | grep -v "^bytes\|^card" | tail -1); say "exact $1: $l"; set -- $l; [[ "$l" == IDENTICAL*" 0 overflows" ]] && [ "$2" = "$4" ] || { say "NOT EXACT"; exit 1; }; }
ref k5k 2000; ref k25k 300; ref kclock 300
A5=n5000:0:0; A25=n25000:0:0
cat > $OUT/limits.list <<L
set today 21 2240 1040 4608 90 249 75 17 28 1024 0 0 1056 1143 1940 -260 48
set worse $WORSE
match dc25 1500 20000 $D25 n87500:$C25:1 today today
match cb25 1500 20000 n87500:$C25:1 n87500:$B25:0 today today
match ba25 1500 20000 n87500:$B25:0 $A25 today today
match size 1000 38000 c1000000:10000 c1000000:10000 worse today
match dc5 2000 30000 $D5 n17500:$C5:1 today today
match cb5 2000 30000 n17500:$C5:1 n17500:$B5:0 today today
match ba5 2000 30000 n17500:$B5:0 $A5 today today
match level5 2000 32000 n8750:2500:1 $A5 today today
L
rm -f $OUT/limits.log
$RUN bin/tune --net $NET --starts $STARTS --lanes 5504 --budget 2 --a "$T nodes=25000" --tune "log=$OUT/limits.log,matches=$OUT/limits.list,seconds=${SECONDS_MAX:-6900},dump=$OUT/limits.dump,dumped=100000" >> "$O" 2>> "$OUT/limits.err" || say "ended badly"
say "== end limits, $(date -u +%FT%TZ)"
