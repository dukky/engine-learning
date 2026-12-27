#!/bin/bash
# rules_check.sh: every number that a register of the card holds in fewer bytes than the engine does, watched while 2,000 searches of each reference set and
# 2,000 with option values at the ends of a tune's ranges are made. JOBS at a time.
cd "$(dirname "$0")"; mkdir -p out; N=${NET:-$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue}; K="tt=0 tt8=4096 cont=14 corr=12"; S="tt=9 cont=0 corr=10"
DEFS="-DRG_TUNE -DGEN_CHECKED" ./build.sh check rustduck checked > /dev/null || exit 1
one() { echo "$1 $2: $(bin/check-checked $N --ref ${REFS:-refs}/$1.ref $2 $3 2>&1 | grep -E "same|NARROW|fit" | tail -1)"; }; export -f one; export N K S
printf '%s\n' "s5k||$S" "k5k||$K" "ksets||$K" "s25k||$S" "k25k||$K" "k5k|--extreme 1|$K" "s5k|--extreme 2|$S" "k25k|--extreme 3 --n 500|$K" | xargs -P ${JOBS:-3} -I{} bash -c 'IFS="|" read a b c <<< "{}"; one "$a" "$b" "$c"' | tee out/narrow.txt
