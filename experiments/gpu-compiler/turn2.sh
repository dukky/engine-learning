#!/bin/bash
# One turn on the card: turn2.sh LIST ROUNDS LIMIT_SECONDS. LIST: lines "PROGRAM KIND [SPLIT]", SPLIT as 10:6 (processors for the net and for the moves), with KIND k (444 KB, 25,000 nodes, one player), s (small, 5,000), t (a tune, 25,000).
# First every program repeats 2,000 known searches (a tune's: 1,000 with 8 sets of values); one that fails is not timed. Then speeds in turn, whole games, 150 W.
cd "$(dirname "$0")"; export PATH=$HOME/cuda-12.8/bin:/usr/lib/wsl/lib:$PATH; F=${NET:-$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue}; N=$F:${LAYOUT:-a}+skip; G=$HOME/agent-runs/gpu-search-speed/day2/starts40k.bin; begin=$SECONDS; LIMIT=${3:-1140}
K="tt=0 tt8=4096 cont=14 corr=12 keep=7"; S="tt=9 cont=0 corr=10 keep=7"; mkdir -p out; cd out; . ../../gpu-search/cuda/sp.sh; r="nice -n 5 taskset -c 8,9"; declare -A bad seen; echo "== $(date -u +%FT%TZ) $*" >> speeds.txt
exact() { local p=$1 f=k5k a=$K q=13:5; [ $2 = s ] && f=s5k a=$S q=12:6; [ $2 = t ] && f=ksets; local l=$(timeout -k 3 90 $r $p --net $N --ref ../refs/$f.ref --lanes 2000 --parts $q --a "$a eval=13" 2>&1 | grep -E "^IDENTICAL|CUDA|rror" | tail -1); echo "$(basename $p) $f: $l" | tee -a speeds.txt; set -- $p $l; [ "$2" = IDENTICAL ] && [ "$3" = "$5" ] || bad[$p]=1; }
cmp_all() { local a b; for a in $(cut -d" " -f1 $1 | sort -u); do for b in $(cut -d" " -f1 $1 | sort -u); do [ "$a" != "$b" ] && cmp -s $a $b && { echo "REFUSED: $a and $b are the same program" | tee -a speeds.txt; exit 1; }; done; done; }
tune() { rm -f tn.log; echo "tune $(basename $1) $2: $(timeout 130 $r $1 --net $N --starts $G --lanes 6144 --parts $2 --slice 25000 --a "$K eval=15 nodes=25000" --tune log=tn.log,iterations=3000,pairs=8,skip=0,every=30,seconds=60 2>&1 | grep '^exact' | tail -1 | cut -c1-110)" | tee -a speeds.txt; }
cmp_all $1
while read p k q; do [ -n "$p" ] && [ -z "${seen[$p$k]}" ] && { seen[$p$k]=1; exact $p $k; }; done < $1
for i in $(seq $2); do while read p k q; do [ -n "$p" ] && [ -z "${bad[$p]}" ] || continue; [ $((SECONDS - begin)) -lt $((LIMIT - 75)) ] || { echo "no time: $p" | tee -a speeds.txt; continue; }
  case $k in k) sp $p 25000 16 7168 12 9 "$K" --parts ${q:-13:5} --slice 25000;; s) sp $p 5000 15 10240 11 9 "$S" --parts ${q:-12:6} --slice 25000;; t) tune $p ${q:-13:5};; esac
  grep -q "^WPROF" run.log 2>/dev/null && grep -A100 "^WPROF" run.log > prof-$(basename $p).txt; done < $1; done
echo "== end after $((SECONDS - begin)) s" | tee -a speeds.txt
