#!/bin/bash
# t9.sh "prog:lanes:budget[:player]" ...  each timed 8 s, the whole list twice, in one hold of the lock
cd "$(dirname "$0")/.."
export PATH=$PATH:/usr/lib/wsl/lib
exec 9> card.lock; flock 9; date -u
for r in $REFS; do IFS=: read p f l <<< "$r"; echo "$p $f: $(timeout 60 bin/$p --net bin/rustduck.nnue --ref bin/desk/$f.ref --lanes $l --budget 1 | grep -E 'IDENT|DIFF')"; done
for i in 1 2; do for c in "$@"; do IFS=: read p l b a <<< "$c"
  nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits -l 1 > w9.txt 2>/dev/null & s=$!
  o=$(timeout 60 bin/$p --net bin/rustduck.nnue --starts bin/desk/starts.bin --nodes ${N:-1000} --lanes $l --budget $b --seconds 8 --a "${a:-keep=7}" | grep RESULT |
    sed -E "s/.*mnps=([0-9.]*).*evals_node=([0-9.]*) fill=([0-9.]*).*overflows=([0-9]*).*/\1 M nodes\/s fill \3 evals \2 overflows \4/")
  kill $s; echo "$o  $p lanes $l budget $b ${a} $(awk 'NR>3{s+=$1;n++} END{printf "%.0f W", s/n}' w9.txt)"
done; done
echo TDONE
