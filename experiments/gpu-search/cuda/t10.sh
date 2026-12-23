#!/bin/bash
# t10.sh "prog lanes budget options..." ...  each timed 8 s, the list twice, in one hold of the lock. Small player.
cd "$(dirname "$0")/.."
export PATH=$PATH:/usr/lib/wsl/lib
exec 9> card.lock; flock 9; date -u
for r in $REFS; do IFS=: read p f l <<< "$r"; echo "$p $f: $(timeout 60 bin/$p --net bin/rustduck.nnue --ref bin/desk/$f.ref --lanes $l --budget 1 $REFOPTS | grep -E 'IDENT|DIFF')"; done
one() {
  local c="$*" p=$1 l=$2 b=$3 o; shift 3
  o=$(timeout $((${SECS:-8} + 50)) bin/$p --net bin/rustduck.nnue --starts bin/desk/starts.bin --nodes ${N:-1000} --lanes $l --budget $b --seconds ${SECS:-8} "$@" keep=7 | grep -E "RESULT|kernel" |
    sed -E "s/.*mnps=([0-9.]*).*evals_node=([0-9.]*) fill=([0-9.]*).*overflows=([0-9]*).*/\1 M nodes\/s fill \3 evals \2 overflows \4/" | tr '\n' ' ')
  echo "$o  $c nodes ${N:-1000}"
}
for i in 1 2; do for c in "$@"; do one $c; done; done
echo TDONE
