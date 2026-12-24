#!/bin/bash
# Card side: every net's searches against the CPU's (netrefs.sh). Needs card.lock held by the caller or free.
# netcheck.sh [name...]   prints one line a net; netmatch/exact.txt lists the nets that passed.
cd "$(dirname "$0")/.."
[ $# = 0 ] && : > netmatch/exact.txt
grep -v '^#' cuda/nets.txt | while read -r name layout file; do
  [ $# -gt 0 ] && [[ " $* " != *" $name "* ]] && continue
  [ "${file:0:1}" = / ] || file="$HOME/$file"
  a=$(timeout 90 nice -n 19 taskset -c 0,1 bin/rdnet --net "$file:$layout" --ref netmatch/$name.ref --lanes 300 --budget 2 2>&1 | grep -E 'IDENT|DIFF|rror|not a net' | tail -1)
  b=$(timeout 90 nice -n 19 taskset -c 0,1 bin/rdnet --net "$file:$layout" --ref netmatch/$name-long.ref --lanes 200 --budget 2 2>&1 | grep -E 'IDENT|DIFF|rror|not a net' | tail -1)
  echo "$name $layout: ${a%%(*} | ${b%%(*}"
  [[ "$a" == "IDENTICAL 300 of 300 "* && "$b" == "IDENTICAL 200 of 200 "* ]] && echo "$name" >> netmatch/exact.txt
done
echo CHECKDONE
