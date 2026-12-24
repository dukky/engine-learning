#!/bin/bash
# CPU side of the net matches: the same searches by Rustduck's evaluation of every net (its layout's bridge), for the
# card to reproduce, and the hash of every file. usage: netrefs.sh (on the machine that has the nets)
cd "$(dirname "$0")/.."; mkdir -p netmatch
: > netmatch/hashes.txt
grep -v '^#' cuda/nets.txt | while read -r name layout file; do
  [ "${file:0:1}" = / ] || file="$HOME/$file"
  export RD_BRIDGE=$PWD/netmatch/bridges/bridge-$layout.so RD_NETFILE=$file
  echo "$(sha256sum "$file" | cut -d' ' -f1) $name $layout $file" >> netmatch/hashes.txt
  a=$(nice -n 19 taskset -c 0,1 bin/lanecheck x --n 300 --nodes 1000 --seed 21 --dump netmatch/$name.ref tt=9 cont=0 corr=10 2>&1 | tail -1)
  b=$(nice -n 19 taskset -c 0,1 bin/lanecheck x --n 200 --nodes 2000 --plies 160 --seed 22 --dump netmatch/$name-long.ref tt=9 cont=0 corr=10 2>&1 | tail -1)
  echo "$name $layout: ${a%%;*}; ${b%%;*}; $(sha256sum netmatch/$name.ref | cut -c1-12)"
done
echo REFSDONE
