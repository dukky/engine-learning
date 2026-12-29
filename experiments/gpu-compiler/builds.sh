#!/bin/bash
# builds.sh LIST: card programs of the staged form, one after the other; a line "NAME PLAYER ORDER GROUP DUP [dear=X] FLAGS..." each. PLAYER as in build.sh (k, s, t), ORDER a file in out/ or -
cd "$(dirname "$0")"; export PATH=$HOME/cuda-12.8/bin:$PATH STAGED=1 WENT=orders/went-k.json
while read n p o g d f; do export DEAR=; case $f in dear=*) DEAR=${f%% *}; DEAR=${DEAR#dear=}; f=${f#dear=$DEAR}; esac; [ -n "$n" ] || continue; case $o in -) export ORDER2=;; staged.json|e-*) export ORDER2=orders/$o;; *) export ORDER2=out/$o;; esac
  PLAYER=$p GROUP=$g DUP=$d DEFS="$f" nice -n 19 taskset -c ${CPUS:-4,5} ./build.sh staged rustduck $n > out/build-$n.txt 2>&1; echo "$n $?: $(grep -A4 warp_k gen/$n/nvcc.log | grep -oE "Used [0-9]+ registers|[0-9]+ bytes spill stores" | tr '\n' ' ')"
done < $1; echo BUILDS-DONE
