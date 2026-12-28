#!/bin/bash
# builds.sh LIST: card programs of the staged form, one after the other; a line "NAME PLAYER ORDER GROUP DUP [dear=X fold=X land=X rare=X] FLAGS..." each. PLAYER as in build.sh (k, s, t), ORDER a file in out/ or -
cd "$(dirname "$0")"; export PATH=$HOME/cuda-12.8/bin:$PATH STAGED=1 WENT=orders/went-k.json
while read n p o g d f; do export DEAR= FOLD= LAND= RARE=; for x in $f; do case $x in dear=*) DEAR=${x#*=};; fold=*) FOLD=${x#*=};; land=*) LAND=${x#*=};; rare=*) RARE=${x#*=};; esac; done; f=$(echo " $f" | sed -E "s/ (dear|fold|land|rare)=[^ ]*//g"); [ -n "$n" ] || continue; case $o in -) export ORDER2=;; staged.json|e-*) export ORDER2=orders/$o;; *) export ORDER2=out/$o;; esac
  PLAYER=$p GROUP=$g DUP=$d DEFS="$f" nice -n 19 taskset -c ${CPUS:-0-3} ./build.sh staged rustduck $n > out/build-$n.txt 2>&1; echo "$n $?: $(grep -A4 warp_k gen/$n/nvcc.log | grep -oE "Used [0-9]+ registers|[0-9]+ bytes spill stores" | tr '\n' ' ')"
done < $1; echo BUILDS-DONE
