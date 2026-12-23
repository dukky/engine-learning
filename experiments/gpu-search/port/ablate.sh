#!/bin/sh
# Each reduction of the state against the full search: ablate.sh PAIRS STARTS LOG
cd "$(dirname "$0")/.."
for v in tt=13 tt=11 tt=9 cont=12 cont=0 corr=10 corr=0 counter=0 capture=0 threat=0 singular=0 probcut=0 "tt=11 cont=12 corr=10"; do
  for n in 1000 2000 5000; do
    echo "$v nodes=$n: $(./bin/port_match --starts "$2" --nodes $n --pairs $1 $v)" | tee -a "$3"
  done
done
