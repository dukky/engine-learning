#!/bin/sh
# Same positions through the CPU search and the CUDA source; prints how many results agree.
# usage: cuda/check.sh emu|cuda WIDTH NET FEATURE_BITS FEATURE_NAMES
cd "$(dirname "$0")/.."
kind=$1; w=$2; net=$3; bits=$4; names=$5
a="--n 256 --nodes 2000 --seed 9 --show"
bin=bin/search_w0; extra=""; [ "$w" != 0 ] && { bin=bin/search_n$w; extra="--net $net"; }
$bin $a --cpu 1 --features $names $extra | grep '^  ' > bin/check.cpu
bin/search_$kind$w $a --lanes 64 --features $bits $extra | grep '^  ' > bin/check.gpu
echo "$(paste -d'|' bin/check.cpu bin/check.gpu | awk -F'|' '$1 == $2' | wc -l | tr -d ' ') of 256 identical"
