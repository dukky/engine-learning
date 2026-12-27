#!/bin/bash
# cuda/pack-5k/build.sh OLD_PACK OUT: OLD_PACK gives net, openings and libraries (pack-5090-parts3). ARCH: sm_120 for an RTX 5090
set -e; cd "$(dirname "$0")/../.."; old=$1 out=$2; export PATH=$HOME/cuda-12.8/bin:$PATH; mkdir -p $out/bin $out/data; cp -r $old/lib $out/; cp $old/data/{net.nnue,starts.bin,games.5000} refs/s5k.ref $out/data/; cp cuda/pack-5k/run.sh $out/; git log -1 --format='%h' > $out/VERSION
(ulimit -v 6000000; exec 8> build.lock; flock 8; timeout 240 nice -n 19 taskset -c 8-9 nvcc -arch=${ARCH:-sm_120} -w -std=c++17 -O3 -DNETW=0 --fmad=false -DNF_GENERAL -DRG_WARPGAME -DNF_CHEAP=1 -DW_GROUPS=16 -DW_MGROUPS=8 -DRG_SMALL cuda/rdsearch.cu -o $out/bin/ws)
bash -n $out/run.sh; tar czf $out.tgz -C $(dirname $out) $(basename $out); sha256sum $out.tgz; du -h $out.tgz
