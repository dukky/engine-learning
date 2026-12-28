#!/bin/bash
# cuda/pack-rules/build.sh OUT: the pack that times the search made from the shared rules against the hand-written one on a rented card. No card needed. ARCH: sm_120 (an RTX 5090).
# NET: the net; STARTS, GAMES: openings and the games played from them (they belong together: timings go on from the middle of these games); OPENINGS: 40,000 for the tune; REFS: k5k.ref s5k.ref ksets.ref; LIBS: a pack's lib/
set -e; cd "$(dirname "$0")/../.."; out=$1; ARCH=${ARCH:-sm_120}; export PATH=$HOME/cuda-12.8/bin:$PATH; r="nice -n 19 taskset -c ${CPUS:-0-3}"; mkdir -p $out/bin $out/data
cp $STARTS $out/data/starts.bin; cp $GAMES $out/data/games.5000; cp $OPENINGS $out/data/openings.bin; cp $NET $out/data/net.nnue; cp $REFS/{k5k,s5k,ksets}.ref $out/data/; rm -rf $out/lib; cp -r $LIBS $out/lib; cp cuda/pack-rules/{run.sh,README} $out/; echo "$(git log -1 --format=%h) $ARCH" > $out/VERSION
P="-DRG_WARPGAME -DNF_GENERAL -DNF_CHEAP=1 -DW_GROUPS=16 -DW_MGROUPS=8 -DNETW=0"; T="-DRG_FIX_TT=0 -DRG_FIX_CONT=14 -DRG_FIX_CORR=12 -DRG_FIX_TT8=4096"
for w in "" w; do D=; [ -z "$w" ] || D=-DRG_WHERE
  for p in k s t; do case $p in k) Q=$T;; s) Q=-DRG_SMALL;; t) Q="$T -DRG_TUNE -DRG_MATCH -DRG_SHARE";; esac
    (ulimit -v 7000000; $r nvcc -arch=$ARCH -w -std=c++17 -O3 --fmad=false $P $Q $D $MORE cuda/rdsearch.cu -o $out/bin/h$p$w)
    (cd ../gpu-compiler; NVCC="nvcc" ARCH=$ARCH STAGED=1 WENT=orders/went-k.json ORDER2=orders/staged.json PLAYER=$p DEFS="$D $MORE" $r ./build.sh staged rustduck pack-$ARCH-$p$w > /dev/null); cp ../gpu-compiler/bin/staged-pack-$ARCH-$p$w $out/bin/c$p$w; echo "built h$p$w c$p$w"
  done; done
LC_ALL=C sed -i "s#$HOME/#$(echo "$HOME/" | sed 's#[^/]#x#g')#g" $out/bin/*  # the compiler notes the path of its own libraries
bash -n $out/run.sh; ! grep -rlE "BEGIN .*PRIVATE|ghp_|hf_[A-Za-z0-9]{20}|/home/" $out/run.sh $out/README $out/VERSION; for f in $out/bin/*; do ! strings $f | grep -qE "$HOME|ghp_|PRIVATE KEY" || { echo "names something of this machine: $f"; exit 1; }; done
[ $(sha256sum $out/bin/* | cut -d' ' -f1 | sort -u | wc -l) = 12 ] || { echo "two programs are the same file"; exit 1; }
tar czf $out.tgz -C $(dirname $out) $(basename $out); du -h $out.tgz
