#!/bin/bash
# round6.sh: less code in the loop: rare steps in a function of their own (--rare), pieces copied less often (--dup). Card programs, then stand-ins. CPUS
cd "$(dirname "$0")"; export CPUS=${CPUS:-4-7} PATH=$HOME/cuda-12.8/bin:$PATH; cat > out/l6 <<L
ga k staged.json 5 14
gb k staged.json 5 14 rare=0.008
gc k staged.json 5 14 rare=0.03
gd k staged.json 5 5 rare=0.008
ge k staged.json 5 5
gas s staged.json 5 14
gbs s staged.json 5 14 rare=0.008
gcs s staged.json 5 14 rare=0.03
gds s staged.json 5 5 rare=0.008
gbt t staged.json 5 14 rare=0.008
gdt t staged.json 5 5 rare=0.008
L
timeout 3000 ./builds.sh out/l6
r="nice -n 19 taskset -c $CPUS"; for v in "gb 14" "gd 5"; do set -- $v; for p in k s t; do STAGED=1 WENT=orders/went-k.json ORDER2=orders/staged.json PLAYER=$p RARE=0.008 DUP=$2 timeout 900 $r ./build.sh stand rustduck st-$1$p > out/b-$1$p.txt 2>&1 || grep -m3 error out/b-$1$p.txt; done; done
for x in gb gd; do for f in "k5k k k" "s5k s s" "ksets k t"; do set -- $f; echo "$x $1: $(timeout 1500 $r ./stand.sh stand-st-$x$3 $1 $2 2>&1 | grep -E "IDENT|NO ANS" | tail -1)"; done; done; echo ROUND6-DONE
