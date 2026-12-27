#!/bin/bash
# The last turn of 27 December, under 40 minutes: exactness of the final programs, then speeds before and after, in turn: a tune, a net match, one player; then a whole data run.
# PK, PS: split for 25,000 nodes and for the small player at 5,000. EK, GK, ES, GS: evaluation cache and games. "Before" are the programs of 26 December (OLD), and program 1 (gt, nm).
cd "$(dirname "$0")/.."; export PATH=$HOME/cuda-12.8/bin:/usr/lib/wsl/lib:$PATH; F=${NET:-$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue}; N=$F:a+skip; G=$HOME/agent-runs/gpu-search-speed/day2/starts40k.bin
OLD=$HOME/agent-runs/gpu-warp/bin; N2=$HOME/agent-runs/gpu-warp/A2.nnue:a+skip; PK=${PK:-13:5} PS=${PS:-12:6} EK=${EK:-16} GK=${GK:-7168} ES=${ES:-15} GS=${GS:-10240} Q="--slice ${SLICE:-25000}"; begin=$SECONDS
K="tt=0 tt8=4096 cont=14 corr=12 keep=7"; S="tt=9 cont=0 corr=10 keep=7"; . cuda/sp.sh; r="nice -n 5 taskset -c 8,9"; good=1
ref() { local l=$(timeout -k 3 90 $r bin/$1 --net $N --ref refs/$2.ref --lanes 2000 --parts $4 --a "$3 eval=13" 2>&1 | grep -E "^IDENTICAL|CUDA|rror" | tail -1); echo "$1 $2: $l"; [ "$(echo $l | cut -d' ' -f2)" = "$(echo $l | cut -d' ' -f4)" ] && [ -n "$l" ] || good=0; }
ref wk k5k "$K" $PK; ref wk k25k "$K" $PK; ref ws s5k "$S" $PS; ref ws s25k "$S" $PS; ref wt ksets "$K" $PK; ref wt kclock "$K" $PK; ref wm k5k "$K" $PK; ref wa k5k "$K" $PK
rm -f fin.log fin.dump; timeout 120 $r bin/wt --net $N --starts $G --lanes 512 --parts $PK --a "$K eval=13 nodes=5000" --tune log=fin.log,iterations=33,pairs=8,skip=0,dump=fin.dump,dumped=512 2>&1 | grep -E "OVER|CUDA|rror"
cuda/shapes.sh card; cuda/shapes.sh cmp | grep p2
[ $good = 1 ] || { echo "NOT EXACT: no speeds"; exit 1; }
tune() { local p=$1 n=$2; shift 2; rm -f tn.log; echo "tune $(basename $p) $n games $*: $(timeout 130 $r $p --net $N --starts $G --lanes $n "$@" --a "$K eval=${E:-15} nodes=25000" --tune log=tn.log,iterations=3000,pairs=8,skip=0,every=35,seconds=70 2>&1 | grep '^exact' | tail -1 | cut -c1-110)"; }
for i in 1 2; do E=15 tune $OLD/ht 6144 --parts 13:5; E=15 tune bin/wt 6144 --parts $PK $Q; E=15 tune bin/gt 8256 --budget 2; done
echo "A2 A 8000 0 $N2 $N 25000 25000" > mt.txt
match() { local p=$1 n=$2; shift 2; echo "net match $(basename $p) $n games $*: $(timeout 128 $r $p --net $N --matches mt.txt --starts $G --nodes 25000 --lanes $n "$@" --a "$K eval=15" 2>&1 | grep 'M nodes/s' | tail -1 | cut -c1-110)"; }
for x in "$OLD/hm 6144 --parts 13:5" "bin/wm 6144 --parts $PK $Q" "$OLD/nm 8256 --budget 2"; do match $x; done
for i in 1 2; do sp $OLD/a61 25000 16 6144 13 9 "$K" --parts 13:5; sp bin/wk 25000 $EK $GK 13 9 "$K" --parts $PK $Q; sp $OLD/hs 5000 14 8192 13 9 "$S" --parts 13:5; sp bin/ws 5000 $ES $GS 13 9 "$S" --parts $PS $Q; done
echo "turn so far $((SECONDS - begin)) s"
PARTS=$PS LANES=$GS PLAYER="$S eval=$ES" cuda/datarun.sh card final 5000 12000 1227002 $Q
echo "== end after $((SECONDS - begin)) s"
