#!/bin/bash
# A whole training-data run with program 2: GAMES at NODES a move with the small player, then the engine repeats REPLAY of them and the trainer's file is made and checked.
#   cuda/datarun.sh card NAME NODES GAMES SEED [ARGS]     (inside turn.sh)      cuda/datarun.sh check NAME [REPLAY] [PROCESSES]     (no card)
cd "$(dirname "$0")/.."; export PATH=$HOME/cuda-12.8/bin:/usr/lib/wsl/lib:$PATH; what=$1 n=$2; shift 2; N=${NET:-$HOME/agent-runs/gpu-search-speed/day2/n3/A.nnue}:a+skip; mkdir -p data
P=${PLAYER:-tt=9 cont=0 corr=10 keep=7 eval=14}
case $what in
card) timeout ${LIMIT:-840} nice -n 5 taskset -c 8-10 bin/${PROGRAM:-ws} --net $N --depth 64 --datagen data/$n.rdg --nodes $1 --games $2 --seed $3 --lanes ${LANES:-8192} --parts ${PARTS:-13:5} --threads 2 --a "$P" "${@:4}" > data/$n.log 2>&1; echo "$n: code $?"; tail -4 data/$n.log | cut -c1-300 ;;
check) C="${CXX:-g++} -std=c++17 -O3 -w"; for t in dgreplay dgconvert dgverify; do [ bin/$t -nt port/$t.cpp ] || $C port/$t.cpp -o bin/$t -ldl || exit 1; done
  RD_BRIDGE=$PWD/bin/liblab.so nice bin/dgreplay data/$n.rdg ${1:-500} ${EVERY:-1} ${2:-2} 2>&1 | tail -4
  nice bin/dgconvert data/$n.rfp data/$n.rdg 2>&1 | tail -2; [ -x "$TRAINER" ] && { nice $TRAINER unpack data/$n.rfp data/$n.bin > /dev/null 2>&1; nice bin/dgverify data/$n.rdg data/$n.bin 2>&1 | tail -8; rm -f data/$n.bin; } ;;
esac
