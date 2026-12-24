#!/bin/bash
# Training games at NODES nodes a move for MINUTES minutes, GAMES at once, then the checks (3 minutes at most). All output is
# printed at once and kept in out/log.txt; the generator has a hard timeout; games go to disk in blocks during the run.
cd "$(dirname "$0")"
NODES=${NODES:-5000}; GAMES=${GAMES:-110000}; MINUTES=${MINUTES:-25}; SEED=${SEED:-1224105}; WINDOWS=${WINDOWS:-1-5,5-15,15-25}; EVERY=${EVERY:-0}
export RG_KEEP_FREE_MB=${RG_KEEP_FREE_MB:-1000}
SMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)
for p in generate dgconvert datacheck; do [ -x bin/$p ] || { echo "run build.sh first"; exit 1; }; done
[ -e out ] && { echo "out/ is there already: move it away first"; exit 1; }
mkdir out; exec > >(tee -a out/log.txt) 2>&1
begin=$SECONDS
echo "== $(date -u +%FT%TZ) $(cat VERSION) | $($SMI --query-gpu=name,driver_version,power.limit,memory.used,memory.total --format=csv,noheader) | $(nproc) CPU threads,$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) | memory free $(free -m | awk '/^Mem/{print $7}') MB, disk free $(df -m --output=avail . | tail -1 | tr -d ' ') MB"
echo "-- rs5ks: $(timeout -k 2 60 bin/generate --net data/rustduck.nnue --ref data/rs5ks.ref --lanes 512 --budget 1 2>&1 | tail -1)"
(while :; do echo "$(date +%s), $($SMI --query-gpu=power.draw,clocks.sm,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits)"; sleep 2; done > out/watts.csv) & w=$!
trap 'kill $w 2> /dev/null' EXIT
t0=$(date +%s)
timeout -k 5 $((MINUTES * 60 + 120)) bin/generate --net data/rustduck.nnue --depth 64 --budget 1 --datagen out/games.rdg --seed $SEED --nodes $NODES --lanes $GAMES --halt $((MINUTES * 60 + 2)) --windows "$WINDOWS"
rc=$?; t1=$(date +%s); kill $w 2> /dev/null
echo "-- generator ended with code $rc after $((t1 - t0)) s"
for x in $(echo $WINDOWS | tr ',' ' '); do
  awk -F, -v a=$((t0 + 60 * ${x%-*})) -v b=$((t0 + 60 * ${x#*-})) -v x=$x '$1>=a&&$1<b{n++;p+=$2;c+=$3;u+=$5;if($4>m)m=$4;if($6>t)t=$6}END{if(n)printf "MINUTES %s: %.0f W, %.0f MHz, card memory %d MB, card in use %.0f%%, at most %d C\n",x,p/n,c/n,m,u/n,t}' out/watts.csv
done
[ -s out/games.rdg ] || { echo "no file"; exit 1; }
echo "-- file: $(stat -c %s out/games.rdg) bytes, sha256 $(sha256sum out/games.rdg | cut -d' ' -f1)"
s=$SECONDS; timeout 60 bin/dgconvert out/games.rfp out/games.rdg 2>&1 | tee out/convert.txt; echo "-- converted (finished games only) in $((SECONDS - s)) s: $(stat -c %s out/games.rfp) bytes, sha256 $(sha256sum out/games.rfp | cut -d' ' -f1)"
n=$(sed -n 's/^\([0-9]*\) games.*/\1/p' out/convert.txt); [ $EVERY = 0 ] && EVERY=$((${n:-100} / 100)); [ $EVERY -ge 1 ] || EVERY=1
s=$SECONDS; RD_BRIDGE=data/rustduck_bridge.so timeout 110 bin/datacheck replay out/games.rdg 100 $EVERY || echo "replay check: code $? (124: out of time)"
echo "-- replay (every $EVERY-th of ${n:-?} games) took $((SECONDS - s)) s"
echo "== end after $((SECONDS - begin)) s"
