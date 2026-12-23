#!/bin/bash
# Speed of the prototype's final search with Rustduck's shipped net, by lane count and node budget (30 s each).
cd "$(dirname "$0")/.."
for cfg in "1024 1000" "4096 1000" "8192 1000" "12288 1000" "8192 5000" "12288 5000" "12288 1000"; do
  set -- $cfg
  nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits -l 1 > bin/watts.txt 2>/dev/null & smi=$!
  out=$(timeout 200 bin/search_cudard --net bin/rustduck.nnue --features 1574911 --nodes $2 --starts bin/desk/starts.bin \
    --n $(($1 * 2)) --lanes $1 --seconds 30 2>&1); rc=$?
  kill $smi 2>/dev/null
  watts=$(tail -n +8 bin/watts.txt | awk '{s+=$1; n++} END {if (n) printf "%.0f", s/n; else print "-"}')
  echo "time rd lanes=$1 nodes=$2: $(echo "$out" | grep RESULT || echo "FAILED rc=$rc $(echo "$out" | tail -2)") watts=$watts"
done
echo FINISHED
