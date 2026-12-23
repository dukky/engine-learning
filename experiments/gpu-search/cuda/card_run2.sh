#!/bin/bash
# At most 5 minutes of GPU time: the final search at widths 256 and 1024, by lane count, while games run.
# Identity with the CPU is checked first on 256 positions (dumps bin/desk/ref*-final.txt from search --show).
cd "$(dirname "$0")/.."
F=1574911
for w in 256 1024; do
  timeout 30 bin/search_cuda$w --net bin/nets/w$w.bin --n 256 --nodes 1000 --seed 9 --lanes 256 --features $F --show > bin/check.txt 2>&1
  same=$(grep "^  " bin/check.txt | paste -d"|" - bin/desk/ref$w-final.txt | awk -F"|" '$1 == $2' | wc -l)
  echo "check w=$w: $same of 256 identical"
  [ "$same" = 256 ] || { echo "STOP: results differ"; exit 1; }
done
for cfg in "256 4096" "256 8192" "256 16384" "1024 4096" "1024 8192"; do
  set -- $cfg
  : > bin/watts.txt
  nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits -l 1 > bin/watts.txt 2>/dev/null & smi=$!
  out=$(timeout 60 bin/search_cuda$1 --net bin/nets/w$1.bin --features $F --nodes 1000 --starts bin/desk/starts.bin \
    --n $(($2 * 2)) --lanes $2 --seconds 30 2>&1); rc=$?
  kill $smi 2>/dev/null
  watts=$(tail -n +8 bin/watts.txt | awk '{s+=$1; n++} END {if (n) printf "%.0f", s/n; else print "-"}')
  echo "time w=$1 lanes=$2: $(echo "$out" | grep RESULT || echo "FAILED rc=$rc $(echo "$out" | tail -2)") watts=$watts"
done
echo FINISHED
