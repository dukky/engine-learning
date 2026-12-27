# sp PROGRAM NODES EVAL GAMES SECONDS WARM PLAYER ARGS...: one speed line, SECONDS counted after WARM; whole games gone on with from random plies
sp() { local b=$1 n=$2 e=$3 l=$4 s=$5 w=$6 p=$7 k x; shift 7
  nvidia-smi --query-gpu=power.draw,clocks.sm --format=csv,noheader,nounits -l 1 > watts.txt 2>/dev/null & k=$!
  timeout $((s + w + 50)) nice -n 5 taskset -c 8,9 $b --net $N --starts $HOME/agent-runs/gpu-net-cheaper/ref/starts.bin --resume $HOME/agent-runs/gpu-search-speed/q-small5000.games --lanes $l --warm $w --seconds $((s + w)) "$@" --a "$p eval=$e nodes=$n" > run.log 2>&1
  kill $k; wait $k 2>/dev/null
  x=$(sed -n 's/^RESULT.*mnps=\([0-9.]*\) plies_s=\([0-9.]*\).*evals_node=\([0-9.]*\) .*overflows=\([0-9]*\).*/\1 M nodes\/s, \2 plies a second, \3 evals a node, \4 overflows/p' run.log)
  echo "$(basename $b) $(sed -n "s/^SPLIT net \([0-9]*\), moves \([0-9]*\), walkers \([0-9]*\).*/\1:\2:\3/p" run.log) nodes=$n eval=$e games=$l : ${x:-FAILED $(tail -2 run.log)}; $(awk -F, -v w=$w 'NR > w {a += $1; b += $2; n++} END {if (n) printf "%.0f W %.0f MHz", a / n, b / n}' watts.txt)" | tee -a speeds.txt; }
