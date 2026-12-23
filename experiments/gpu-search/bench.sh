#!/bin/sh
# Measurements, CPU and GPU never at the same time. Run ./build.sh and ./build_rustduck.sh first.
# usage: bench.sh matrix|lanes|sustain|ceiling|full [log]
cd "$(dirname "$0")"; what=${1:?matrix|lanes|sustain|ceiling|full}; LOG=${2:-bin/$what.log}
say() { echo "$*" | tee -a "$LOG"; }
load() { say "# $(date -u +%H:%M:%S) load $(sysctl -n vm.loadavg)"; }
# Other processes above half a core (the window server aside): runs wait for none, and are marked if one appears.
others() { ps -Ao pcpu,comm | awk '$1>50 && !/WindowServer|search_w|netbench/' | wc -l | tr -d ' '; }
quiet() { q=0; i=0; while [ $q -lt 2 ] && [ $i -lt 30 ]; do if [ $(others) = 0 ]; then q=$((q+1)); else q=0; fi; i=$((i+1)); sleep 2; done; }
# one run; prints its result line
one() { w=$1; nodes=$2; n=$3; side=$4; shift 4
  case $side in
    cpu) a="--cpu 2";; coop) a="--gpu --target 12";; split) a="--gpu --split --eval-k 32 --target 10";; full) a="--cpu 2 --rustduck-full";;
  esac
  quiet
  line=$(./bin/search_w$w --n $n --nodes $nodes --seed 21 $a "$@" | grep -E '^(cpu|gpu|rustduck)')
  mark=""; [ $(others) = 0 ] || mark=" OTHER-LOAD"
  say "w=$w nodes=$nodes $side $* $line$mark"
}
case $what in
matrix)  # A B C A B C at every width and node budget
  for nodes in 1000 5000; do
    n=65536; [ $nodes = 5000 ] && n=16384
    for w in 0 128 512 1024; do
      load
      for r in 1 2; do
        for side in cpu coop split; do
          [ $side = split ] && [ $w = 0 ] && continue
          lanes=4096; [ $w = 0 ] && lanes=16384
          # batched mode wants far more lanes (16384 at 1024 wide, for memory)
          if [ $side = split ]; then lanes=32768; [ $w = 1024 ] && lanes=16384; fi
          if [ $side = cpu ]; then one $w $nodes $n cpu; else one $w $nodes $n $side --lanes $lanes; fi
        done
      done
    done
  done;;
lanes)
  load
  for r in 1 2; do for lanes in 1024 2048 4096 8192 16384; do
    one 0 1000 65536 coop --lanes $lanes
    one 512 1000 65536 coop --lanes $lanes
    one 512 1000 65536 split --lanes $lanes
  done; one 512 1000 65536 split --lanes 32768; done;;
sustain)  # usage: bench.sh sustain [log]; SIDE, W and SECS from the environment
  end=$(($(date +%s) + ${SECS:-360})); start=$(date +%s); load
  while [ $(date +%s) -lt $end ]; do
    extra=""; [ ${SIDE:-cpu} != cpu ] && extra="--lanes ${LANES:-4096}"
    say "t=$(($(date +%s) - start)) $(one ${W:-512} 1000 65536 ${SIDE:-cpu} $extra)"
  done
  load;;
ceiling)  # net-only rates
  load
  for r in 1 2; do
    for w in 128 512 1024 1536; do
      for side in --cpu --gpu; do quiet; ./bin/netbench_w$w --seconds 3 $side | tee -a "$LOG"; done
    done
    quiet; ./bin/netbench_w1536 --seconds 3 --bridge bin/librustduck_bridge.dylib | tee -a "$LOG"
  done
  for w in 128 512 1024; do for l in 16384 32768; do
    [ $w$l = 102432768 ] && continue
    quiet; ./bin/netbench_w$w --seconds 3 --gpu --lanes $l | tee -a "$LOG"
  done; done;;
full)  # Rustduck's own search on 2 cores
  for r in 1 2; do load; one 0 1000 8192 full; one 0 5000 2048 full; done;;
esac
