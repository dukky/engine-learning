#!/bin/bash
# memory over whole games, before (3f1497b) and after (the tip) the change of 2 January; speed of both; race detector.
# Waits until the net-pairs queue and every trainer have been gone for three minutes. The worker is stopped once; only from then on is it started again at the end, whatever happens.
q=0; while [ $q -lt 12 ]; do if pgrep -f "^(/bin/)?bash (.*/)?(go|wrap|queue)\.sh" > /dev/null || pgrep -f "nnue-traine[r]" > /dev/null; then q=0; else q=$((q + 1)); fi; sleep 15; done
echo "free: $(date -u)"; end=$(( $(date +%s) + 6000 ))
trap 'sudo systemctl start ob-worker; echo "worker: $(systemctl is-active ob-worker)"; date -u' EXIT; trap 'exit 1' TERM INT HUP
sudo systemctl stop ob-worker; sleep 5; uptime
export PATH=$HOME/.cargo/bin:$PATH EL=$HOME/scale0101/new W=$HOME/scale0101 VAR=$HOME/scale0101/var2; cd ~/mem0102
git -C $EL fetch -q; git -C $EL checkout -q 459cbcb9e7d95c506a1a9f474b0eb2a170fdd544 && git -C $EL log -1 --oneline; N=https://raw.githubusercontent.com/dukky/engine-learning/nets-own
curl -sSfL -o $EL/vnet.bin $N/own-K186n.bin; echo "78a0406d8b59bc136eb6a3d3e03d32df09684e550b26c8acd25c0844a1965511  $EL/vnet.bin
ac3cc4b982a00d286c135a70d4ffc96976a2df48023c2d5546af418ab9b1fce6  $EL/policy.mcn" | sha256sum -c --quiet || exit 1
V=$EL/experiments/gumbel-search/match/scale8/variant.sh
bash $V 3f1497b mem1 0-7 2> /dev/null; cp $W/bin/mem1 new; bash $V 459cbcb9e7d95c506a1a9f474b0eb2a170fdd544 mem2 0-7 2> /dev/null; cp $W/bin/mem2 lim; cp $W/bin/base2 old; echo "built $(date -u +%H:%M)"
( cd $VAR/experiments/gumbel-search; export RUSTC_BOOTSTRAP=1 RUSTFLAGS=-Zsanitizer=thread CARGO_TARGET_DIR=$HOME/mem0102/ts; cargo test -Zbuild-std --release --features race-check --target x86_64-unknown-linux-gnu --lib --no-run > ~/mem0102/race-build.txt 2>&1
  B=$(grep -oE "\(.*gumbel_search-[0-9a-f]+\)" ~/mem0102/race-build.txt | tr -d "()"); timeout 600 setarch -R $B fast::team fast::gang --test-threads 1 > ~/mem0102/race.txt 2>&1; echo "race exit $?: $(grep -c 'WARNING: Thr' ~/mem0102/race.txt) warnings; $(grep 'test result' ~/mem0102/race.txt)" )
export MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/vnet.bin $(cat $EL/experiments/t80-bootstrap/played-settings.txt)
for t in "1 20000 1" "4 100000 2" "8 200000 2"; do set -- $t; echo "speed $1 threads, new over old time:"; python3 speed2.py ./new ./lim $2 0 $3 $1; done; echo "speed $(date -u +%H:%M)"
run() { [ $(date +%s) -lt $end ] && MCTS_THREADS=$1 python3 replay.py out-$5-$1-${2%%+*}-$3.jsonl $2 games100.json $3 $4 ./$5 > log-$5-$1-${2%%+*}-$3.txt 2>&1; }
for e in new lim old; do for k in 0 2; do run 4 120+1 $k 1 $e & run 4 120+1 $((k + 1)) 1 $e & wait; done; echo "$e 4 120 $(date -u +%H:%M)"; done
for tc in 10+0.1 60+0.6 120+1; do run 8 $tc 0 3 new; echo "8 $tc $(date -u +%H:%M)"; done
for tc in 10+0.1 60+0.6; do for k in 0 2; do run 4 $tc $k 1 new & run 4 $tc $((k + 1)) 1 new & wait; done; echo "4 $tc $(date -u +%H:%M)"; done
for tc in 120+1 60+0.6 10+0.1; do for k in 0 1 2 3 4 5; do run 1 $tc $k 1 new & done; wait; echo "1 $tc $(date -u +%H:%M)"; done
run 8 120+1 0 2 lim; echo "lim 8 $(date -u +%H:%M)"
echo MEM2 DONE
