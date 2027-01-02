#!/bin/bash
# speed of the new tree ($TIP) against the one before (605c841) with 8 and 4 threads, two builds of each in turns. Order on this machine: net-pairs, tree agent, this.
TIP=9ac6191
if [ "$1" != go ]; then
  q=0; n=0; while [ $q -lt 16 ]; do n=$((n + 1)); [ $n -gt 2880 ] && { echo "gave up waiting"; echo "over"; exit 1; }
    if pgrep -f "^(/bin/)?bash (.*/)?(go|wrap|queue|long|run)\.sh" > /dev/null || pgrep -f "nnue-traine[r]" > /dev/null; then q=0; else q=$((q + 1)); fi; sleep 15; done
  cp speed8.sh mem2.sh; exec bash mem2.sh go   # (a name that the tree agent's script waits for)
fi
echo "free: $(date -u)"; was=$(systemctl is-active ob-worker)
trap 'sudo systemctl start ob-worker; echo "worker: $(systemctl is-active ob-worker)"; date -u; echo over' EXIT; trap 'exit 1' TERM INT HUP
sudo systemctl stop ob-worker; sleep 5; echo "worker was $was"; uptime
export PATH=$HOME/.cargo/bin:$PATH EL=$HOME/scale0101/new W=$HOME/scale0101 VAR=$HOME/scale0101/var2
git -C $EL fetch -q
V=$EL/experiments/gumbel-search/match/scale8/variant.sh; for b in "605c841 o1" "$TIP n1" "605c841 o2" "$TIP n2"; do bash $V $b 0-7 2> /dev/null; done; echo "built $(date -u +%H:%M)"
export MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/vnet.bin $(cat $EL/experiments/t80-bootstrap/played-settings.txt); B=$W/bin
python3 speed3.py 8 500000 24 780 o1=$B/o1 n1=$B/n1 o2=$B/o2 n2=$B/n2; date -u
python3 speed3.py 4 250000 24 480 o1=$B/o1 n1=$B/n1 o2=$B/o2 n2=$B/n2; date -u
( cd $VAR; git checkout -q --detach $TIP; cd experiments/gumbel-search; export RUSTC_BOOTSTRAP=1 RUSTFLAGS=-Zsanitizer=thread CARGO_TARGET_DIR=$HOME/mem0102/ts; cargo test -Zbuild-std --release --features race-check --target x86_64-unknown-linux-gnu --lib --no-run > ~/mem0102/race-build.txt 2>&1
  R=$(grep -oE "\(.*gumbel_search-[0-9a-f]+\)" ~/mem0102/race-build.txt | tr -d "()"); timeout 420 setarch -R $R fast::team --test-threads 4 > ~/mem0102/race.txt 2>&1; echo "race exit $?: $(grep -c 'WARNING: Thr' ~/mem0102/race.txt) warnings; $(grep 'test result' ~/mem0102/race.txt)" ); date -u
