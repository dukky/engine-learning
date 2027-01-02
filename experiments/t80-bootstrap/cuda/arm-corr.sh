#!/bin/bash
# commit-check: question 105, two correction nets, one turn of at most 20 minutes behind the net-pairs arm (coordinator, 1 January; reviewed)
# waits for the labels, pins, checks, then queues at the card's lock through turn.sh. To hold it back: touch ~/agent-runs/mcts-policy/HOLD-CORR
M=~/agent-runs/mcts-policy; F=$M/corr0101; cd $M || exit 1; say() { echo "$(date -u +%FT%TZ) corr: $*"; }
until grep -q "RELABEL A OVER" relabel-a.log; do sleep 10; done; grep -q "40 pieces" relabel-a.log || { say "STOPPED: labels"; exit 1; }
mkdir -p $F; cp src/experiments/t80-bootstrap/cuda/{corr-0101.sh,corr-pin.sh,corr-test.sh,pack8.py} $F/; cd $F; bash corr-pin.sh || exit 1
bash corr-test.sh > test.out 2>&1; tail -1 test.out | grep -q "ALL RIGHT" || { say "STOPPED: tests"; exit 1; }; say "tests right"
DRY=1 bash corr-0101.sh | tail -3
python3 - <<'P'
import os,random,time
for f in ("K186n.bin","K186n-b.bin"):
    p="/mnt/e/mcts-policy-0101/corr/"+f; n=os.path.getsize(p); d=os.open(p,os.O_RDONLY); os.posix_fadvise(d,0,0,os.POSIX_FADV_DONTNEED); t=time.time()
    for _ in range(100): os.pread(d,1<<21,random.randrange(n>>21)<<21)
    print(f, "%.0f MB/s in random pieces of 2 MB"%(210/(time.time()-t)))
P
[ "$1" = check ] && { say "checked, not queued"; exit 0; }
say "queues at card.lock"; ~/agent-runs/gpu-search/turn.sh corr-nets now bash -c "[ -e $M/HOLD-CORR ] && { echo 'held back (HOLD-CORR)'; exit 3; }; exec bash $F/corr-0101.sh" > $M/corr-turn.out 2>&1
say "turn over, code $?: $(tail -1 $M/corr-turn.out)"; say ARM_END
