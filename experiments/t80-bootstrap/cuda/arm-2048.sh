#!/bin/bash
# commit-check: question 101, the policy net of 2048 units (coordinator, 1 January: straight after both arms of pairs-files, before the Leela games); 2.4 h of the card; bars 2.172 at 200,000 steps and 2.125 at the end
# arm-2048.sh         waits until every arm of pairs-files has had its turn on the card, then queues at card.lock through turn.sh
# arm-2048.sh turn    what runs in the turn
# To hold it back: touch ~/agent-runs/mcts-policy/HOLD-2048 (looked at before the queue and again in the turn).
G=~/agent-runs/gpu-search; C=~/agent-runs/card-chain.log; M=~/agent-runs/mcts-policy; R=$M/run0101/t80-bootstrap; H=$G/card-history.txt
SHA=650dcb30940e46f9c6535d05bd47d1ecd27d2eec6a11bf88da9709f983924bca
say() { echo "$(date -u +%FT%TZ) policy-2048: $*" | tee -a $C; }
if [ "$1" = turn ]; then
  [ -e $M/HOLD-2048 ] && { say "held back (HOLD-2048)"; exit 3; }
  cd $R || exit 1; [ "$(sha256sum < cuda/rows-0101.sh | cut -c1-64)" = $SHA ] || { say "the script is not the reviewed one"; exit 4; }
  for i in 1 2 3 4 5; do
    bash cuda/rows-0101.sh full 2048 | tee $M/last-2048.out; l=$(tail -1 $M/last-2048.out)
    case $l in *"ROWS STOPPED: only "*" MB of memory available"*) say "$l; again in 3 minutes ($i of 5)"; sleep 180;; *) break;; esac
  done
  case $l in *"ROWS FULL "*) exit 0;; *) exit 1;; esac
fi
exec 7> $M/arm-2048.lock; flock -n 7 || { echo "armed already"; exit 1; }
from=$(wc -l < $H); say "armed; waits for the arms of pairs-files: $(cut -d' ' -f1 ~/agent-runs/pairs-files/arms.txt | tr '\n' ' ')"
# every arm named in a HELD line written since: then we queue behind the last of them while it runs, so that nobody slips in
all() { local a; for a in $(cut -d' ' -f1 ~/agent-runs/pairs-files/arms.txt); do tail -n +$((from + 1)) $H | grep " HELD by pairs-files" | grep -qw -- "$a" || return 1; done; }
until all; do sleep 10; done
[ -e $M/HOLD-2048 ] && { say "held back (HOLD-2048); arm again when it is free"; exit 3; }
say "queues at card.lock"; $G/turn.sh policy-2048 now bash $M/arm-2048.sh turn 7>&- > $M/arm-2048.turn.out 2>&1; c=$?
say "ended, code $c: $(grep ROWS $M/arm-2048.turn.out | tail -1 | cut -c1-250)"
