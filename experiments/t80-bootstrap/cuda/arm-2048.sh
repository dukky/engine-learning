#!/bin/bash
# commit-check: question 101, the policy net of 2048 units (coordinator: in a real gap of the card, not before the evening of 2 January 2027); 2.4 h of the card; bars 2.172 at 200,000 steps and 2.125 at the end
# One command starts it, and it depends on nothing but the HOLD file and the card's lock:
#   nohup setsid bash ~/agent-runs/mcts-policy/arm-2048.sh go > /dev/null 2>&1 < /dev/null &
# go     takes the HOLD file away and queues at card.lock through turn.sh: it runs as soon as the card is free, or behind whoever holds it
# turn   what runs in the turn (turn.sh calls it)
# To hold it back while it queues: touch ~/agent-runs/mcts-policy/HOLD-2048   (looked at again when the turn begins)
G=~/agent-runs/gpu-search; C=~/agent-runs/card-chain.log; M=~/agent-runs/mcts-policy; R=$M/run0101/t80-bootstrap
SHA=650dcb30940e46f9c6535d05bd47d1ecd27d2eec6a11bf88da9709f983924bca
say() { echo "$(date -u +%FT%TZ) policy-2048: $*" | tee -a $C; }
case ${1:-} in
turn)
  [ -e $M/HOLD-2048 ] && { say "held back (HOLD-2048)"; exit 3; }
  cd $R || exit 1; [ "$(sha256sum < cuda/rows-0101.sh | cut -c1-64)" = $SHA ] || { say "the script is not the reviewed one"; exit 4; }
  for i in 1 2 3 4 5; do
    bash cuda/rows-0101.sh full 2048 | tee $M/last-2048.out; l=$(tail -1 $M/last-2048.out)
    case $l in *"ROWS STOPPED: only "*" MB of memory available"*) say "$l; again in 3 minutes ($i of 5)"; sleep 180;; *) break;; esac
  done
  case $l in *"ROWS FULL "*) exit 0;; *) exit 1;; esac;;
go)
  exec 7> $M/arm-2048.lock; flock -n 7 || { echo "it is queued or running already"; exit 1; }
  rm -f ~/agent-runs/mcts-policy/HOLD-2048; say "queues at card.lock"
  $G/turn.sh policy-2048 now bash $M/arm-2048.sh turn 7>&- > $M/arm-2048.turn.out 2>&1; c=$?
  say "ended, code $c: $(grep ROWS $M/arm-2048.turn.out | tail -1 | cut -c1-250)";;
*) echo "usage: arm-2048.sh go"; exit 2;;
esac
