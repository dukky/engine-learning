#!/bin/bash
# After card1.sh: the games with ten times the labels, made by the card. The lock is held for the whole run.
cd ~/agent-runs/gpu-single
export PATH=$PATH:/usr/lib/wsl/lib
until grep -q "CARD1 DONE" card1.log; do sleep 10; done
while pgrep -x amatch > /dev/null; do sleep 10; done
exec 9> ~/agent-runs/gpu-search/card.lock
flock 9
echo "START $(date -u)"
rm -f li lo; mkfifo li lo
run() { # name, server lanes, gmatch arguments
  LABEL_IN=li LABEL_OUT=lo nice -n 10 gpu-search/bin/label --net new.nnue:a+skip --lanes $2 --nodes 300 --budget 1 --rounds 16 > $1.server.log 2>&1 &
  s=$!
  LABEL_IN=li LABEL_OUT=lo timeout 10000 nice -n 10 taskset -c 4,5 gpu-single-game/bin/gmatch new.nnue:a+skip book.epd threads=2 $3 > $1.log 2>&1 &
  m=$!
  while kill -0 $m 2>/dev/null; do sleep 5; kill -0 $s 2>/dev/null || { sleep 3; kill $m 2>/dev/null && echo "$1: label server ended early: $(tail -n1 $1.server.log)"; }; done
  wait $m; echo "$1 exit $?: $(tail -n1 $1.log)"
  kill $s 2>/dev/null; wait $s 2>/dev/null
}
run smoke 4096 "pairs=4 samples=3000 skip=8000"
run e 20000 "pairs=200 samples=3000 label=300 keep=9000 skip=10000"
echo "CARD2 DONE $(date -u)"
