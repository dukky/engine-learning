#!/bin/bash
# After card2.sh: are the server's labels the ones a CPU makes? Then the card goes to the next in line.
cd ~/agent-runs/gpu-single
until grep -q "CARD2 DONE" card2.log; do sleep 5; done
(
  flock 9
  rm -f li lo; mkfifo li lo
  LABEL_IN=li LABEL_OUT=lo timeout 200 nice -n 10 gpu-search/bin/label --net new.nnue:a+skip --lanes 5000 --nodes 300 --budget 1 --rounds 16 > check.server.log 2>&1 &
  LABEL_IN=li LABEL_OUT=lo timeout 200 nice -n 10 taskset -c 4 gpu-single-game/bin/labelcheck new.nnue:a+skip 5000 300
  wait
) 9> ~/agent-runs/gpu-search/card.lock
touch ~/agent-runs/gpu-search-speed/day2/GO_TUNE
echo "CARD3 DONE $(date -u)"
