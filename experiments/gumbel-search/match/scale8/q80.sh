#!/bin/bash
# question 80: the two searches' lengths, then the profiles of 1 and 8 threads
cd "$(dirname "${BASH_SOURCE[0]}")"; . ./env.sh; O=$W/q80; mkdir -p $O
export MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/vnet.bin MCTS_BIGNET=$EL/bignet.mcn $(cat $T80/played-settings.txt)
e=$EL/mcts
GAMES=40 python3 split.py $O/short.json 2 250 one=$e:1:1 null=$e:1:1 copies=$e:1:8 t2=$e:2:1 t4=$e:4:1 t6=$e:6:1 t8=$e:8:1; python3 show.py $O/short.json
GAMES=12 python3 split.py $O/long.json 1 4000 one=$e:1:1 copies=$e:1:8 t2=$e:2:1 t4=$e:4:1 t8=$e:8:1; python3 show.py $O/long.json
