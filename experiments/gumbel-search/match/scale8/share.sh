#!/bin/bash
# question 95: how 8 threads share the work, by positions on the clock. share.sh FROM COUNT DB ARMS...   (ARM names below; EL: the checkout with the nets)
cd "$(dirname "${BASH_SOURCE[0]}")"; . ./env.sh; N=$W/bin/${NEW:-n2}; B=$W/bin/${OLD:-base2}
export OURS=$N RD MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/vnet.bin MCTS_BIGNET=$EL/bignet.mcn $(cat $T80/played-settings.txt); T=${T:-8}
from=$1; count=$2; db=$3; shift 3; P=$W/pos/part-$from-$count.txt; tail -n +$((from + 1)) $W/pos/pos6k.txt | head -$count > $P; A=()
for a in "$@"; do case $a in
  now) s="250ms@$T";; again) s="250ms@$T";; half) s="125ms@$T";; double) s="500ms@$T";; old) s="250ms@$T#$B";;
  b8) s="250ms@$T:MCTS_TBATCH=8";; b32) s="250ms@$T:MCTS_TBATCH=32";; b64) s="250ms@$T:MCTS_TBATCH=64,MCTS_TBATCHAT=512";;
  at64) s="250ms@$T:MCTS_TBATCHAT=64";; at512) s="250ms@$T:MCTS_TBATCHAT=512";; x2) s="250ms@$T:MCTS_TSPREAD=0.2";; x5) s="250ms@$T:MCTS_TSPREAD=0.5";;
  *) echo "no arm $a"; exit 64;; esac; A+=("$a=$s"); done
python3 settle.py run $P $W/pos/$db "${A[@]}"; python3 settle.py judge $P $W/pos/$db 1000000; python3 settle.py show $P $W/pos/$db now
