#!/bin/bash
# count.sh ENGINE "ENV" CPUS MS LINES: where the data come from, per simulation and per policy computed (Zen counters)
cd "$(dirname "${BASH_SOURCE[0]}")"; . ./env.sh; t=$(mktemp)
export MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/vnet.bin MCTS_BIGNET=$EL/bignet.mcn $(cat $T80/played-settings.txt) MCTS_CONVERT=0 MCTS_PARSTAT=1 $2
for ev in cycles:u,instructions:u,ex_no_retire.load_not_complete:u,ex_no_retire.not_complete:u,cycles:k ls_dmnd_fills_from_sys.local_l2:u,ls_dmnd_fills_from_sys.local_ccx:u,ls_dmnd_fills_from_sys.near_cache:u,ls_dmnd_fills_from_sys.far_cache:u,ls_dmnd_fills_from_sys.dram_io_all:u; do
  (echo uci; echo isready; head -$5 ../speed/positions.txt | sed "s/^position.*/&\ngo movetime $4/"; echo quit) | taskset -c $3 perf stat -x, -o $t -e $ev "$1" 2> $t.e > /dev/null
  awk -v q="$2" -F, 'NR==FNR{if(match($0,/sims: [0-9]+/)){s+=substr($0,RSTART+6,RLENGTH-6);match($0,/policies: [0-9]+/);p+=substr($0,RSTART+10,RLENGTH-10)}next} $3!=""&&$1+0>0{printf "%-45s %9.1f a sim %9.1f a policy  (%s)\n",$3,$1/s,$1/p,q}' $t.e $t
done; rm $t $t.e
