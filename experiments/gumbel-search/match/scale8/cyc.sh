#!/bin/bash
# cyc.sh ROUNDS NODES LINES CPU "ENV BIN" ...: user cycles of the same one-thread searches (fixed nodes), in turn; the first is 1. PERF: the perf to use; EL: checkout with the nets
set -u; rounds=$1 nodes=$2 lines=$3 cpu=$4; shift 4; d=$(cd "$(dirname "$0")" && pwd); P=${PERF:-perf}; t=$(mktemp)
export MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/own-K186.bin MCTS_THREADS=1 $(cat $EL/experiments/t80-bootstrap/played-settings.txt)
for r in $(seq $rounds); do for x in "$@"; do
  c=$( (echo uci; echo isready; head -$lines $d/../speed/positions.txt | sed "s/^position.*/&\ngo nodes $nodes/"; echo quit) | taskset -c $cpu env ${x% *} $P stat -x, -e cycles:u,ex_no_retire.load_not_complete:u "${x##* }" 2>&1 > /dev/null | grep -E '^[0-9]+,' | cut -d, -f1 | tr '\n' ' ')
  echo "$x|$c" >> $t
done; done
awk -F'|' '{split($2,z," ");n[$1]++;c[$1,n[$1]]=z[1];l[$1]+=z[2];if(!($1 in o)){o[$1]=++m;k[m]=$1}}END{for(i=1;i<=m;i++){x=k[i];s=0;s2=0;for(j=1;j<=n[x];j++){q=c[x,j]/c[k[1],j];s+=q;s2+=q*q}a=s/n[x];printf "%-60s %.3f +- %.3f  waiting for loads %.2f\n",x,a,sqrt((s2/n[x]-a*a)/(n[x]>1?n[x]-1:1)),l[x]/l[k[1]]}}' $t; rm $t
