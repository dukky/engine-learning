#!/bin/bash
# equal.sh NAME ENGINE "ENV FOR A" SIMS "ENV FOR B" SKIP PAIRS "CPUS": fixed simulations, A with ENV against B with ENV, one game on each CPU; 25 pairs a file
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."; . scale8/env.sh; cpus=($8); pin=$(IFS=';'; echo "${cpus[*]}"); G=$W/games
side() { echo "env MCTS_NET=$EL/policy.mcn MCTS_VNET=$EL/vnet.bin MCTS_BIGNET=$EL/bignet.mcn $(cat $T80/played-settings.txt) $1 $2"; }
for ((s = $6; s < $6 + $7; s += 25)); do
  [ -e "$W/STOP-${cpus[0]}" ] && exit 0
  f=$G/games-$1-$s.jsonl; [ -e "$f.done" ] && continue
  python3 tc_match.py --a "$(side "$3" "$2")" --b "$(side "$5" "${ENGB:-$2}")" --nodes $4 --openings "$OP" --skip $s --pairs 25 --concurrency ${#cpus[@]} --pin "$pin" --jsonl "$f" > "$G/$1-$s.log" 2>&1 && touch "$f.done"
  echo "$(date -u +%H:%M) $1 $s $(tail -1 "$G/$1-$s.log")"
done
