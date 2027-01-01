#!/bin/bash
# pslot.sh NAME MINUTES ROUNDS POSITIONS NET..: prices policy nets on a quiet server, first one process, then one a core; the OpenBench worker off through a trap. At most 120 minutes in all (off.log)
cd ~/agents/mcts-policy || exit 1; n=$1 m=$2 r=$3 np=$4; shift 4; exec > "$n.log" 2>&1
used=$(awk '{s += $2} END {print int(s)}' off2.log 2>/dev/null); [ $((${used:-0} + m)) -le 120 ] || { echo "over the two hours: $used used"; exit 1; }
# programs over 15% of a core that do not belong to this script (it is the leader of its session, started with setsid) nor to the OpenBench worker
others() { ps -eo sid,pcpu,cgroup,args --sort=-pcpu | awk -v me=$$ 'NR > 1 && $1 != me && $2 > 15 && $3 !~ /ob-worker/' | cut -c1-120 | head -5; }
[ "$(ps -o sid= -p $$ | tr -d ' ')" = $$ ] || { echo "start it with setsid"; exit 1; }
o=$(others); [ -z "$o" ] || { echo "BUSY: $o"; exit 1; }
t0=$(date +%s); back() { trap - EXIT; kill $(jobs -p) 2>/dev/null; sudo systemctl start ob-worker; echo "$n $(( ($(date +%s) - t0 + 59) / 60 ))" >> off2.log; echo "worker on $(date -u +%T): $(systemctl is-active ob-worker)"; }
trap back EXIT; trap "exit 1" INT TERM HUP
echo "worker off $(date -u +%T)"; sudo systemctl stop ob-worker; sleep 5
(while sleep 45; do o=$(others); [ -n "$o" ] && echo "DISTURBED $(date -u +%T): $o"; done) &
. ./env.sh; export MCTS_REUSE=0 MCTS_EARLYSTOP=0 ROUNDS=$r; C=$(nproc); names=(); for x in "$@"; do names+=("$(basename "${x%%@*}" .mcn)@$(cut -d@ -f2- <<< "$x")"); done
job() { grep ^position positions.txt | awk -v c="$1" -v n="$2" '(NR * 7) % 120 >= c * n && (NR * 7) % 120 < (c + 1) * n' | taskset -c "$1" timeout $((m * 60)) ./${E:-e9} price 30000 "$r" "${@:4}" > "$3"; }
echo "== one process"; job 0 "$np" "$n-1.txt" "$@"; venv/bin/python prices.py "$n-1.txt" -- "${names[@]}"
echo "== one process a core"; p=(); f=(); for c in $(seq 0 $((C - 1))); do job "$c" "$np" "$n-c$c.txt" "$@" & p+=($!); f+=("$n-c$c.txt"); done; wait "${p[@]}"; free -m | sed -n 2p; venv/bin/python prices.py "${f[@]}" -- "${names[@]}"
if [ -n "${GAMES:-}" ]; then echo "== games"; left=$((m * 60 - ($(date +%s) - t0) - 60)); timeout $left bash $GAMES; fi
echo "OVER $(date -u +%T)"
