#!/bin/bash
# commit-check: up to 9 hours of card time once ~/agent-runs/gpu-search/NETGO exists, never before: 17 known net pairs
# at 1,000 and 5,000 nodes, to see whether the card can screen nets instead of OpenBench. README, "Net against net".
#
#   arm:   cd ~/agent-runs/gpu-search && nohup setsid cuda/netmatch.sh > netmatch/run.log 2>&1 < /dev/null &
#   go:    touch ~/agent-runs/gpu-search/NETGO        stop at any time: touch ~/agent-runs/gpu-search/NETSTOP
# Results: ~/agent-runs/gpu-search/netmatch.log, one line a finished pair. A second start leaves out finished pairs.
# Ends by itself at 12:00 UTC (first argument: another end, as a date). It waits without touching the card, takes the
# card's two locks only after NETGO, compiles nothing, changes no setting, and signals only its own match program.
cd "$(dirname "$0")/.." || exit 1
D=$PWD; export PATH=$PATH:/usr/lib/wsl/lib
END=$(date -u -d "${1:-2026-12-24 12:00}" +%s) || exit 1
say() { echo "$(date -u +%FT%TZ) $*"; }
over() { [ -e "$D/NETSTOP" ] && { say "NETSTOP found"; return 0; }; [ "$(date +%s)" -ge "$END" ] && { say "end of the time window"; return 0; }; return 1; }
exec 7> netmatch/armed.lock; flock -n 7 || { say "already armed"; exit 1; }
say "armed; waiting for NETGO until $(date -u -d @$END +%FT%H:%M)"
until [ -e NETGO ]; do over && exit 0; sleep 10; done
say "NETGO found"
until exec 8> "$HOME/agent-runs/nets-gpu.lock" && flock -w 10 8; do over && exit 0; done
until exec 9> card.lock && flock -w 10 9; do over && exit 0; done
limit=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | cut -d. -f1)
[ "${limit:-999}" -le 150 ] || { say "power limit is ${limit:-unknown} W, not 150: not starting"; exit 1; }

# Runs a command in the background and watches it: 0 done, 1 failed or too slow, 2 stop everything.
watched() { # seconds allowed, output file, command...
  local until=$(($(date +%s) + $1)) out=$2; shift 2
  nice -n 19 taskset -c 0 "$@" > "$out" 2>&1 7>&- 8>&- 9>&- &
  local pid=$! why=""
  while kill -0 $pid 2> /dev/null; do
    local rss; rss=$(ps -o rss= -p $pid 2> /dev/null | tr -dc 0-9)
    if [ -e "$D/NETSTOP" ] || [ "$(date +%s)" -ge "$END" ]; then why=stop
    elif [ "$(date +%s)" -ge $until ]; then why=slow
    elif [ "${rss:-0}" -gt 6000000 ]; then why=memory; fi
    [ -n "$why" ] && { kill $pid; sleep 3; kill -0 $pid 2> /dev/null && kill -9 $pid; wait $pid 2> /dev/null; say "ended $1: $why" >&2; [ $why = stop ] && return 2; return 1; }
    sleep 3
  done
  wait $pid
}
file_of() { awk -v n="$1" '$1 == n {f = $3; if (f !~ /^\//) f = ENVIRON["HOME"] "/" f; print f ":" $2}' cuda/nets.txt; }

# The files must still be the ones that were checked, and every net must again give the CPU's searches on the card.
: > netmatch/usable.txt
while read -r sum name layout file; do
  over && exit 0
  [ "$(sha256sum "$file" 2> /dev/null | cut -d' ' -f1)" = "$sum" ] || { say "$name: file missing or changed, left out"; continue; }
  good=1
  for part in "$name.ref 300" "$name-long.ref 200"; do
    set -- $part
    watched 120 netmatch/out.txt bin/rdnet --net "$(file_of $name)" --ref netmatch/$1 --lanes $2 --budget 2; [ $? = 2 ] && exit 0
    grep -q "^IDENTICAL $2 of $2 " netmatch/out.txt || good=0
  done
  [ $good = 1 ] && echo "$name" >> netmatch/usable.txt || say "$name: NOT EXACT on the card, left out"
done < netmatch/hashes.txt
say "$(wc -l < netmatch/usable.txt) of $(wc -l < netmatch/hashes.txt) nets give the CPU's searches"

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
SEATS=$(((${free:-0} - 700) * 1000 / 440)); SEATS=$((SEATS > 20000 ? 20000 : SEATS / 100 * 100))
[ $SEATS -ge 4000 ] || { say "only ${free:-0} MB free on the card: not starting"; exit 1; }
say "$SEATS games at once"
play() { # A B nodes pairs first-opening passes seconds
  over && exit 0
  grep -q " $1 v $2 nodes $3: MATCH" netmatch.log 2> /dev/null && return
  for n in $1 $2; do grep -qx "$n" netmatch/usable.txt || { say "$1 v $2 nodes $3: left out, $n is not usable" | tee -a netmatch.log; return; }; done
  local try rc
  for try in 1 2; do
    watched $7 netmatch/out.txt bin/rdnet --net "$(file_of $1)" --net-b "$(file_of $2)" --starts bin/desk/starts32k.bin --lanes $SEATS --games $4 \
      --skip $5 --budget $6 --a "nodes=$3 keep=7" --b "nodes=$3 keep=7"
    rc=$?; [ $rc = 2 ] && exit 0
    if grep -q '^MATCH' netmatch/out.txt; then echo "$(date -u +%FT%TZ) $1 v $2 nodes $3: $(grep '^MATCH' netmatch/out.txt)" >> netmatch.log; return; fi
  done
  say "$1 v $2 nodes $3: FAILED twice ($(tail -1 netmatch/out.txt | cut -c1-120))" | tee -a netmatch.log
}
for round in "1000 10000 0 2 1500" "5000 5000 20000 2 2700"; do
  set -- $round
  while read -r a b kind rest <&3; do
    n=$2; [ "$kind" = null ] && n=1000  # the control needs few games: every opening must be exactly level
    play $a $b $1 $n $3 $4 $5
  done 3< <(grep -v '^#' cuda/pairs.txt)
done
say "all pairs done"
