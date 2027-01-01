#!/bin/bash
# commit-check: two correction nets for the Monte Carlo engine in one turn of at most 20 minutes of the card, about 11 expected; the last one (own-K186n, 4 minutes) gave +17 [+9, +25] on the clock; alternative is an idle card between two long jobs
# Questions 105, rules in ../vnet-RULES.md ("D and W"). Through turn.sh:  turn.sh corr-nets now bash corr-0101.sh
#   D  own-K186n with a second stage on twice the positions (own32.bin and own32b.bin), 512 columns, from own-B-long-quiet
#   W  own-K186n twice as wide (1024 columns), from own-A-quiet
# DRY=1: everything but the trainings. A finished net is not trained again, so the same command goes on after a stop. Nothing outlives this script.
# The last line: "CORR OVER: .." or "CORR STOPPED: ..".
set -uo pipefail; exec 2>&1
here=$(cd "$(dirname "$0")" && pwd); B=${CORR_BIG:-/mnt/e/mcts-policy-0101/corr}; O=$B/out;  # (all labels on E: the trainer reads 2 MB pieces in random order, 10 MB/s from the hard disk D, 85 to 100 from E)
 mkdir -p "$O" || exit 1
P=${CORR_LABELS:-$B}; I=${CORR_INIT:-/mnt/d/mcts-nets/own-out}; T=${CORR_TRAINER:-$HOME/agent-runs/ne-kbband/bin/nnue-trainer-cuda}
CARD=${CORR_CARD:-$HOME/agent-runs/gpu-search/card.lock}; LIMIT=${CORR_LIMIT:-1200}; began=$SECONDS; export NNUE_CUDA_HEAD_CH=1024
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$O/corr.log"; }
end() { say "CORR STOPPED: $*"; exit 1; }
exec 8> "$O/lock"; flock -n 8 || { echo "CORR STOPPED: another run holds the lock"; exit 1; }
[ "${DRY:-0}" = 1 ] || ! flock -n "$CARD" true || end "nobody holds the card's lock (start it through turn.sh)"
sha256sum --quiet -c "$here/corr-0101.sha256" || end "a pinned file is not the one that was reviewed"
size() { stat -L -c %s "$1" 2>/dev/null || echo 0; }
[ "$(size "$P/K186n.bin")" = "${CORR_N1:-6737437760}" ] && [ "$(size "$B/K186n-b.bin")" = "${CORR_N2:-6708079936}" ] && [ "$(size "$P/K186n-val.bin")" = "${CORR_NV:-6400000}" ] || end "a label file is missing or has another size"
[ "$(df --output=avail -m / | tail -1)" -ge 25000 ] && [ "$(df --output=avail -m "$O" | tail -1)" -ge 20000 ] || end "disk below the floor"
ram=$(awk '/MemAvailable/ {print int($2 / 1000)}' /proc/meminfo); [ "$ram" -ge "${CORR_RAM:-2500}" ] || end "only $ram MB of memory available, 2,500 asked"
n1=$(($(size "$P/K186n.bin") / 32)); n2=$(($(size "$B/K186n-b.bin") / 32))
# stage NAME HIDDEN INIT OUT arguments..: 0 if it ended with a held-out loss that is not out of range (own-K186n: 0.0446; a check for a broken net, not a choice)
stage() {
  local name=$1 h=$2 from=$3 net=$4 left q; shift 4; left=$((LIMIT - (SECONDS - began)))
  [ -s "$from" ] || end "$name: $from is missing"
  say "$name: $(basename "$net") from $(basename "$from"), $h columns: $*"; [ "${DRY:-0}" = 1 ] && return 0
  [ $left -gt 60 ] || end "$name: no time left in this turn"
  # (timeout dies with this script and the trainer with timeout, also after kill -9)
  setpriv --pdeathsig KILL timeout -k 15 $left setpriv --pdeathsig KILL nice -n 19 taskset -c "${CORR_CPUS:-4-7}" "$T" train --val "$P/K186n-val.bin" --out "${net%.bin}.part.bin" --init "$from" --hidden "$h" --buckets 8 --king-buckets kb16m-s4 \
    --factorise --head pairwise --batch 16384 --threads 2 --lambda 0 --half --seed 1 --shuffle-buffer 16777216 --loader-threads 0 --checkpoint /dev/null "$@" > "${net%.bin}.log" 2>&1 8>&- || end "$name: code $? after $((SECONDS - began)) s: $(tail -1 "${net%.bin}.log" | cut -c1-200)"
  q=$(grep '^epoch' "${net%.bin}.log" | tail -1 | grep -oE 'quantized [0-9.]+' | cut -d' ' -f2); say "$name: $(basename "$net") held-out loss $q, $((SECONDS - began)) s since the start"
  awk -v q="${q:-9}" 'BEGIN {exit !(q > 0.040 && q < 0.050)}' || end "$name: loss out of range"
  mv "${net%.bin}.part.bin" "$net"; rm -f "${net%.bin}.part.e1.bin" "${net%.bin}.part.e2.bin"
}
arm() { # NAME HIDDEN INIT POSITIONS data..
  local a=$1 h=$2 i=$3 n=$4; shift 4; local data=(); local d; for d in "$@"; do data+=(--data "$d"); done
  [ ! -s "$O/own-K186n$a.bin" ] || { say "$a is finished"; return; }
  [ "$n" -ge "${CORR_LEAST:-200000000}" ] || end "$a: only $n positions"  # (29 December: the size of a link was taken for the file's)
  [ -s "$O/$a-tune.bin" ] || stage $a $h "$i" "$O/$a-tune.bin" "${data[@]}" --epochs 1 --epoch-size "$n" --lr 2e-4 --lr-end 1e-6
  if [ "${DRY:-0}" = 1 ]; then say "$a: then the 8-bit grid, 2 x 50 M"; return; fi
  [ -s "$O/$a-grid.bin" ] || stage $a $h "$O/$a-tune.bin" "$O/$a-grid.bin" "${data[@]}" --epochs 2 --epoch-size "${CORR_GRID:-50000000}" --lr 1e-5 --lr-end 1e-6 --ft-step 4
  python3 "$here/pack8.py" "$O/$a-grid.bin" "$O/own-K186n$a.bin" "$h" || end "$a: not on the 8-bit grid"
  say "$a DONE own-K186n$a.bin sha256 $(sha256sum < "$O/own-K186n$a.bin" | cut -c1-64)"
}
arm D 512 "$I/own-B-long-quiet.bin" $((n1 + n2)) "$P/K186n.bin" "$B/K186n-b.bin"
arm W 1024 "$I/own-A-quiet.bin" "$n1" "$P/K186n.bin"
say "CORR OVER: $([ "${DRY:-0}" = 1 ] && echo "dry run" || echo "both nets, $((SECONDS - began)) s")"
