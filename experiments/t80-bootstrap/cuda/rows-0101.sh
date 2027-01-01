#!/bin/bash
# commit-check: the next policy net of the Monte Carlo engine, the owner's next step; screen 1.2 h, then a full run of 1.5 to 3 h; +10 to +15 Elo on the clock expected, even odds; alternative is an idle card
# The policy net with move rows (POLICY-PLAN-2026-12-31.md), two turns on the GTX 1080 Ti:
#   turn.sh mcts-rows-screen now ./rows-0101.sh screen          check of the kernels, memory at the full batch, 2048, 1024, 512 and 256 units, 100,000 steps each
#   turn.sh mcts-rows-full now ./rows-0101.sh full WIDTH        800,000 steps at the width that the screen names
#   DRY=1 ./rows-0101.sh screen|full WIDTH                      all that can be tried without the card (which stays hidden), and the commands
# Can be killed at any time: the same command goes on from the last state (every 20,000 steps); finished parts are skipped. The last line says how it ended:
#   "ROWS SCREEN PASS WIDTH=..", "ROWS SCREEN FAIL ..", "ROWS FULL PASS ..", "ROWS FULL FAIL .." or "ROWS STOPPED: reason".
exec 2>&1; set -u
mode=${1:-} width=${2:-}; DRY=${DRY:-0}
R=$(cd "$(dirname "$0")/.." && pwd); W=${ROWS_OUT:-$HOME/agent-runs/mcts-policy/card}; E=/mnt/e/mcts-day; V=$HOME/agent-runs/mcts-policy/val.full; mkdir -p "$W"
B=${ROWS_BIG:-/mnt/e/mcts-policy-0101/card}; mkdir -p "$B" || exit 1  # nets, saved states and records: nothing but logs goes to /
cd "$R" || exit 1
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$W/rows.log"; }
bg=; end() { [ -n "$bg" ] && kill "$bg" 2>/dev/null && wait "$bg" 2>/dev/null; say "ROWS STOPPED: $*"; exit 1; }
trap 'end "killed; the same command goes on"' INT TERM HUP
case $mode in screen) ;; full) [[ $width =~ ^(256|512|1024|2048)$ ]] || end "full needs the width: 256, 512, 1024 or 2048";; *) echo "usage: rows-0101.sh screen | full WIDTH"; exit 2;; esac
exec 8> "$W/lock"; flock -n 8 || { echo "ROWS STOPPED: another run of this script holds its lock"; exit 1; }
export CUDA_HOME=$HOME/cuda-12.8 LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64 PYTHONPATH=/mnt/d/mcts-nets/py UNPACK_THREADS=${UNPACK_THREADS:-4} PYTHONDONTWRITEBYTECODE=1
PY=${ROWS_PY:-python3} SMI=${ROWS_SMI:-/usr/lib/wsl/lib/nvidia-smi} FLOOR=25600000000 TICK=${ROWS_TICK:-15} SPEED=${ROWS_SPEED:-cuda/rows-0101.speed}  # (stand-ins for rows-test.sh)
free() { df --output=avail -B1 "$1" | tail -1; }

# ---- inputs, without the card
sha256sum --quiet -c cuda/rows-0101.sha256 || end "a pinned file has changed (cuda/rows-0101.sha256)"
packs=$(ls -d $E/old/pack0 $E/old/pack $E/pack2/[1-4] $E/pack3/[12]/[1-4] | paste -sd,)
[ "$(tr , '\n' <<< "$packs" | wc -l)" = 14 ] || end "not 14 data folders"
sizes=$(for d in ${packs//,/ }; do stat -Lc "%n %s" "$d"/*.pk; done | sha256sum | cut -c1-16)
[ "$sizes" = "$(cat cuda/rows-0101.data)" ] || end "data folders: names or sizes of files differ from the pinned ones ($sizes)"
[ "$(sha256sum < "$V" | cut -c1-16)" = "$(cat cuda/rows-0101.val)" ] || end "held-out file $V is not the pinned one"
disk() {
  [ "$(free "$W")" -ge $FLOOR ] || end "disk: $(($(free "$W") / 1000000)) MB free on /, 25,600 asked"
  [ "$(free "$B")" -ge 20000000000 ] || end "disk: $(($(free "$B") / 1000000)) MB free at $B, 20,000 asked"
}
disk
ram=$(awk '/MemAvailable/ {print int($2 / 1000)}' /proc/meminfo); [ "$ram" -ge 3500 ] || end "only $ram MB of memory available, 3,500 asked"
(cd cuda/policy && ./build.sh 2>&1 | grep -v 'nvcc warning'; [ -s libpolicy.so ]) || end "the kernels do not compile"
target/release/convert unpack "$packs" 1 1 moves 2>/dev/null | head -c $((20 * 4096 * 768)) > "$B/check.rec"; [ "$(stat -c %s "$B/check.rec")" = $((20 * 4096 * 768)) ] || end "the data stream is short"
say "ROWS $mode ${width} inputs right; DRY=$DRY"

# ---- one training run: train NAME WIDTH STEPS MINUTES RULES; RULES: "step:most .." stops it if the held-out loss at that step is above
cmd() { echo $PY -u cuda/policy/train_policy.py --pack "$packs" --val "$V" --out "$B/$1.mcn" --inputs fine --h1 "$2" --h2 256 --heads-n 6 --moves 15 --mcols 64 --seed 1 --steps "$3" --eval-every "$4" "${@:5}"; }
loss_at() { grep "^eval $2 " "$W/$1.log" 2>/dev/null | tail -1 | grep -oE "'ploss': [0-9.]+" | cut -d' ' -f2; }
above() { awk -v a="$1" -v b="$2" 'BEGIN {exit !(a > b)}'; }
finished() { [ -n "$(loss_at "$1" "$2")" ] && tail -1 "$W/$1.log" | grep -q '^done'; }
kept() { local r l; for r in $2; do l=$(loss_at "$1" "${r%:*}"); [ -n "$l" ] && above "$l" "${r#*:}" && { verdict="$1: loss $l at step ${r%:*}, ${r#*:} or less asked"; return 1; }; done; return 0; }
train() {
  local n=$1 w=$2 s=$3 m=$4 rules=$5 t0 r l slow=
  if finished "$n" "$s"; then say "$n is finished: $(loss_at "$n" "$s")"; kept "$n" "$rules"; return; fi
  disk; say "START $n: $(cmd "$n" "$w" "$s" 10000 | sed "s#$packs#PACKS#")"
  [ "$DRY" = 1 ] && return
  $(cmd "$n" "$w" "$s" 10000) >> "$W/$n.log" 2>&1 8>&- & bg=$!; t0=$(date +%s)
  while kill -0 $bg 2>/dev/null; do
    sleep $TICK
    [ $(($(date +%s) - t0)) -lt $((m * 60)) ] || end "$n: over $m minutes, $(grep ^step "$W/$n.log" | tail -1)"
    disk
    kept "$n" "$rules" || { kill $bg 2>/dev/null; wait $bg 2>/dev/null; bg=; return 1; }
    if [ -z "$slow" ] && [ $(($(date +%s) - t0)) -gt 240 ]; then
      slow=told; l=$(grep ^step "$W/$n.log" | tail -1 | grep -oE '[0-9]+ pos/s' | cut -d' ' -f1); [ "${l:-0}" -ge 200000 ] || say "WARNING $n is slow: ${l:-no step yet} positions/s"
    fi
  done
  wait $bg; r=$?; bg=
  [ $r = 0 ] && finished "$n" "$s" || end "$n: training failed, code $r: $(tail -1 "$W/$n.log" | cut -c1-200)"
  say "DONE $n: loss $(loss_at "$n" "$s"); $(grep '^card memory' "$W/$n.log" | tail -1); $(grep ^step "$W/$n.log" | tail -1 | grep -oE '[0-9]+ pos/s')"
  rm -f "${B:?}/${n:?}.mcn.state"  # (0.6 GB; only a run that was cut short needs it)
  kept "$n" "$rules"
}

if [ "$DRY" = 1 ]; then
  export CUDA_VISIBLE_DEVICES=""  # the card stays hidden from everything below
  say "DRY: the reference on the processor"
  OMP_NUM_THREADS=2 python3 cuda/policy/dry4.py "$B/check.rec" "$B/dry.mcn" || end "the reference net fails on the processor"
else
  u=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${u:-99999}" -lt 5000 ] || end "$u MB of the card are in use by others"
fi

if [ "$mode" = screen ]; then
  # the kernels have not run before: against autograd, each part alone and the shape that is trained
  if [ ! -e "$W/check.PASS" ]; then
    for c in "1 1 0 0 0 0" "1 6 0 0 0 0" "1 6 0 0 15 64" "1 1 0 0 5 128"; do
      say "CHECK $c"; [ "$DRY" = 1 ] && continue
      timeout 600 $PY -u cuda/policy/check4.py "$B/check.rec" $c > "$W/check.log" 2>&1; r=$?
      cat "$W/check.log" >> "$W/checks.log"; [ $r = 0 ] && tail -1 "$W/check.log" | grep -q '^PASS$' || end "kernels against the reference ($c): $(tail -1 "$W/check.log" | cut -c1-200); see checks.log"
    done; [ "$DRY" = 1 ] || touch "$W/check.PASS"
  fi
  # memory at the full batch, the widest net, with everything a run does: training, held-out loss, export, saved state
  if [ ! -e "$W/memory.PASS" ]; then
    say "MEMORY $(cmd memory 2048 100000 50 --stop 100 | sed "s#$packs#PACKS#")"
    if [ "$DRY" != 1 ]; then
      rm -f "${B:?}/memory.mcn" "${B:?}/memory.mcn.pt" "${B:?}/memory.mcn.state"
      timeout 600 $(cmd memory 2048 100000 50 --stop 100) > "$W/memory.log" 2>&1 8>&- & bg=$!; top=0
      while kill -0 $bg 2>/dev/null; do u=$($SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${u:-0}" -gt $top ] && top=$u; sleep 1; done
      wait $bg; r=$?; bg=; g=$(grep '^card memory' "$W/memory.log" | tail -1)
      [ $r = 0 ] && tail -1 "$W/memory.log" | grep -q '^done' && [ -s "$B/memory.mcn" ] || end "memory test: code $r, $(tail -1 "$W/memory.log" | cut -c1-200)"
      total=$($SMI --query-gpu=memory.total --format=csv,noheader,nounits | head -1); [ $((total - top)) -ge 1500 ] || end "memory test: $top of $total MB in use at the peak, less than 1,500 left"
      say "MEMORY peak on the card $top of $total MB; $g"; touch "$W/memory.PASS"
      rm -f "${B:?}/memory.mcn" "${B:?}/memory.mcn.pt" "${B:?}/memory.mcn.state"
    fi
  fi
  # control: the plain net of 29 December, same data, seed and steps: 2.2886 at 30,000 steps, 2.2107 at 100,000
  verdict=
  train rows-2048 2048 100000 45 "30000:2.2686 100000:2.181" || { say "ROWS SCREEN FAIL $verdict"; exit 0; }
  train rows-1024 1024 100000 30 ""; train rows-512 512 100000 30 ""; train rows-256 256 100000 30 ""
  [ "$DRY" = 1 ] && { say "ROWS DRY RUN OVER: screen"; exit 0; }
  a=$(loss_at rows-2048 100000)
  # Elo of a width against 2048: 6.0 a hundredth of loss, and its speed (cuda/rows-0101.speed, measured before the run)
  for w in 2048 1024 512 256; do l=$(loss_at rows-$w 100000); awk -v w=$w -v l="$l" -v a="$a" '$1 == w {printf "%.1f %d %s\n", (a - l) * 600 + $2, w, l}' "$SPEED"; done > "$W/widths.txt"
  [ "$(wc -l < "$W/widths.txt")" = 4 ] || end "cuda/rows-0101.speed has not one line for each width"
  say "widths (Elo against 2048, width, loss): $(paste -sd';' "$W/widths.txt")"
  # a narrower net must lead by 10: the speeds are good to some 7 Elo, and it may fall further behind in a long run
  read -r lead w _ <<< "$(sort -rn "$W/widths.txt" | head -1)"; [ "$w" = 2048 ] || above "$lead" 10 || w=2048
  say "ROWS SCREEN PASS WIDTH=$w loss $(loss_at rows-$w 100000) (bar for 2048: 2.181, its loss $a)"
else
  [ "$DRY" = 1 ] || grep -q "ROWS SCREEN PASS WIDTH=$width " "$W/rows.log" || end "the screen has not named width $width"
  # policy-2048-xl on the same schedule: 2.2264 at 200,000 steps, 2.1699 at 800,000
  # the bars are those of 2048 units; a faster width may have the more loss that its speed is worth, at 6.0 Elo a hundredth
  read -r at200 bar <<< "$(awk -v w="$width" '$1 == w {printf "%.4f %.4f\n", 2.1964 + $2 / 600, 2.130 + $2 / 600}' "$SPEED")"; [ -n "$bar" ] || end "no speed for width $width"
  verdict=
  train "rows-full-$width" "$width" 800000 300 "200000:$at200 800000:$bar" || { say "ROWS FULL FAIL $verdict"; exit 0; }
  [ "$DRY" = 1 ] && { say "ROWS DRY RUN OVER: full"; exit 0; }
  say "ROWS FULL PASS rows-full-$width loss $(loss_at "rows-full-$width" 800000), bar $bar; net $B/rows-full-$width.mcn sha256 $(sha256sum < "$B/rows-full-$width.mcn" | cut -c1-16)"
fi
