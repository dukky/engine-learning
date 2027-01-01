#!/bin/bash
# commit-check: the next policy net of the Monte Carlo engine, the owner's next step; screen up to 1.3 h, then a full run of about 3 h; +10 to +25 Elo on the clock expected; alternative is an idle card
# The policy net with move rows (POLICY-PLAN-2026-12-31.md), 2048 units, rows of 64 columns, two turns on the GTX 1080 Ti:
#   turn.sh mcts-rows-screen now ./rows-0101.sh screen          check of the kernels, memory at the full batch, 100,000 steps; then 1024 and 512 units, for information only
#   turn.sh mcts-rows-full now ./rows-0101.sh full              800,000 steps, 2048 units
#   turn.sh mcts-rows-full now ./rows-0101.sh full 1024         the same with 1024 units, a question of its own with its own bar (POLICY-PLAN, section 5b)
#   DRY=1 ./rows-0101.sh screen|full                            all that can be tried without the card (which stays hidden), and the commands
# Can be killed at any time: the same command goes on from the last state (every 20,000 steps); finished parts are skipped. Nothing outlives this script (also after
# kill -9) or the turn's lock. The last line says how it ended:
#   "ROWS SCREEN PASS ..", "ROWS SCREEN FAIL ..", "ROWS FULL PASS ..", "ROWS FULL FAIL .." or "ROWS STOPPED: reason".
exec 2>&1; set -u
mode=${1:-} width=${2:-2048}; DRY=${DRY:-0}; began=$(date +%s)
R=$(cd "$(dirname "$0")/.." && pwd); W=${ROWS_OUT:-$HOME/agent-runs/mcts-policy/card}; E=/mnt/e/mcts-day; V=$HOME/agent-runs/mcts-policy/val.full; mkdir -p "$W"
B=${ROWS_BIG:-/mnt/e/mcts-policy-0101/card}; mkdir -p "$B" || exit 1  # nets, saved states and records: nothing but logs goes to /
cd "$R" || exit 1
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$W/rows.log"; }
bg= why= verdict= peak=
halt() { # the process in the background and, if it does not go, by force
  [ -n "$bg" ] || return 0
  kill "$bg" 2>/dev/null; local i; for i in $(seq 20); do kill -0 "$bg" 2>/dev/null || break; sleep 1; done
  kill -9 "$bg" 2>/dev/null; wait "$bg" 2>/dev/null; bg=
}
end() { halt; say "ROWS STOPPED: $*"; exit 1; }
trap 'trap "" INT TERM HUP; end "killed; the same command goes on"' INT TERM HUP
case "$*" in screen | full | "full 2048" | "full 1024") ;; *) echo "usage: rows-0101.sh screen | full [2048|1024]"; exit 2;; esac
exec 8> "$W/lock"; flock -n 8 || { echo "ROWS STOPPED: another run of this script holds its lock"; exit 1; }
export CUDA_HOME=$HOME/cuda-12.8 LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64 PYTHONPATH=/mnt/d/mcts-nets/py UNPACK_THREADS=${UNPACK_THREADS:-4} PYTHONDONTWRITEBYTECODE=1
# (stand-ins for rows-test.sh)
PY=${ROWS_PY:-python3} SMI=${ROWS_SMI:-/usr/lib/wsl/lib/nvidia-smi} TICK=${ROWS_TICK:-15} SPEED=${ROWS_SPEED:-cuda/rows-0101.speed} CARD=${ROWS_CARD:-$HOME/agent-runs/gpu-search/card.lock}
FLOOR=25000  # MB on /, as df -m counts

free() { df --output=avail -m "$1" | tail -1 | tr -d ' '; }
disk() {
  [ "$(free "$W")" -ge $FLOOR ] || { why="disk: $(free "$W") MB free on /, $FLOOR asked"; return 1; }
  [ "$(free "$B")" -ge 20000 ] || { why="disk: $(free "$B") MB free at $B, 20,000 asked"; return 1; }
}
turn() { [ "$DRY" = 1 ] || ! flock -n "$CARD" true || { why="nobody holds $CARD: the turn that started this is gone (start it through turn.sh)"; return 1; }; }
used() { $SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
loss_at() { grep "^eval $2 " "$W/$1.log" 2>/dev/null | tail -1 | grep -oE "'ploss': [0-9.]+" | cut -d' ' -f2; }
above() { awk -v a="$1" -v b="$2" 'BEGIN {exit !(a > b)}'; }
finished() { [ -n "$(loss_at "$1" "$2")" ] && tail -1 "$W/$1.log" | grep -q '^done'; }
kept() { local r l; for r in $2; do l=$(loss_at "$1" "${r%:*}"); [ -n "$l" ] && above "$l" "${r#*:}" && { verdict="$1: loss $l at step ${r%:*}, ${r#*:} or less asked"; return 1; }; done; return 0; }

# job NAME MINUTES RULES LOG COMMAND...: runs it in the background and watches it. 0: it ended well; 1: a rule stopped it (verdict); 2: trouble (why).
# The command dies with this script, whatever ends the script: the kernel sends the signal (setpriv).
job() {
  local n=$1 m=$2 rules=$3 log=$4 t0 r l u slow=; shift 4; t0=$(date +%s)
  setpriv --pdeathsig KILL "$@" >> "$log" 2>&1 8>&- & bg=$!
  while kill -0 $bg 2>/dev/null; do
    sleep "$TICK" 8>&- & wait $!  # (a wait is left at once when a signal comes, a sleep is not)
    [ $(($(date +%s) - t0)) -lt $((m * 60)) ] || { halt; why="$n: over $m minutes, $(tail -1 "$log" | cut -c1-120)"; return 2; }
    disk && turn || { halt; why="$n: $why"; return 2; }
    kept "$n" "$rules" || { halt; return 1; }
    if [ -n "$peak" ]; then u=$(used); [ "${u:-0}" -gt "$peak" ] && peak=$u; fi
    if [ "$m" -gt 15 ] && [ -z "$slow" ] && [ $(($(date +%s) - t0)) -gt 240 ]; then
      slow=told; l=$(grep ^step "$log" | tail -1 | grep -oE '[0-9]+ pos/s' | cut -d' ' -f1); [ "${l:-0}" -ge 200000 ] || say "WARNING $n is slow: ${l:-no step yet} positions/s"
    fi
  done
  wait $bg; r=$?; bg=; [ $r = 0 ] || { why="$n: code $r: $(tail -1 "$log" | cut -c1-200)"; return 2; }
}
cmd() { echo "$PY" -u cuda/policy/train_policy.py --pack "$packs" --val "$V" --out "$B/$1.mcn" --inputs fine --h1 "$2" --h2 256 --heads-n 6 --moves 15 --mcols 64 --seed 1 --steps "$3" --eval-every "$4" "${@:5}"; }
# train NAME WIDTH STEPS MINUTES RULES; RULES: "step:most .." stops it if the held-out loss at that step is above. Returns as job does.
train() {
  local n=$1 w=$2 s=$3 m=$4 rules=$5 r
  if finished "$n" "$s"; then say "$n is finished: $(loss_at "$n" "$s")"; kept "$n" "$rules"; return; fi
  disk || return 2
  say "START $n: $(cmd "$n" "$w" "$s" 10000 | sed "s#$packs#PACKS#")"
  [ "$DRY" = 1 ] && return 0
  job "$n" "$m" "$rules" "$W/$n.log" $(cmd "$n" "$w" "$s" 10000); r=$?; [ $r = 0 ] || return $r
  finished "$n" "$s" || { why="$n: ended without its last evaluation: $(tail -1 "$W/$n.log" | cut -c1-200)"; return 2; }
  say "DONE $n: loss $(loss_at "$n" "$s"); $(grep '^card memory' "$W/$n.log" | tail -1); $(grep ^step "$W/$n.log" | tail -1 | grep -oE '[0-9]+ pos/s')"
  rm -f "${B:?}/${n:?}.mcn.state"  # (0.6 GB; only a run that was cut short needs it)
  kept "$n" "$rules"
}

# ---- inputs, without the card
turn || end "$why"
sha256sum --quiet -c cuda/rows-0101.sha256 || end "a pinned file has changed (cuda/rows-0101.sha256)"
packs=$(ls -d $E/old/pack0 $E/old/pack $E/pack2/[1-4] $E/pack3/[12]/[1-4] | paste -sd,)
[ "$(tr , '\n' <<< "$packs" | wc -l)" = 14 ] || end "not 14 data folders"
sizes=$(for d in ${packs//,/ }; do stat -Lc "%n %s" "$d"/*.pk; done | sha256sum | cut -c1-16)
[ "$sizes" = "$(cat cuda/rows-0101.data)" ] || end "data folders: names or sizes of files differ from the pinned ones ($sizes)"
[ "$(sha256sum < "$V" | cut -c1-16)" = "$(cat cuda/rows-0101.val)" ] || end "held-out file $V is not the pinned one"
disk || end "$why"
ram=$(awk '/MemAvailable/ {print int($2 / 1000)}' /proc/meminfo); [ "$ram" -ge 3500 ] || end "only $ram MB of memory available, 3,500 asked"
job build 5 "" "$W/build.log" cuda/policy/build.sh || end "the kernels do not compile: $why"
[ -s cuda/policy/libpolicy.so ] || end "no kernels"
target/release/convert unpack "$packs" 1 1 moves 2>/dev/null | head -c $((20 * 4096 * 768)) > "$B/check.rec"; [ "$(stat -c %s "$B/check.rec")" = $((20 * 4096 * 768)) ] || end "the data stream is short"
say "ROWS $mode inputs right; DRY=$DRY"
if [ "$DRY" = 1 ]; then
  export CUDA_VISIBLE_DEVICES=""  # the card stays hidden from everything below
  say "DRY: the reference on the processor"
  OMP_NUM_THREADS=2 job dry 10 "" "$W/dry.log" python3 cuda/policy/dry4.py "$B/check.rec" "$B/dry.mcn" || end "the reference net fails on the processor: $why"
  tail -1 "$W/dry.log"
else
  u=$(used); [ "${u:-99999}" -lt 5000 ] || end "$u MB of the card are in use by others"
fi

if [ "$mode" = screen ]; then
  # the kernels have not run before: against autograd, each part alone and the shape that is trained
  if [ ! -e "$W/check.PASS" ]; then
    for c in "1 1 0 0 0 0" "1 6 0 0 0 0" "1 6 0 0 15 64" "1 1 0 0 5 128"; do
      say "CHECK $c"; [ "$DRY" = 1 ] && continue
      : > "$W/check.log"; job check 10 "" "$W/check.log" "$PY" -u cuda/policy/check4.py "$B/check.rec" $c; r=$?
      cat "$W/check.log" >> "$W/checks.log"; [ $r = 0 ] && tail -1 "$W/check.log" | grep -q '^PASS$' || end "kernels against the reference ($c): $(tail -1 "$W/check.log" | cut -c1-200); $why; see checks.log"
    done; [ "$DRY" = 1 ] || touch "$W/check.PASS"
  fi
  # memory at the full batch with everything a run does: training, held-out loss, export, saved state
  if [ ! -e "$W/memory.PASS" ]; then
    say "MEMORY $(cmd memory 2048 100000 50 --stop 100 | sed "s#$packs#PACKS#")"
    if [ "$DRY" != 1 ]; then
      rm -f "${B:?}/memory.mcn" "${B:?}/memory.mcn.pt" "${B:?}/memory.mcn.state"
      : > "$W/memory.log"; peak=0; t=$TICK; TICK=1; job memory 10 "" "$W/memory.log" $(cmd memory 2048 100000 50 --stop 100); r=$?; TICK=$t; top=$peak; peak=; g=$(grep '^card memory' "$W/memory.log" | tail -1)
      [ $r = 0 ] && tail -1 "$W/memory.log" | grep -q '^done' && [ -s "$B/memory.mcn" ] || end "memory test: $why"
      total=$($SMI --query-gpu=memory.total --format=csv,noheader,nounits | head -1); [ $((total - top)) -ge 1500 ] || end "memory test: $top of $total MB in use at the peak, less than 1,500 left"
      say "MEMORY peak on the card $top of $total MB; $g"; touch "$W/memory.PASS"
      rm -f "${B:?}/memory.mcn" "${B:?}/memory.mcn.pt" "${B:?}/memory.mcn.state"
    fi
  fi
  # control: the plain net of 29 December, same data, seed and steps: 2.2886 at 30,000 steps, 2.2107 at 100,000
  train rows-2048 2048 100000 45 "30000:2.2686 100000:2.181"; r=$?
  [ $r = 1 ] && { say "ROWS SCREEN FAIL $verdict"; exit 0; }; [ $r = 0 ] || end "$why"
  [ "$DRY" = 1 ] || say "the net that is trained in full passes: $(loss_at rows-2048 100000)"
  # narrower nets for information: they decide nothing, and none starts later than 55 minutes after the script
  for w in 1024 512; do
    [ $(($(date +%s) - began)) -lt ${ROWS_LATE:-3300} ] || { say "note: no time left for $w units"; continue; }
    train rows-$w $w 100000 20 "" || say "note: no figure for $w units ($why)"
  done
  [ "$DRY" = 1 ] && { say "ROWS DRY RUN OVER: screen"; exit 0; }
  a=$(loss_at rows-2048 100000); info=
  for w in 1024 512; do finished rows-$w 100000 && info="$info; $w units: $(loss_at rows-$w 100000), speed worth $(awk -v w=$w '$1 == w {print $2}' "$SPEED") Elo"; done
  say "ROWS SCREEN PASS 2048 units: loss $a, bar 2.181 (information only$info)"
else
  [ "$DRY" = 1 ] || grep -q "ROWS SCREEN PASS 2048 units" "$W/rows.log" || end "the screen has not passed"
  # policy-2048-xl on the same schedule: 2.2264 at 200,000 steps, 2.1699 at 800,000
  # rows-full-1024, the net that is played: 2.1855 and 2.1420; 2048 units are judged against it (BIG-NET-PLAN-2027-01-01.md, question 101)
  if [ "$width" = 2048 ]; then rules="200000:2.172 800000:2.125"; else rules="200000:2.2114 800000:2.145"; fi
  train "rows-full-$width" "$width" 800000 300 "$rules"; r=$?
  [ $r = 1 ] && { say "ROWS FULL FAIL $verdict"; exit 0; }; [ $r = 0 ] || end "$why"
  [ "$DRY" = 1 ] && { say "ROWS DRY RUN OVER: full"; exit 0; }
  say "ROWS FULL PASS rows-full-$width loss $(loss_at "rows-full-$width" 800000), bar ${rules##*:}; net $B/rows-full-$width.mcn sha256 $(sha256sum < "$B/rows-full-$width.mcn" | cut -c1-16)"
fi
