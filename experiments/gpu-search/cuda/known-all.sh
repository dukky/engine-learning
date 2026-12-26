#!/bin/bash
# The known-answer test, all stages of both modes, one after the other. Holds card.lock for one mode at a time and lets it go for GAP seconds between
# them. A stage that fails (an inexact search or game, a match that broke off) ends its mode; an inexact one ends everything. It draws no verdict.
# Environment as known.sh, and AFTER_PID: a process that must have ended before; NOT_BEFORE: UTC time before which nothing starts; DONE_FILE and
# DONE_LINE: a file and how its last line begins when that process ended as it should: without it nothing starts. No trainer may be running.
cd "$(dirname "$0")/.."; mkdir -p "$OUT"; O=$OUT/known-all.txt; GAP=${GAP:-120}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$O"; }
say "waiting: after process ${AFTER_PID:-none}, not before ${NOT_BEFORE:-now}"
[ -n "$AFTER_PID" ] && while kill -0 "$AFTER_PID" 2>/dev/null; do sleep 5; done
[ -n "$NOT_BEFORE" ] && while [ $(date +%s) -lt $(date -u -d "$NOT_BEFORE" +%s) ]; do sleep 5; done
if [ -n "$DONE_FILE" ]; then case "$(tail -1 "$DONE_FILE" 2>/dev/null)" in "$DONE_LINE"*) say "the job before has ended: $(tail -1 "$DONE_FILE")" ;; *) say "process $AFTER_PID is gone without its last line in $DONE_FILE: not starting"; exit 1 ;; esac; fi
while pgrep -x nnue-trainer > /dev/null; do sleep 20; done
for m in hard clock; do
  exec 9> "$LOCKS/card.lock"; flock 9
  [ -n "$NETLOCK" ] && until flock -n -s "$NETLOCK" true; do sleep 20; done
  say "$m: the card is ours"
  for s in check loss tune back; do
    MODE=$m HELD=1 bash cuda/known.sh $s > "$OUT/stage-$m-$s.out" 2>&1; c=$?
    say "$m $s: code $c"
    grep -q "NOT EXACT" "$OUT/stage-$m-$s.out" && { say "inexact: the test ends here"; exit 1; }
    [ $c = 0 ] || break
  done
  flock -u 9; exec 9>&-; say "$m: card.lock let go"
  [ $m = hard ] && sleep $GAP
done
say "ALL DONE"
