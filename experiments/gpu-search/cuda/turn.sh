#!/bin/bash
# One turn on the card: turn.sh NAME "YYYY-MM-DD HH:MM" COMMAND...   Waits until that UTC time (or "now"), takes card.lock, waits for a running
# trainer to end, writes who holds the card to card-holder.txt, runs COMMAND and lets go. Timetable: card-turns.txt. Kills nothing.
G=$(cd "$(dirname "$0")" && pwd); n=$1; t=$2; shift 2
[ "$t" = now ] || while [ $(date +%s) -lt $(date -u -d "$t" +%s) ]; do sleep 5; done
exec 9> $G/card.lock; flock 9
while pgrep -x nnue-trainer > /dev/null; do sleep 20; done
echo "$(date -u +%FT%TZ) HELD by $n, pid $$: $*" | tee -a $G/card-history.txt > $G/card-holder.txt
"$@" 9>&-; c=$?
echo "$(date -u +%FT%TZ) FREE (last: $n, code $c)" | tee -a $G/card-history.txt > $G/card-holder.txt
exit $c
