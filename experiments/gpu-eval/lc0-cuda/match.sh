#!/bin/bash
# match.sh ARM...: question 76, ours on the desktop's CPU against Lc0 on its card, one game at a time, both engines alive for the whole match.
# Arms: smoke fast mid long (see below). Exit 75: not started, the card or the CPU is in use.
# env: NET (791556), BATCH (64), LT (2: Lc0's threads), OT (8: ours), OUT (folder of the records)
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"; . ./env.sh
NET=${NET:-791556}; BATCH=${BATCH:-64}; LT=${LT:-2}; OT=${OT:-8}; OUT=${OUT:-$D/games}; mkdir -p "$OUT"
[ $# -gt 0 ] || { sed -n 2,5p "$0"; exit 64; }
card_free
if systemctl --user is-active --quiet ob-worker; then echo "the OpenBench worker is active: not started"; exit 75; fi
awk '{exit !($1 > 3)}' /proc/loadavg && { echo "load $(cat /proc/loadavg): not started"; exit 75; }
play() { # NAME TC SKIP PAIRS [more]
  local name=$1 tc=$2 skip=$3 pairs=$4; shift 4
  echo "== $name $(date -u)"
  python3 ../local_match.py --a "$(OURS $OT)" --b "$(LC0 $NET)" --b-option Threads=$LT --b-option MinibatchSize=$BATCH --b-option MoveOverheadMs=50 \
    --openings $T80/openings-l.txt --tc $tc --skip $skip --pairs $pairs --slow 0.7 --busy 1000 --jsonl "$OUT/games-$name-0.jsonl" "$@" | tee "$OUT/$name.log"
  (cd $M && python3 pairs.py "$OUT/games-$name-0.jsonl")
}
for arm in "$@"; do case $arm in
  smoke) play q76-smoke 5+0.05 940 1 ;;      # 2 games, about 1 minute, not counted
  fast) play q76-10s 10+0.1 700 40 ;;        # 80 games, about 50 minutes
  mid) play q76-30s 30+0.3 700 20 ;;         # 40 games, about 70 minutes
  long) play q76-60s 60+0.6 700 20 ;;        # 40 games, about 2 h 15 min
  *) echo "no arm $arm"; exit 64 ;;
esac; done
