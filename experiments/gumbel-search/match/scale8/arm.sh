#!/bin/bash
# arm.sh NAME TC SHARE SKIP PAIRS CHUNK CPUS: question 81, Rustduck (A) with SHARE of our clock, one thread each, one game on each of CPUS ("0 1 2 3").
# CHUNK pairs at a time, one file each; chunks that are complete are left alone. A file ~/scale0101/STOP-<first CPU> ends it after the chunk.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."; . scale8/env.sh
name=$1; tc=$2; share=$3; skip=$4; pairs=$5; chunk=$6; cpus=($7); G=$W/games; mkdir -p "$G"
pin=$(IFS=';'; echo "${cpus[*]}")
a=$RD; ao=(--a-option Threads=1 --a-option Hash=256 --a-option "Move Overhead=1"); [ "$name" = null ] && { a=$(OURS 1); ao=(); }
for ((s = skip; s < skip + pairs; s += chunk)); do
  [ -e "$W/STOP-${cpus[0]}" ] && { echo "stopped before $name $s"; exit 0; }
  f=$G/games-$name-$s.jsonl; [ -e "$f.done" ] && continue
  python3 tc_match.py --a "$a" --b "$(OURS 1)" "${ao[@]}" --a-time "$share" --tc "$tc" --openings "$OP" --skip $s --pairs $chunk --concurrency ${#cpus[@]} --pin "$pin" --jsonl "$f" > "$G/$name-$s.log" 2>&1 && touch "$f.done"
  echo "$(date -u +%H:%M) $name $s $(tail -1 "$G/$name-$s.log")"
done
