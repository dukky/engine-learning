#!/bin/bash
# Builds with rds.sh when no other compiler runs, printing memory use as it goes: build_watch.sh NAME FLAGS...
cd "$(dirname "$0")/.."
for i in $(seq 60); do pgrep -x "cicc|ptxas" > /dev/null || break; sleep 2; done
(cuda/rds.sh "$@"; echo "exit $?") > build.log 2>&1 &
b=$!; peak=0; t0=$SECONDS
while kill -0 $b 2>/dev/null; do r=$(ps -C cicc,ptxas -o rss= | sort -n | tail -1); r=$((${r:-0}/1024)); [ $r -gt $peak ] && peak=$r; sleep 1; done
echo "$1: $((SECONDS-t0)) s, peak compiler memory $peak MB"; cat build.log
