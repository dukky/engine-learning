#!/bin/sh
# Copies the sources (and any files named) to the desktop's work folder. HOST: how ssh reaches it.
cd "$(dirname "$0")/.."
COPYFILE_DISABLE=1 tar --no-xattrs -czf - chess.h search.h net.h selfplay.h positions.h port/*.h cuda/*.cu cuda/*.h cuda/*.sh "$@" |
  perl -e 'alarm 90; exec @ARGV' ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" 'tar xzf - -C ~/agent-runs/gpu-search'
