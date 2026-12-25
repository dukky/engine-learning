#!/bin/bash
# Compiles what a card script needs before its turn on the card: prebuild.sh SCRIPT. Takes the script's own build lines; does not open the card.
cd "$(dirname "$0")/.."; mkdir -p bin
say() { echo "$*"; }
run() { shift; ${LOW:-nice -n 19} "$@"; }
eval "$(grep '^B=\|^build()\|^X=' "$1")"
eval "$(grep '^build [a-z]' "$1")"
ls -la bin
