#!/bin/bash
# matchlist.sh PAIRS_OF_GAMES FIRST_OPENING [A B]...: lines for `rdmatch --matches` from cuda/pairs.txt (all its pairs, or
# those named), with the net files and layouts of cuda/nets.txt. The control (a net against itself) gets 1,000 pairs.
cd "$(dirname "$0")/.." || exit 1
n=$1; skip=$2; shift 2
want=" $(while [ $# -ge 2 ]; do echo -n "$1/$2 "; shift 2; done)"
awk -v n="$n" -v skip="$skip" -v want="$want" -v home="$HOME" '
  /^#/ {next}
  FNR == NR {f = $3; if (f !~ /^\//) f = home "/" f; file[$1] = f ":" $2; next}
  want == " " || index(want, " " $1 "/" $2 " ") {
    if (!($1 in file) || !($2 in file)) {print "unknown net in " $0 > "/dev/stderr"; exit 1}
    print $1, $2, ($3 == "null" ? 1000 : n), skip, file[$1], file[$2]}' cuda/nets.txt cuda/pairs.txt
