#!/bin/bash
# nettry.sh ENGINE FENS [NET of release 1.1]: shapes nobody wrote code for, with random weights, against the engine's plain reference on the CPU stand-in; then what must be refused.
# Leaves nothing in the engine's checkout but descriptions named try-*, which it removes.
E=$(readlink -f "$1"); F=$(readlink -f "$2"); D=$E/net/desc; T=${T:-/tmp/nettry-$$}; mkdir -p $T; cd "$(dirname "$0")"; trap 'rm -rf $T; rm -f $D/try-*' EXIT; bad=0
desc() {  # NAME COLUMNS RELATIONS FIRST STRAIGHT LINEAR SECOND OUTPUTS MAP FORM: from shipped.net
  local h=$(($2 / 2)) r="relations  none"; [ $3 = 0 ] || r="relations  form $([ ${10} = bytes ] && echo bytes || echo words) rows 75040 order side kind from to victim_side victim victims PNBRQ columns 0-$(($3 / 2 - 1)) $h-$((h + $3 / 2 - 1))"
  sed -e "s/^form .*/form ${10}/" -e "s/^columns .*/columns $2/" -e "s/^pieces .*/pieces map $9 order side kind square columns 0-$(($2 - 1))/" -e "s/^relations .*/$r/" -e "s/^outputs .*/outputs $8/" \
    -e "s/^first .*/first $4 fixed 8192 weights 64 limit 127/" -e "s/^second .*/second $7 fixed 8192/" -e "s/^straight .*/straight $5/" -e "s/^linear .*/linear $6/" $D/shipped.net > $D/try-$1.net; }
{ echo "worth N 3 B 3 R 5 Q 9"; echo "fold no"; for b in 0 1; do echo "band queen $([ $b = 0 ] && echo no || echo yes) from 0"; for r in 0 1 2 3 4 5 6 7; do for f in 0 1 2 3 4 5 6 7; do echo -n "$((b * 16 + r / 2 * 4 + f / 2)) "; done; echo; done; done; } > $D/try-flat.map
desc a 512 0 16 last no 16 4 kb64-a.map bytes
desc b 1024 1024 32 last no 32 8 kb16m-s4.map bytes
desc c 1536 1024 32 none yes 32 8 kb16m-q4.map bytes
desc d 1536 256 8 last no 8 1 kb64-l5.map bytes
desc e 1024 0 12 none yes 32 2 try-flat.map words
desc f 1536 512 16 last no 32 8 try-flat.map words
desc g 512 256 32 last yes 4 8 kb64-a.map bytes
for x in ${ONLY:-a b c d e f g}; do python3 nettry.py random $D/try-$x.net $D/try-r$x.net $T/net && ./netcard.sh make try-$x $D/try-r$x.net $T/net --made | tail -1 && ./netcard.sh exact try-$x $F | tail -1 | tee $T/out; grep -qE "([0-9]+) of \1 equal" $T/out || bad=1; [ "$KEEP" ] || rm -f $T/net; done
echo "must be refused:"
no() { local n=$1; shift; if python3 netcard.py "$@" $T/no > $T/out 2>&1; then echo "NOT REFUSED: $n"; bad=1; else echo "  $n: $(grep -vE "fits$|described$" $T/out | tr '\n' ' ' | cut -c1-230)"; fi; }
desc x 768 0 16 last no 32 8 kb64-a.map bytes; no "768 columns" $D/try-x.net none
desc x 1024 384 16 last no 32 8 kb64-a.map bytes; no "relations in 384" $D/try-x.net none
desc x 1024 0 48 last no 24 8 kb64-a.map bytes; no "48 and 24 wide" $D/try-x.net none
sed -i 's/order side kind square/order kind side square/' $D/try-x.net; sed -i 's/^first .*/first 16 fixed 8192 weights 64 limit 127/; s/^second .*/second 32 fixed 8192/' $D/try-x.net; no "rows in another order" $D/try-x.net none
[ -z "$3" ] || { sed 's/kb64-a.map/kb16m-s4.map/' $D/shipped.net > $D/try-x.net; no "wrong king map" $D/try-x.net $3
  sed 's/^linear .*/linear yes/' $D/shipped.net > $D/try-x.net; no "linear output that is not there" $D/try-x.net $3; sed 's/^first .*/first 32 fixed 8192 weights 64 limit 127/' $D/shipped.net > $D/try-x.net; no "wrong width" $D/try-x.net $3; no "another net's description" $D/h1024.net $3; }
[ $bad = 0 ] && echo NETTRY-OK || { echo NETTRY-FAILED; exit 1; }
