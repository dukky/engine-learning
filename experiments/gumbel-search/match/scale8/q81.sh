#!/bin/bash
# question 81. long: games at 16 times the clock, four at a time; short: the other four cores meanwhile, only what needs little memory;
# mid: 4 times the clock, six at a time, after both (four long games and four of these would need some 20 GB).
cd "$(dirname "${BASH_SOURCE[0]}")"
case $1 in
  long) for s in 0 20 40 60 80; do bash arm.sh S16 160+1.6 0.0625 $s 20 20 "0 1 2 3"; [ $s -lt 60 ] && bash arm.sh E16 160+1.6 1 $s 20 20 "0 1 2 3"; done ;;
  short) C="4 5 6 7"; bash arm.sh null 10+0.1 1 1000 100 50 "$C"
    for s in 0 100; do bash arm.sh S1 10+0.1 0.0625 $s 100 50 "$C"; bash arm.sh E1 10+0.1 1 $s 100 50 "$C"; done; bash arm.sh Eq 2.5+0.025 1 0 200 100 "$C" ;;
  mid) for s in 0 100; do bash arm.sh S4 40+0.4 0.0625 $s 100 50 "0 1 2 3 4 5"; bash arm.sh E4 40+0.4 1 $s 100 50 "0 1 2 3 4 5"; done ;;
esac
