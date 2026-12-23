#!/bin/sh
# Exact perft counts on the standard positions, CPU (1 thread) and GPU. Prints FAIL on mismatch.
cd "$(dirname "$0")"
check() { # fen depth expected
  out=$(./bin/perft --fen "$1" --depth $2 --cpu 1 --gpu)
  for n in $(echo "$out" | grep -E "^(cpu|gpu)" | grep -oE ": [0-9]+ nodes" | grep -oE "[0-9]+"); do
    [ "$n" = "$3" ] && echo "ok   $2 $3 :: $1" || echo "FAIL $2 got $n want $3 :: $1"; done
}
check "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" 5 4865609
check "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1" 4 4085603
check "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1" 5 674624
check "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1" 4 422333
check "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8" 4 2103487
check "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10" 4 3894594
