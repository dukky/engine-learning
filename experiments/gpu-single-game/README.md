# gpu-single-game

Can one graphics card make the alpha-beta search of a SINGLE chess game strong? `../gpu-search` runs Rustduck's whole
search on a card with one independent game a thread: 12-14 M nodes/s on a GTX 1080 Ti in all, but only about 400 nodes/s a
thread at full load. Here all threads must share one tree.

## What counts as success (fixed 24 December, before any measurement)

At equal wall time a move, 1 s and 10 s:

- **"It works":** clearly stronger than ONE thread of a Ryzen 5 9600X, on the GTX 1080 Ti. In numbers: the depth a
  single thread completes in that time is reached at least **1.5 times** sooner (geometric mean over positions, 95%
  interval above 1.2), and the move chosen agrees with an independent deep search at least as often.
- **"Worth having":** the same against all 12 threads, on a current card (RTX 5090).
- Below 1.0 on the 1080 Ti for every design: a "no" for that card.

Reference speeds: one 9600X thread 2.75 M nodes/s (the range 2.4 to 3.0 is also reported); all 12 threads count as 6 times one
thread in time to depth (a guess on the generous side for the card: a shared-table search on 6 cores rarely gets more).

## Time model for the simulator

From the card's own runs at 1,000 nodes a move (4,096 / 16,384 / 30,000 lanes: 9.0 / 13.2 / 14.0 M nodes/s) a lane needs
191 us + 0.0648 us x lanes for a node; the three points lie on that line within 1%. At 1.42 passes a node a pass (one step
kernel and one net batch) takes **134 us + 0.0456 us x active lanes**. Below 4,096 lanes this is extrapolated until measured.
5090: 80 us + 0.0065 us x lanes; the slope from its 95-111 M nodes/s at 110,000 lanes, the 80 us a guess.
