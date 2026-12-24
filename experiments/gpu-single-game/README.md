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

## Pure alpha-beta on the card for one game: closed, too slow

The simulator (`sim.cpp`, `tree_lane.h`, `tree.h`) runs the real search and the real net in N lanes that share one hash
table and one set of histories, all in steps of the card's time model. With one lane its depth, score, move and node count
equal Rustduck's own at every depth compared (68 of 68 iterations in 10 positions). Time to depth against one 9600X thread
(2.75 M nodes/s) on a 1080 Ti:

| design | lanes at work | 1 s a move | 10 s a move |
|---|---:|---:|---:|
| one lane | 1 | 0.002x | |
| every lane searches the root, moves another lane is on are put off | 32 / 256 / 1,024 / 4,096 | 0.004 / 0.004 / 0.003 / 0.001x | |
| moves after the first go to other lanes, from depth 3 | 5 to 50 | 0.004x | 0.012x |
| the same, all moves of expected all-nodes at once | 7 to 70 | 0.005x | 0.013x |
| also null move and second move beside the first, four iterations at once, several steps a launch | 400 to 2,000 | 0.05x [0.03, 0.08] | **0.07x [0.04, 0.13]** |

10 positions at 1 s (8 in the last row), 10 at 10 s (4 in the last row, stopped there). 30,000 lanes at the root were not run. A
5090 was not simulated for these designs: its steps are not known to be much shorter, only wider, and width is not what
is missing.

**Why.** Rustduck's tree is narrow: depth 14 takes about 110,000 nodes, so there is work for only tens of lanes unless most of it
is guesswork. What counts then is the longest chain of steps that must follow each other, and a step takes about 134 us
(extrapolated from runs with 4,096 and more lanes, **never measured with few**), in which a CPU thread searches 370 nodes. With steps of 30 us one
position reached depth 19 instead of 14 in 5 s, still far behind. The rule set by the coordinator (under 0.1x at 10 s: close it) applies.

Simplified in the lanes' favour: no lost updates between lanes, results arrive at the next step, handing out work is free.

### Small searches under a best-first top tree

Built (`batch=1`), run on 6 positions at 1 s with 6-ply leaves: 3 of 6 moves equal to the deep search. Too few to judge. Not pursued.

### The card as the CPU's helper, through the hash table

The nodes where the CPU's search goes from more than 7 plies to 5-7 are searched ahead by the card, one to three plies deeper than
last time. The CPU uses the results for cutoffs only, from a table of their own (`help=2 apart=1`): **1.03x [0.72, 1.46]** on 3 positions at 1 s;
with a card ten times as fast against the CPU 1.28x [1.00, 1.65] on 6. In two positions about a fifth of the CPU's nodes lie below
such a node met before at the same depth or one less, a quarter to two fifths below one never met: the next iteration is hard to foretell.
Mixing both tables made the CPU reach its depths later in the few positions tried, perhaps because moves from the table switch off
reductions; so depth is then no fair measure.
