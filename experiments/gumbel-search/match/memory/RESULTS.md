# Memory over whole games, 2 January (nuremberg, 09:10 to 10:13 UTC, `mem2.sh`, sums by `memsum.py`)

Our turns of 4-thread games of question 100, replayed on a clock of our own. Before = 3f1497b (the tree of 605c841 with counters), after = 459cbcb
without a limit, old = 4387a50, the engine of question 100. Few games: 2 to 6 a row, so these are sizes, not precise values.
"Held" is the tree after a move (nodes, boards, moves, blocks); the nets and everything else are only in the peak of the process.

| Before | games | new simulations a move, median | nodes median / most (million) | held median / 90% / most (MB) | peak of the process (MB) |
|---|---|---|---|---|---|
| 1 thread, 10+0.1 | 6 | 0.05 M | 0.07 / 0.34 | 18 / 41 / 99 | 585-685 |
| 1 thread, 60+0.6 | 6 | 0.34 M | 0.49 / 1.75 | 126 / 253 / 448 | 1,361-1,769 |
| 1 thread, 120+1 | 6 | 0.61 M | 0.93 / 4.04 | 231 / 469 / 1,122 | 2,230-3,093 |
| 4 threads, 10+0.1 | 4 | 0.21 M | 0.31 / 1.15 | 82 / 159 / 369 | 782-1,066 |
| 4 threads, 60+0.6 | 4 | 1.31 M | 2.11 / 6.73 | 565 / 1,042 / 2,089 | 2,746-3,346 |
| 4 threads, 120+1 | 4 | 2.35 M | 4.08 / 12.03 | 1,022 / 2,031 / 3,273 | 3,983-5,308 |
| 8 threads, 10+0.1 | 3 | 0.44 M | 0.61 / 2.40 | 159 / 305 / 658 | 1,215-1,531 |
| 8 threads, 60+0.6 | 3 | 2.06 M | 3.39 / 8.43 | 873 / 1,668 / 2,640 | 3,788-4,970 |
| 8 threads, 120+1 | 3 | 3.70 M | 6.17 / 17.84 | 1,572 / 3,125 / 4,928 | 6,868-7,817 |

A node with all that belongs to it: 272 to 287 bytes. Kept after a move: 8 to 29% of the nodes (medians of the rows).

Peaks at 120+1, game by game (the replays do not think alike, so single games differ by chance too):

| game | old, 4 threads | before, 4 | after, 4 | before, 8 | after, 8 |
|---|---|---|---|---|---|
| 0 | 4,466 | 3,983 | 3,038 | 6,868 | 4,126 |
| 1 | 5,877 | 5,308 | 3,791 | 7,817 | 4,954 |
| 2 | 6,769 | 4,450 | 3,872 | 7,090 | |
| 3 | 5,242 | 4,910 | 3,439 | | |

* After the change the peak is 0.40 to 0.44 GB above what the tree holds: nets and all the rest. Before, it was 1.3 to 2.9 GB above.
* The 10.9 GB of question 100 came up at 120+1 (scaled) with 4 threads, in the old threaded tree 4387a50. These four games do not reach it (at most 6.8 GB),
  and that engine has no counters, so **how much of the 10.9 GB was the copy is not measured**.
* Race detector on the new code, with the limit: 0 warnings, 8 tests passed.
* Speed, time after over time before, equal simulations: 1 thread 0.969 (1 game, all 10 searches alike); 4 threads 0.990 and 1.023; 8 threads 1.067 and 1.011.
  **Two games a row: 8 threads may be a few per cent slower. Open**, to be measured properly before a merge.
  (`speed2.py` also went three plies on each time, so no tree was ever kept there: these say nothing about the step after a move. `speed3.py` with `speed8.sh`
  goes two plies, 24 games, two builds of each engine in turns.)
