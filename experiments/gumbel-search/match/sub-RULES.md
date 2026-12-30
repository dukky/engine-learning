# The small search at nodes with many visits (`MCTS_SUB`), rules written on 30 December before any search of it

When a node reaches `MCTS_SUBAT` visits, a small alpha-beta of our own (`src/probe.rs`, about `MCTS_SUB` nodes) scores it
and the node's mean moves `MCTS_SUBW` of the way to that score, the means above with it. Off by default.

**Offline screen** (`match/sub_screen.py`): the 116 repeated misses and 163 controls of `misses-RULES.md`, 60,000
simulations each, judge Rustduck at 400,000 nodes. Settings, no others: nodes 100, 300, 1000 with weight 1 and 0.5 (at 32
visits); 300 nodes, weight 1, at 16 and at 128 visits; and the engine without it. *Gain* of a setting = positions repaired
minus controls newly wrong against the engine without it. Time per search is reported. To games goes the setting with the
largest gain among those whose search takes at most 1.35 times as long as without it, if that gain is 10 positions or
more; else no games. The positions flatter the idea (they are where the engine failed), so the screen only chooses.

**Games** (question 58): 10+0.1, one thread, the chosen setting against the same build without it, 1,600 games on new
openings, on the clock so the small searches pay for their time. **Adopted only if the lower end of the 95% interval is
above 0.500**; else it stays off. No second setting is tried in games on the same block.

## Result of the screen (30 December): no setting goes to the adoption match

Against the engine without it (26 of 116 repaired, 4 of 163 controls wrong, 491 ms a search; five settings at a time on a rented server with 6 vCPU, so
times are rough):

| nodes, weight, at | repaired | controls wrong | gain | time |
|---|---|---|---|---|
| 100, 1, 32 | 31 | 7 | +2 | 1.32x |
| 100, 0.5, 32 | 35 | 5 | +8 | 1.32x |
| 300, 1, 32 | 44 | 6 | +16 | 1.82x |
| 300, 0.5, 32 | 38 | 7 | +9 | 1.78x |
| 1000, 1, 32 | 53 | 6 | +25 | 3.50x |
| 1000, 0.5, 32 | 42 | 2 | +18 | 3.33x |
| 300, 1, 16 | 42 | 6 | +14 | 2.63x |
| 300, 1, 128 | 37 | 8 | +7 | 1.22x |

Within 1.35x the largest gain is 8, under the 10 asked. **Question 58's timed match is not played; `MCTS_SUB` stays off.**

## Ceiling test (written after the screen, before any game): does it help when its time is free?

The work was asked to be tried in games, and the screen's time limit hides whether the idea itself wins. Question 58b: 300 nodes, weight 1, at
32 visits, at 16,000 simulations (the small searches are free), 920 games against the head (all the fresh openings left in `openings-e.txt`). **It cannot adopt anything.** If the lower end is
+20 Elo or more, making the small search 2 to 3 times cheaper (it takes about 550 ns a node) is worth doing, with a new registered match
afterwards; else the idea is closed.

## Result of question 58 (30 December, run 52711639613): closed

300 nodes at 32 visits with its time free, 920 games against none: **-80 [-95, -66]** (+93 =525 -302). The lower end had to be +20. The small search
makes the engine weaker even when it costs nothing: `MCTS_SUB` is closed. Question 59 in the same run, a penalty on moves that lose material:
0.5 **-13 [-22, -3]**, 1.0 **-39 [-50, -29]** (1,000 games each): no gain from adding what static exchange knows as a penalty.
