# Hybrids with Rustduck, rules written on 30 December before any game of them

The Monte Carlo search stays in charge: Rustduck (main, 86b59b1, threat net) is a child process that only scores
positions the tree asks about.

## `MCTS_VETO`: a last look at the tree's own candidates
After the search, Rustduck scores the chosen move and the next most visited ones (`MCTS_VETOK` in all, `MCTS_VETON`
nodes each). The choice stands unless another of them scores `MCTS_VETOT` centipawns better; then the move is the most
visited candidate within that margin of the best. Rustduck adds no move. Off by default.

**Offline screen** (`veto_screen.py`, `veto_rules.py`; a 4-core server; the repeated misses and controls of misses-RULES.md,
judge Rustduck at 400,000 nodes, which flatters a Rustduck check). Tree alone: right on 26 of 115 misses, wrong on 4 of
160 controls. Margin 100 cp:

| nodes, candidates | misses right | controls wrong | vetoes better / worse | ms a candidate |
|---|---|---|---|---|
| 2,000, 4 | 28 | 5 | 9 / 10 | - |
| 5,000, 4 | 32 | 3 | 11 / 5 | 7 |
| 20,000, 2 | 42 | 4 | 23 / 4 | 24 |
| 20,000, 4 | 43 | 3 | 27 / 5 | 24 |
| 80,000, 4 | 49 | 2 | 38 / 0 | - |

Price in time at 10+0.1 (about 210 ms a move, about 100 Elo per doubling): 20,000 x 2 is about 47 ms, -35 Elo;
5,000 x 4 about 28 ms, -20.

## Matches (workflow mcts-hybrid, one thread, both engines of a game on one core, openings-g.txt)
All against the same build with the switches off.
- **H1, ceiling:** 20,000 x 2, margin 100, 16,000 simulations a side (the check is free), 1,000 games, openings 0-499.
  The idea is real if the lower end of the 95% interval is at least +20 Elo; else it is closed whatever H2 and H3 say.
- **H2:** 20,000 x 2, margin 100, at 10+0.1, 1,600 games, openings 500-1299.
- **H3:** 5,000 x 4, margin 100, at 10+0.1, 1,600 games, openings 1300-2099.
- **Adoption:** the better of H2 and H3, if H1 passed, its lower end is above 0.500 and its centre at least +10 Elo.
  Two arms were tried, so a lower end within 3 Elo of zero is repeated on new openings (2100 on) before it counts.
  Else both stay off.

No other setting is tried on these blocks.

## Extensions inside the tree: why `MCTS_SUB` lost, and a ceiling test (written after the screen, before these games)

Measured on 14,800 nodes reaching 32 visits in searches of 60 openings (`MCTS_SUBLOG`): the small search scores a node
**+0.050** above the node's mean and **+0.054** above the static value of the same net (Rustduck at 2,000 nodes: +0.053
and +0.060), while static value and mean agree on average (-0.005). The best root moves usually differ by about 0.02.
`MCTS_SUB` replaced the mean by the search value, so every move that earned 32 visits lost about 0.05 against its less
visited brothers. It also threw away our value net's part of the mean.

Offline screen (same positions as above; repaired of 116, controls wrong of 163; none: 26, 4): probe 300 replace 44, 6;
Rustduck 2,000 replace 63, 2; difference from static only, 0.2 and more: probe 300 44, 10; Rustduck 500 50, 12; Rustduck
2,000 58, 8 (no threshold 67, 8). The screen rated `MCTS_SUB` +16 and games rated it -80, so it decides nothing here.

- **H4a:** `MCTS_SUB=2000` by Rustduck at 32 visits, difference from static less 0.06, applied from 0.2 on; 16,000
  simulations a side (its time free), 600 games. Real if the lower end is at least +20 Elo; cannot adopt anything.
- **H4b** (does the explanation hold?): the old probe at 300 nodes, replacing as before but less 0.05; 16,000
  simulations, 600 games. Question 58 was -80 [-95, -66] without the correction; an interval wholly above -40 says the
  bias was the larger part.

# Results (30 December, run 52808251831; 56 jobs, no time loss, hang or illegal move)

Against the same build with the switches off:

| match | games | score | Elo | positions a move, with / without |
|---|---|---|---|---|
| H1 veto 20,000 x 2, time free | 1,000 | 0.5490 [0.5356, 0.5624] | **+34 [+25, +44]** | 7,741 / 7,831 |
| H2 veto 20,000 x 2, 10+0.1 | 1,600 | 0.4947 [0.4843, 0.5050] | **-4 [-11, +3]** | 58,820 / 65,860 |
| H3 veto 5,000 x 4, 10+0.1 | 1,600 | 0.4700 [0.4597, 0.4803] | **-21 [-28, -14]** | 59,327 / 61,927 |
| H4a Rustduck in the tree, corrected, time free | 600 | 0.4733 [0.4479, 0.4988] | **-19 [-36, -1]** | 7,998 / 8,302 |
| H4b old probe, bias taken off, time free | 600 | 0.4350 [0.4098, 0.4602] | **-45 [-63, -28]** | 8,224 / 8,261 |

- **The veto is real but not worth its time.** H1 passes its bar; neither timed arm does. Both switches stay off.
- H3 lost more than its time can explain (4% fewer positions): a 5,000-node check vetoes good moves.
- **H4a fails its bar:** closed, although its search is good and its time was free.
- **H4b:** -45 against question 58's -80 (other openings). The bias was a real part of that loss; the bar for "the larger
  part" (interval wholly above -40) is not met.
