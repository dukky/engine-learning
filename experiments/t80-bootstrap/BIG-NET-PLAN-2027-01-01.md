# A fast net at every node, a bigger one at busy nodes (plan, 1 January 2027, before any of its games or trainings)

Goal, set by the owner: strong on one core, and better still with 4, 8 and more. The played policy net (rows-full-1024) stays at every node; a bigger net of the same kind is asked again at nodes with many visits.

## The answer

1. **Train rows-full-2048** (2.4 h of the card) under the rules of question 101. Expected loss 2.118 to 2.125 against 2.142. Alone it should be about level with the 1024 net on one thread at 10+0.1; its use is as the big one of a pair and as the test whether more search favours a bigger net.
2. **Before a 4096 net is trained or any pair is built, the ceiling test** (question 102). It needs no training and almost no new code, because the older one-thread tree can already change a node's policy at a given visit.
3. **My forecast is sober: +5 to +12 Elo for the policy at 16 visits, less 5 to 8 for its time.** Even odds that the pair is worth building. Reason: nodes with 9 or more visits carried only about half of the policy's worth (question 78, arm F).

## What is known

**How many evaluations the big net would make** (rows-full-1024, 30 positions, empty tree, mean of a search; `mcts_uci busy`):

| simulations | nodes that get a policy | 4 visits or more | **16 or more** | **64 or more** | 256 or more |
|---|---|---|---|---|---|
| 16,000 | 7,574 | 2,198 (29%) | 478 | 122 | 33 |
| 60,000 | 28,551 | 8,266 (29%) | 1,748 | 454 | 127 |
| 240,000 | 114,624 | 32,743 (29%) | 7,007 | 1,790 | 498 |
| 480,000 | 229,770 | 65,107 (28%) | 13,841 | 3,588 | 987 |

- **71% of the policies are left before the fourth visit** (57% was the figure in December, with other settings): the net at every node must be cheap.
- **The share of busy nodes does not grow with the search:** 2.9% of the simulations make a node with 16 visits, 0.75% one with 64, from 16,000 to 480,000. So the big net costs the same percentage at every clock and thread count. A bigger tree does not "use it more"; what may grow is what it is worth.

**Its time**, in % of a simulation's time of today's engine (a call at 2048 about 11 us, at 4096 18, at 8192 26, on a server with AVX2; from the stand-ins of `POLICY-PLAN-2026-12-31.md`, rows included), and in Elo at 1.5 a percent:

| big net | at 16 visits | at 64 visits |
|---|---|---|
| 2048 | 3.2% = 5 Elo | 0.8% = 1 Elo |
| 4096 | 5.2% = 8 Elo | 1.4% = 2 Elo |
| 8192 | 7.5% = 11 Elo | 2.0% = 3 Elo |

**Stand-ins for a better policy, held-out loss** (40,000 positions; the played net 2.1430 there): mean of it and rows-2048 2.1269; of it and policy-2048-xl 2.1240; **mean of all three 2.1166, 0.026 better**. With rows-full-2048 in it perhaps 0.035. That is about what a 4096 net might reach by itself (guess 0.02 to 0.05), so for the policy this
test is no ceiling but close to the real thing.

## Question 101: the full 2048 run

Against the **1024 net that is played**, not against policy-2048-xl. It replaces the "second try" of question 82: that question was decided by the 1024 net.

- **Training:** `rows-0101.sh full 2048`, data, seed and schedule as the 1024 run. Stopped at 200,000 steps if its loss is above **2.172** (the 1024 run had 2.1855 there).
- **Bar on loss: 2.125** (the 1024 net 2.142). Above it no games, no use in a pair, and no wider net is trained: then width has stopped paying.
- **Before games:** its order of units, the engine's own loss within 0.005 of the trainer's, its price per core with a null pair. Expected: 13% slower than the 1024 net, 18 Elo on one thread at 10+0.1.
- **Games,** all against the 1024 net, 95% intervals by pairs, one look each, new openings, faults as in question 82:

| arm | clock | games | where | asks |
|---|---|---|---|---|
| a | 10+0.1, one thread | 1,200 | GitHub, 1 h | is it the better single net? |
| b | 80+0.8, one thread | 600 | GitHub, 3 h on 12 runners | the same with 8 times the search |
| c | 10+0.1, 8 threads | 300 | a server with 8 real cores, one game at a time, about 4 h | does it hold for threads? |

- **Reading.** (a) lower end above 0: it becomes the played net. (b) less (a) is the trend, known to about +-20 Elo: **10 or more in favour of the 2048 net** is what the plan for many cores hopes for; under 0 the idea that more search favours the bigger net has no support. (c) is about +-23: it can only contradict (b), not replace it.
  If (a) is not won and (b) is (lower end above 0), the 2048 net is offered for long clocks and many threads, by the coordinator's decision.
- Expected: a -5 to +15, b 0 to +25.

## Question 102: the ceiling of a better answer at busy nodes

**Arms.** The played engine with a better answer, its time free, at nodes that reach K visits, against the same engine without. Equal simulations.

| arm | what the node gets at K visits | K | simulations | games |
|---|---|---|---|---|
| P16, P64 | policy: mean of the best three nets there are | 16, 64 | 16,000 | 4,000 each |
| P16L | the same | 16 | 128,000 | 1,500 |
| S16, S64 | policy: shares of visits of a search of its own, 2,000 and 8,000 simulations | 16, 64 | 16,000 | 600 each |
| V16, V64 | value: see below | 16, 64 | 16,000 | only if step 0 passes |
| PV16 | P16 and V16 together | 16 | 16,000 | only if both are open |

- **P** says what a net of the kind we can train would bring. **S** is the true ceiling: if even that is small, nothing of the kind can pay. It knows more than any net can, for it has searched, so a high S proves nothing.
- **Larger tree instead of 8 threads.** 128,000 simulations on one thread are the tree of 8 threads at the same clock. Threads change how the tree is filled, not what a node with 16 visits is. So P16L stands for 8 threads, and the 8-thread arm (P16 with `MCTS_THREADS=8` at 128,000) is played only if P16L passes: it needs a
  hook in the threaded tree, and there alone.
- **Step 0 for values, offline, no games.** A node with 16 or 64 visits has the mean of them already; the value of a bigger net is one more opinion, and it shares data and mistakes with ours. From the tree log (53,762 nodes at 64 visits, truth from searches 64 times as long; nodes at 16 visits are logged anew): by how much does the error of the
  mean fall when another value net's opinion is mixed in at its best weight, fitted on half of the games? Opinions: own-A (1024 wide), own-B-long, v1, each alone and all together. **Under 10% less squared error at both sizes: values are dropped without games.** The tree log found that 10 to 18% less error did not better the moves, and question 77
  reached +61 and +162 only with values as good as Lc0's nets', which no net of ours is.
  If it passes, V takes the value with that error and that weight, not a better one.

**Bars, by the score, with the lower end above 0:**

| result of P16 (or P64) | then |
|---|---|
| **P16 +12 or more, or P64 +8 or more** | a 4096 net is proposed for that K: by a third more loss than the stand-in's 0.026 it would bring some +16 (+11), less 8 (2) for its time |
| P16 +5 to +12, P64 +3 to +8 | no 4096 net. The pair is tried once with rows-full-2048, which then exists, on the clock |
| below that | closed for the policy, whatever S says |
| S16 and S64 both under +30 | closed at once, and P is not played |

- P16L 8 or more above P16: a sign that large trees gain more; then the threaded arm is worth its hook. Both are known to about +-7 and +-9, so less cannot be seen.
- Order: step 0 and S first (600 games each, under an hour), then P, then P16L.
- Cost: S about 6 runner hours, P16 and P64 28, P16L 35. All on GitHub; openings of their own.
- Expected: S16 +40 to +90, P16 +5 to +12, P64 +2 to +6, P16L as P16.

**Code.** None in the trees that are played (`fast.rs`, `crew.rs`, `gang.rs`). Policy arms: `MCTS_LATE` of the older one-thread tree (`MCTS_FAST=0`, both sides), with a list of nets for `MCTS_NET2` and a private search as a policy, both in the evaluator. Values, if they pass step 0: about 30 lines in that older tree (`mcts.rs`). **A real pair needs one thing
in the played trees:** a node that reaches K visits gets new priors, its visited moves keep their places, and the rest are ranked again; with one thread about 40 lines in `fast.rs`, with several in `crew.rs`. Nothing of that before the bars are met; then together with whoever holds those files.
`mcts_uci busy` reads the compact tree through one new read-only function in `fast.rs`; it stays on this branch.

## What would stop the whole line

rows-full-2048 above 2.125; or S under +30; or P16 under +5 and P64 under +3. Then the next step for many cores is not a bigger net.
