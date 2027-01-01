# A fast net at every node, a bigger one at busy nodes (plan, 1 January 2027, before any of its games or trainings)

Goal, set by the owner: strong on one core, and better still with 4, 8 and more. The played policy net (rows-full-1024) stays at every node; a bigger net of the same kind is asked again at nodes with many visits.

## The answer

1. **Train rows-full-2048** (2.4 h of the card) under the rules of question 101. Expected loss 2.118 to 2.125 against 2.142. At that loss it is 4 to 8 Elo *weaker* than the 1024 net by itself on one thread, for it is slower: its use is as the big one of a pair. Only at 2.115 or less is it played as a single net.
2. **Before a 4096 net is trained or any pair is built, the ceiling test** (question 102). It needs no training and almost no new code, because the older one-thread tree can already change a node's policy at a given visit.
3. **My forecast is sober: +2 to +10 Elo for the policy at 16 visits, less 5 to 8 for its time;** one chance in four that the pair is worth building. Nodes with 9 or more visits carried only about half of the policy's worth (question 78, arm F), and a mean of two nets with 0.020 less loss brought +3 [-8, +15] at *every* node (arm A).
4. **The training target does not bury the strong replies that lose us games; the net does, and seldom.** See "Buried replies". Nor does the search leave them out: it visits them and judges them bad. Flatter priors or a better policy at busy nodes did not bring them back (question 103). No value net we have sees them at first sight either; a search does. So what helps is looking ahead at the node, not another net.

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
- **Bar on loss: 2.125** (the 1024 net 2.142). It was 2.120 while this net would have been a second try at question 82, against policy-2048-xl; that reason is gone, and 2.125 is set before the training. Above it no games, no use in a pair, and no wider net is trained: then width has stopped paying.
- **Before games:** its order of units, the engine's own loss within 0.005 of the trainer's, its price per core with a null pair. Expected: 13% slower than the 1024 net, 18 Elo on one thread at 10+0.1.
- **What a loss is worth, by our own rates** (6.0 [4.6, 7.4] Elo per 0.01; 18 Elo for the time): 2.125 is about -8 Elo for a single net on one thread at 10+0.1, 2.118 -4, **2.112 level** (2.103 to 2.119 within the error of the rate). So the bar of 2.125 is not a bar for a better single net, and the loss decides what the net is for:

| loss at the end | what it is for | matches |
|---|---|---|
| above 2.125 | nothing | none |
| **2.115 to 2.125** | **only the big one of a pair** (N16 of question 102) | none of its own; (b) only if the coordinator wants to know about long clocks |
| **2.115 or less** | perhaps the played net too | (a), (b), (c) |

- **Games,** all against the 1024 net, 95% intervals by pairs, one look each, new openings, faults as in question 82:

| match | clock | games | where | its role |
|---|---|---|---|---|
| **a** | 10+0.1, one thread | 1,200 | GitHub, 1 h | **the only one that decides:** the 2048 net becomes the played net if and only if the lower end of its interval is above 0 |
| b | 80+0.8, one thread | 600 | GitHub, 3 h on 12 runners | a hint whether more search favours the bigger net; adopts nothing |
| c | 10+0.1, 8 threads | 300 | a server with 8 real cores, one game at a time, about 4 h | a check of (b) with threads; adopts nothing |

- **One decision, so no correction for three matches.** A good (b) or (c) after a failed (a) changes nothing by itself; it may be the reason for a new question, with new openings and a bar of its own.
- **(b) less (a) is known only to +-20 Elo.** A difference of 10 or more is a hint that more search favours the bigger net, not a finding; only beyond 20 would it be separated from 0. (c) has +-23 of its own.
- Expected: a loss of 2.118 to 2.125, so most likely no match (a) at all; if the loss is 2.110 to 2.115, (a) -2 to +2.

## Question 102: the ceiling of a better answer at busy nodes

**Arms.** The played engine with a better answer, its time free, at nodes that reach K visits, against the same engine without. Equal simulations.

| arm | what the node gets at K visits | K | simulations | games |
|---|---|---|---|---|
| P16, P64 | policy: mean of the best three nets there are | 16, 64 | 16,000 | 4,000 each |
| N16 | policy: rows-full-2048 alone, if question 101 passes its bar on loss | 16 | 16,000 | 4,000 |
| P16L | the better of P16 and N16 | 16 | 128,000 | 1,500 |
| S16, S64 | policy: shares of visits of a search of its own, 2,000 and 8,000 simulations | 16, 64 | 16,000 | 600 each |
| V16, V64 | value: see below | 16, 64 | 16,000 | only if step 0 passes |
| PV16 | P16 and V16 together | 16 | 16,000 | only if both are open |

- **P** says what a net of the kind we can train would bring. **S** is the true ceiling: if even that is small, nothing of the kind can pay. It knows more than any net can, for it has searched, so a high S proves nothing.
- **N16 is there because means may flatter:** they gain loss by blurring, and arm A of question 78 gained almost no Elo from it. N16 is a real net. Where P16 and N16 disagree, N16 counts.
- **Larger tree instead of 8 threads.** 128,000 simulations on one thread are the tree of 8 threads at the same clock. Threads change how the tree is filled, not what a node with 16 visits is. **The limit of this:** one thread has no collisions, no virtual losses and no waiting, and every answer is there before the next simulation; so it is a friendly stand-in, and 8 threads will get less than P16L says, not more. So P16L stands for 8 threads, and the 8-thread arm (P16 with `MCTS_THREADS=8` at 128,000) is played only if P16L passes: it needs a
  hook in the threaded tree, and there alone.
- **Step 0 for values, offline, no games.** A node with 16 or 64 visits has the mean of them already; the value of a bigger net is one more opinion, and it shares data and mistakes with ours. From the tree log (53,762 nodes at 64 visits, truth from searches 64 times as long; nodes at 16 visits are logged anew): by how much does the error of the
  mean fall when another value net's opinion is mixed in at its best weight, fitted on half of the games? And on the 22 buried moves of question 103: how many does it put above the move we chose? Opinions: own-A (1024 wide), own-B-long, v1, each alone and all together. **Under 10% less squared error at both sizes: values are dropped without games.** The tree log found that 10 to 18% less error did not better the moves, and question 77
  reached +61 and +162 only with values as good as Lc0's nets', which no net of ours is.
  If it passes, V takes the value with that error and that weight, not a better one.

**Bars, by the score, with the lower end above 0:**

| result of P16 or N16 (or P64) | then |
|---|---|
| **P16 +12 or more, or P64 +8 or more** | a 4096 net is proposed for that K: by a third more loss than the stand-in's 0.026 it would bring some +16 (+11), less 8 (2) for its time |
| P16 +5 to +12, P64 +3 to +8 | no 4096 net. The pair is tried once with rows-full-2048, which then exists, on the clock |
| below that | closed for the policy, whatever S says |
| S16 and S64 both under +30 | closed at once, and P is not played |

- P16L 8 or more above P16: a sign that large trees gain more; then the threaded arm is worth its hook. Both are known to about +-7 and +-9, so less cannot be seen.
- Order: the position screen of question 103 with the same stand-ins, step 0 and S (600 games each, under an hour), then P and N, then P16L.
- Cost: S about 6 runner hours, P16, P64 and N16 42, P16L 35. All on GitHub; openings of their own.
- Expected: S16 +40 to +90, P16 and N16 +2 to +10, P64 0 to +5, P16L as P16.

**Code.** None in the trees that are played (`fast.rs`, `crew.rs`, `gang.rs`). Policy arms: `MCTS_LATE` of the older one-thread tree (`MCTS_FAST=0`, both sides), with a list of nets for `MCTS_NET2` and a private search as a policy, both in the evaluator. Values, if they pass step 0: about 30 lines in that older tree (`mcts.rs`). **A real pair needs one thing
in the played trees:** a node that reaches K visits gets new priors, its visited moves keep their places, and the rest are ranked again; with one thread about 40 lines in `fast.rs`, with several in `crew.rs`. Nothing of that before the bars are met; then together with whoever holds those files.
`mcts_uci busy` reads the compact tree through one new read-only function in `fast.rs`; it stays on this branch.

## Buried replies

Prompted by the lost games of the thread study: most went by one move, and the strong reply had under 4% of the visits. Measured on 19,841 held-out T80 positions (every tenth; the priors as played, with `MCTS_PTEMP` and the check bonus; `mcts_uci priors`), judge Rustduck at 200,000 nodes.

**Does the target bury them? No.** A move without hope has 0.2% of T80's visits, so the target could bury. But of 2,544 positions judged, 414 had a best move at least 0.10 of a point (of 1) better than our net's first choice; T80 gave that move 73% of its visits in the median, and under 2% in only some 1% of the cases. T80's own first move was that much worse than the
judge's in 23 of 2,544 positions (0.9%), and in two of those the better move had under 2%.
**Does the net? Seldom, and then it is the net's own mistake.** Of the same 414 moves, 10 had a prior under 2% in the 1024 net, 13 each in the short 2048 run and policy-2048-xl, 5 in the mean of three. So about 0.4% of all positions; in 8 or 9 of the 10 T80 had the move right.

What follows:

- **Loss and target stay.** A move with most of the visits and a prior under 2% already costs the cross entropy 3 to 4 nats, the most of all mistakes. A net that knows more is the cure, not a heavier weight. If a try is wanted later: 100,000 steps with such positions weighted double (20 minutes of the card); pass if the share of T80 first moves
  under 2% of prior falls by a quarter and the loss rises by less than 0.003.
- **The priors are flat already.** The tuned temperature gives a hopeless move 0.4 to 1.4%, three to five times what the net itself says, and `MCTS_CGROW` makes exploration grow with visits. A reply with under 1% of the visits has therefore usually been visited, and its *value* looked bad: then neither floor nor net helps, only a deeper look.
  The prior probe (question 11, +5 [-6, +15]) points the same way.
- **These are root positions of Lc0's games, not replies to our mistakes.** The file of question 96 is the real test; this set is for numbers.
- **Looked at after the bars were set (1 January): the buried move is visited, and it looks bad.** 50 held-out positions in which the net gives under 2% to the move that both T80 and the judge (1,000,000 nodes) put first, by 0.10 or more; and 490 taken at random. A fresh search of the played engine, at the root:

| | buried: finds the move (of 50) | its share under 4% | at random: the judge's move (of 490), against played |
|---|---|---|---|
| played, 1,000 simulations | 17 | 25 | 277 |
| **played, 16,000** | **28** | 18 | **323** |
| played, 128,000 | 35 | 13 | |
| W 1.3, 16,000 | 29 (finds 1, loses 0) | 15 | 316 (finds 1, loses 8) |
| W 1.6, 16,000 | 29 (finds 1, loses 0) | 16 | 313 (finds 3, loses 13) |
| mean of two nets at every node, 16,000 | 26 (finds 0, loses 2) | 18 | 329 (finds 27, loses 21) |

  **Of the 22 missed at 16,000 none was unvisited,** and 21 had a worse value than the move chosen (by 0.22 of the scale from -1 to 1 in the median).
- The 2048 run reports the same figure (T80's first move under 2% of prior: 1.08% for the 1024 net, 1.04% for the short 2048 run, 0.80% for the mean of three).

## Question 103: bringing a buried move back

All in the older one-thread tree, both sides, equal simulations; nothing in `fast.rs` or `crew.rs`.

| | what happens at a node | settings tried |
|---|---|---|
| W | at K visits its priors are made flatter: temperature times s | K 256, s 1.3 and 1.6 |
| F | at K visits no prior is below f | K 256, f 1% and 2% |
| D | the better policy is asked when the mean of the node's visits and its own first value differ by d or more, from 16 visits on | d such that 10% and 25% of the nodes with 16 visits ask |
| P, N | the better policy at 16 visits (question 102) | |
| S | the ceiling (question 102) | |

**Step 1, positions, no games.** Two sets: (i) the held-out positions in which the judge's move is at least 0.10 of a point better than the net's first choice and has a prior under 2%; (ii) the replies of question 96, mistakes and controls apart. For each: does a search of 1,000, 16,000 and 128,000 simulations choose the move, and its share of the visits. And
1,000 positions in which the played engine already chooses the judge's move, to see what is lost.

- **On to games:** in set (ii), mistakes, the strong reply gets 4% of the visits or more in at least **a quarter** of the cases that have less today (16,000 simulations), set (i) points the same way, and at most **1%** of the right choices are lost. At most two of W, F and D go on, the best of each kind.
- First look at the played engine: in how many cases was the move visited, and what was its value? **If more than half of the buried replies were visited and judged bad, W and F are dropped at once:** then it is a matter of value, and the answer is a search at the node (S), not a prior.

Before that, a look at the root alone, where a busy node can be had without new code: set (i) from the 1% of held-out positions in which T80's first move has a prior under 2% and the judge agrees with it; the played engine, the same with flatter priors at the root (`MCTS_RPTEMP` 1.75 times 1.3 and 1.6: W), and with the mean of
two nets at every node (`MCTS_NET2`: more than P). W passes this look if it finds a quarter of what the played engine misses at 16,000 simulations, and loses at most 1% of the right choices.

**Result of that look: W fails** (1 of 22 found where a quarter was asked; 2.5% and 4.0% of the right choices lost where 1% was allowed), **and F falls with it** under the rule on visited moves. The better policy finds none of them either, so **D is not worth its code**. This is set (i), at the root, in positions of Lc0's games. Set (ii) can overturn it: if
question 96 finds more than half of its overlooked replies *unvisited*, W and F come back. Its table has the visits already, so that costs nothing. Until then no code is written for this question.

**This question stays open until question 96 has reported.**

### Would another value net judge them right? No (1 January, no games)

Each pair: the position after the right move and after the wrong one, both after their best captures, as the engine values a leaf. Truth: Rustduck, 1,000,000 nodes after each. Three sets: the buried moves our search **missed** at 16,000 simulations (22; in 4 of them the move it chose was nearly as good, so **18** count), those it
**found** (28), and an **open** set of 350 pairs, chosen only because the policy net's first move was worse by 0.10 or more: no value had a say in that, so there the nets compare fairly (in the first two sets our own value is at a disadvantage, since its mistakes helped to choose them).

| right move above the wrong one | missed, of 18 | found, of 28 | open, of 350 |
|---|---|---|---|
| today's value (Rustduck's net of 28 December with own-K186) | 4 | 11 | 218 = 62.3% +-2.6 |
| that net alone | 3 | 12 | 63.4% |
| own-B, own-A, without Rustduck's net | 5, 4 | 10, 10 | 38.9%, 39.7% |
| Rustduck's net of 31 December (blended labels) | 3 | 15 | 62.6% |
| 1/10 nets with pawn pairs, two seeds | 4, 3 | 13, 13 | 63.7%, 63.7% |
| their controls without, two seeds | 3, 3 | 14, 16 | 64.0%, 63.1% |
| means of two: full nets; pawn pairs; controls | 3; 3; 4 | 15; 14; 14 | 63.4%; 62.6%; 64.0% |
| **search of 1,000 nodes (Rustduck)** | **6** | 23 | **88.9%** |
| **search of 10,000 nodes** | **10** | 28 | **97.7%** |

- **No net we have sees these moves at first sight, and none is better than another at it** (all with Rustduck's columns within 62 to 64%). Width, labels, pawn pairs and averaging change nothing here. The set cannot tell small differences between nets (+-2.6), but a net that cured this would show.
- **What is missing is looking ahead.** Of the 132 open pairs our value gets wrong, 1,000 nodes put 105 right and 10,000 nodes 128. (The judge is the same engine with more nodes, which flatters these two lines.)
- **The point of the missed moves comes 3 to 5 plies later.** Along the judge's line our own value is above that of the wrong move in 6 of 18 after the move itself, 10 after two more plies, 13 after four. So the value would come right if the tree went there; it does not, because first sight is bad and the prior is low.
- **What they have in common: quiet moves with the queens on.** 17 of the 18 take nothing, and in none does the best reply take the moved piece, so they are not sacrifices of that piece. Queens are off in 1 of 18 (47% in the open set), and no more of them than elsewhere land near the king (3 of 18, 15% in the open set). In 6 the right move wins where the wrong one does not, in 3 it holds where the
  wrong one loses. By eye: preparing moves of an attack, pawn pushes, retreats that keep everything covered; no fortress. The found ones are alike in most of this, so it describes what the *policy* buries rather than what the value lacks.

**What follows.** No value net is trained for this. Of question 102, S (a real search of its own at the node) becomes the arm that matters for buried replies, and it must be big: 1,000 nodes find 6 of 18, 10,000 find 10. Question 58 (300 nodes at nodes with 32 visits: weaker, its time free) fits that. The rest of step 0 of question 102, the mean of values at
nodes with 16 and 64 visits, is not done by this.

**Step 2, games** (only for what set (ii) brings back)**:** 16,000 simulations, 2,000 games each, then 800 at 128,000, since the losses were seen at long clocks. On to the clock if the score is **+5 or more** in the first with the second not below 0; closed below 0 in either. Adopted only at 10+0.1 and at a long clock, with the lower end above 0 in the two together.


## What would stop the whole line

rows-full-2048 above 2.125; or S under +30; or P16 under +5 and P64 under +3. Then the next step for many cores is not a bigger net.
