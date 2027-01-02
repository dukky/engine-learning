# A fast net at every node, a bigger one at busy nodes (plan, 1 January 2027, before any of its games or trainings)

Goal, set by the owner: strong on one core, and better still with 4, 8 and more. The played policy net (rows-full-1024) stays at every node; a bigger net of the same kind is asked again at nodes with many visits.

## The answer

1. **Train rows-full-2048** (2.4 h of the card) under the rules of question 101. Expected loss 2.118 to 2.125 against 2.142. At that loss it is 4 to 8 Elo *weaker* than the 1024 net by itself on one thread, for it is slower: its use is as the big one of a pair. Only at 2.115 or less is it played as a single net.
2. **Before a 4096 net is trained or any pair is built, the ceiling test** (question 102). It needs no training and almost no new code, because the older one-thread tree can already change a node's policy at a given visit.
3. **My forecast is sober: +2 to +10 Elo for the policy at 16 visits, less 5 to 8 for its time;** one chance in four that the pair is worth building. Nodes with 9 or more visits carried only about half of the policy's worth (question 78, arm F), and a mean of two nets with 0.020 less loss brought +3 [-8, +15] at *every* node (arm A).
4. **The training target does not bury the strong replies that lose us games; the net does, and seldom.** See "Buried replies". Nor does the search leave them out: it visits them and judges them bad. Flatter priors or a better policy at busy nodes did not bring them back (question 103). No value net we have sees them at first sight either; a search does. So what helps is looking ahead at the node, not another net.

5. **Corrected on 1 January, 15:45 UTC, after question 102's games. All three value arms failed, and with them the yardstick I had used.** Passing up the best move: **-133**; half of it: -15; no correction net: **-111**. Offline the first had 20% less error and the third looked like a repair after our mistakes. So "error against an alpha-beta judge" does
   not say what a value is worth to this search, and what I concluded from it is taken back: **that no bigger or better value net is worth training is open again**, and the correction net, which I had under suspicion, is worth some 110 Elo at equal simulations. Value nets are judged by games.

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

## Question 102: the value first

### Where the error sits (offline, 1 January, no games)

Positions right after a move; for the side that made it, our value less the truth (1,000,000 nodes of Rustduck), in points of 100; mean, and root of the mean square. **Mistakes** (47) and **controls** (94) are those of question 96. **Open**: 700 positions after the right and the wrong moves of question 103's open set. **Random**: 2,544 held-out
T80 positions, truth 200,000 nodes. The mistakes were chosen *because* our value was too friendly there, so that column flatters every other judge; open and random are fair.

| value | mistakes | controls | open | random |
|---|---|---|---|---|
| **leaf as played** (Rustduck's net of 28 December, own-K186, best captures) | **+31.6**, 34.3 | +6.9, 12.2 | +12.7, 25.0 | +2.7, 11.2 |
| Rustduck's net alone, best captures | +21.9, 29.5 | +3.4, 13.6 | +7.7, 24.0 | +0.4, 11.7 |
| its net of 31 December; mean of the two | +22.4, 30.0; +22.1, 29.7 | 13.6; 13.5 | 24.0; 24.1 | 11.5; 11.5 |
| 1/10 net; two with pawn pairs, mean | +22.5, 29.9; +22.3, 29.2 | 14.2; 14.6 | 23.9; 24.0 | 12.0; 11.8 |
| Rustduck, depth 1 (some 40 nodes, real quiescence) | +17.8, 22.9 | +0.3, 12.9 | +2.2, 18.0 | |
| Rustduck, 1,000 nodes | +18.7, 24.1 | +2.9, 10.9 | +2.2, 13.7 | |
| Rustduck, 10,000 nodes | +20.2, 25.5 | +2.2, 8.3 | +1.2, 9.0 | |
| Rustduck, 100,000 nodes | +10.9, 16.2 | +1.0, 4.8 | +0.8, 5.5 | |
| our tree, 1,000 simulations | +32.7, 34.4 | +5.2, 8.8 | +5.3, 14.5 | -1.1, 8.7 |
| our tree, 16,000 | +30.7, 32.4 | +4.4, 7.4 | +4.3, 12.6 | -0.8, 7.9 |
| our tree, 100,000 | +27.0, 28.5 | +3.9, 6.9 | | |

(Random, trees: at the root, for the side to move. Of 841 searches of 100 nodes 265 gave no score, so that line is left out.)

- **It is not "Rustduck's net is right and our search spoils it".** That net alone is 22 points too friendly too; own-K186 adds 10. And Rustduck's own search needs more than 10,000 nodes: until then it is 18 to 20 points off at the same positions. These are deep tactics, and partly the way the mistakes were picked.
- **Size, labels, pawn pairs or the mean of two nets change nothing** (all within half a point). (The conclusion drawn here, no bigger value net, was taken back after the games below.)
- **Where nobody picked, our tree is not bad:** 1,000 simulations are about as good as 1,000 nodes of Rustduck (open 14.5 against 13.7, controls 8.8 against 10.9); 16,000 are behind 10,000 nodes in the sharp set (12.6 against 9.0) and level in the quiet one.
- **own-K186 leans to the side that has just moved** (+5.7 on random positions; +2.7 in the mix). A constant against it betters the leaf, but in whole trees of 4,000 simulations the error grows (8.28 to 8.38 and 8.51) and the judge's move is found less often (1,597 to 1,593 and 1,563 of 2,544): both sides' leaves cancel it. Closed without a game.

### Averaging: the same tree, backed up by other rules

`mcts_uci backed`: one search, its values passed up again. Error at the root as above; "finds": the move that is best by that value is the judge's (random positions; among moves with a fifth of the top one's visits).

| rule, 16,000 simulations | mistakes | open | random | finds, of 2,544 | reply above our favourite, of 67 |
|---|---|---|---|---|---|
| mean (played) | +30.7, 32.4 | 12.6 | 7.88 | 1,597 | 8 |
| **best move from 16 visits on** | +27.0, 29.2 | **11.1** | **7.01** | **1,644** | 14 |
| best move from 64 visits on | +28.0, 30.1 | 11.5 | 7.29 | 1,607 | 12 |
| best move everywhere | +26.9, 29.2 | 10.8 | 6.93 | 1,648 | 18 |
| half best, half mean, from 16 | +29.5, 31.5 | 11.9 | 7.55 | 1,603 | 7 |
| most visited move, as it is chosen today | | | | 1,659 | 4 |

- **Averaging is 4 of the 31 points after mistakes.** It does not explain them.
- **But on fair positions the best move from 16 visits on has 21% less squared error** (20% at 1,000 and at 4,000 simulations); with 1,000 simulations (7.76) it is as good as the mean with 16,000 (7.88).
- Two warnings. The judge is an alpha-beta engine, which passes up the best move itself. And picking the final move by such a value is no better than picking the most visited one (1,644 against 1,659), so a gain must come from *steering* the search. The tree log found once already that 10 to 18% less error did not better the moves.

### What may a better value cost?

Busy nodes per simulation: 2.9% reach 16 visits, 0.75% reach 64, 0.21% reach 256. A node of Rustduck's search takes about 0.3 of a simulation (desktop: 0.9 against 3.0 us). For 10% of the time, about 15 Elo:

| at | time for a node | that is | 1,000 nodes of search there would cost |
|---|---|---|---|
| 16 visits | 3.4 simulations | 11 nodes, or a net of 37 us (a server with every core in use) | 9 times the time of the search |
| 64 visits | 13 | 45 nodes | 2.3 times |
| 256 visits | 48 | 160 nodes | 63% more, 70 Elo |

**So a search at busy nodes that is good enough (1,000 nodes and more) cannot be paid for below 1,000 visits,** and what can be paid for was tried: 100 nodes at *every* leaf +57 (question 37, its time free), 300 nodes at 32 visits -80 (question 58, its time free), a mean of 1,000 to 7,500 simulations from 256 visits on +61 (question 77, its time free). The
rule for passing values up costs next to nothing.

### The value arms and their bars (rewritten 1 January, before any game; the coordinator added N0)

Each against the same engine without the change: 16,000 simulations, one thread, 2,000 games, the same 1,000 openings for all three (`openings-r.txt`, new). Request `ci-opponents-q102.json`, ten runners.

| arm | what changes | both sides |
|---|---|---|
| **B16** | a node with 16 visits or more passes its best move's value up, not the mean. Best is the highest value among moves with a twentieth of the visits, two at least, that are not proven lost (`MCTS_BEST=-1 MCTS_BESTK=16`) | the older one-thread tree (`MCTS_FAST=0`) |
| **B16h** | half of that, half the mean (`MCTS_BEST=-0.5`) | the same |
| **N0** | **no correction net:** the value is Rustduck's net alone (`MCTS_VALUE=1`) | the compact tree, as played |

**An earlier result that speaks against B, found before these games:** question 40 (29 December, 600 games an arm) leaned towards the *most visited* move from about 50 visits on and lost: -15 [-27, -3] at a quarter, -8 [-20, +4] at a half. This rule is another one (offline the most visited move's value has 3.4 times the squared error of the best move's: 12.8
against 7.0), but it lowers my odds from one in four to about one in seven.

**One look, when all 6,000 games are in.** 95% intervals by pairs of games.

- **B16, B16h:** goes on at **+10 or more with the lower end above 0**. Both under 0: the mean stays, closed. One of them between 0 and +10: no second try unless the coordinator asks for it (exploration was tuned for the mean).
- **N0:** it is simpler and faster, so **level is enough: a score of -3 or better goes on.** Below that the correction net stays, and the games are read for where it earns its place (next paragraph).
- **Three arms, one confirmation.** The best of three flatters itself, so nothing is adopted from these games. Only one goes on: of those past their bar the one with the highest score (N0 counts with the speed it saves, 1.5 Elo a percent, measured before). It plays **10+0.1, 2,000 games on `openings-s.txt`** (new, for nothing else):
  adopted if the lower end is above 0; N0 also at a score of 0 or better, being the simpler engine. Then 600 games at 80+0.8 (`openings-u.txt`) as a check: if that score is below -5, the coordinator decides. If B and N0 both pass their bars, the second is asked again on top of the first, as a new question.
  B has to be built into the compact tree before its match on the clock; the thread study's new layout keeps a move's counts beside its siblings', which makes the rule cheap there. I tell them if it wins.
- Whole and clean as in question 82 (`match/complete.py openings-r.txt`, for each arm by itself): 2,000 games an arm, each opening twice, at most 1% faults on a side. A shard that fails for a reason outside the games is played again whole.
- **Expected:** B16 -25 to +10, B16h -12 to +8, N0 -20 to +5.
- N0 plays at a disadvantage that is not the net's fault: Rustduck's net alone gives larger values (after 1. e4 c5 2. Nf3 d6: 0.19 against 0.12), and exploration was tuned for the mix. If it lies between -20 and -3, the coordinator may ask for one more try with `MCTS_NNUE_SCALE` raised until the mean size of the values is that of the mix, as a
  question of its own on new openings.

- **From the review, before the start:** the B arms and their base play the older tree, which does not know `MCTS_QUICK` (on by itself in the engine as played), so their result is about an engine a little different from today's; the winner is therefore confirmed on today's engine, with everything on. And N0, adopted at a score of 0 or better, is adopted *for its
  simplicity*, knowing that the match leaves an error of about 9 Elo either way. `MCTS_BEST` is never combined with `MCTS_GRAPH`: there a node has several parents and its value is not its own.

**If the correction net still gains, where?** Set down now, read afterwards, adopts nothing: N0's games by phase (pieces left at move 30), by openings with queens off early, and by the kind of loss. Offline on the 2,544 random positions it corrects Rustduck's net well where it is the *more pessimistic* of the two about the side that has just moved (by 10 points or more:
error +9.0 becomes +0.4) and overshoots where it is the more friendly one (-4.3 becomes +5.0). So two things could follow, each a question of its own: to let it speak only downwards, or to train it again on today's net with sharp and lost-looking positions among its data.

**V64, the ceiling,** comes after these, with low odds: at 64 visits the node gets the mean of a search of its own with 1,000 simulations, its time free (`MCTS_VORACLE` of question 77), 400 games; +60 or more: a cheaper judge is worth a thought, with the table above as its budget; less: searches at busy nodes are closed for good.

Trial on our own machine after the bars were written and before the start, 8 games an arm on the first four openings, to see that they run: 2.5, 3 and 2 points for B16, B16h and N0. It says nothing about strength (+-350 Elo and more) and changed nothing; the same games will be played again in the match and count there. N0 searches about 7% faster (four measurements between
1 and 13%, a busy machine), which is some 10 Elo.

Cost: three arms about 15 runner hours. Code: the rule is in `mcts.rs` alone (`Node::leaned`, tested against a recount of the whole tree); the played trees refuse `MCTS_BEST` as before and are not touched. `mcts_uci backed` reads the compact tree through one read-only function in `fast.rs`, on this branch only.

### Result of the three value arms (1 January 2027, run 53154172360, 6,000 games, each arm whole and clean, no faults)

| arm | score | Elo | won, drawn, lost | rule |
|---|---|---|---|---|
| B16, best move from 16 visits on | 0.3177 [0.3067, 0.3288] | **-133 [-142, -124]** | 151, 969, 880 | closed |
| B16h, half of it | 0.4783 [0.4656, 0.4909] | **-15 [-24, -6]** | 431, 1051, 518 | closed |
| N0, no correction net | 0.3458 [0.3323, 0.3592] | **-111 [-121, -101]** | 267, 849, 884 | the correction net stays; under -20, so no try with another scale either |

Nothing goes on to the clock; `openings-s.txt` and `openings-u.txt` stay unused. All three lie outside or at the edge of what I expected (-25 to +10, -12 to +8, -20 to +5).

- **The mean stays.** With question 40 that is four tries at leaning towards one move, all lost. Averaging is not what loses our games.
- **Where the correction net earns its place: everywhere** (read as set down before the games). Without it, by pieces left at move 30: 9 or more -97, 5 to 8 -111, 4 or fewer -125; queens off by move 25 -102, on -115. Of its 884 losses it was behind by two pawns or more 20 moves before mate in 440 and level in 424: outplayed slowly as often as hit. So there is no kind of
  position in which the correction net should be silent. A part of the 111 is that exploration and the other settings were tuned with it.
- **What I had overlooked.** Question 8 (e) had played Rustduck's net alone on 23 December (-17 [-32, -3]; with later nets -43), and `vnet-RULES.md` of 28 December says of a test much like mine that it "is not used", because it ranks that net first. I read neither before proposing to trust the offline error.

**What is taken back, and what stands**

| said this morning or at noon | now |
|---|---|
| own-K186 adds 10 points to the error, perhaps it harms | wrong: worth about 110 Elo |
| best move from 16 visits on, 21% less squared error, promising | wrong: -133 |
| no bigger value net, since no net judges the sharp positions better | **withdrawn**; the test cannot tell. Games must |
| the offset for the side to move, closed offline | closed by the same yardstick, so not proven; small in any case |
| buried replies are visited and sent away by their value (questions 96, 103) | stands, it is a count of visits; *what* value would cure it is open |
| a 1,000-node search at busy nodes cannot be paid for | stands, it is a matter of time |

**Next, in place of V64: question 104, own-K186n by games;** rules in `vnet-RULES.md`. Two things first proposed here were wrong and are dropped: there is one such net, not two seeds (the other files are a void first try), and stronger corrections are nearly the same as more weight for the net we have, which question 49 and the joint tune have answered.

### Question 106: the pair at equal simulations (rules written 2 January 2027, before any game; this replaces the policy arms below)

rows-full-2048 ended at a loss of 2.1225 (the played net 2.1420), so it is the big net of a pair and nothing else (question 101). Here the pair plays with its time free, in the older one-thread tree, which can change a node's priors at a given visit.

| arm | |
|---|---|
| **N16** | every node has the played net's priors; at its 16th visit it asks rows-full-2048 once and goes on with that net's |
| **N64** | the same from the 64th visit |

- Both sides: the engine of mcts-1230 at 605c841 with own-K186n, played settings, `MCTS_FAST=0`; the pair is `MCTS_NET` = big, `MCTS_LATENET` = played, `MCTS_LATE` = 16 or 64, `MCTS_LATE_XCLIP=10` (the limit of both nets). The root has the big net at once: it passes any number of visits.
- 16,000 simulations, one thread, 4,000 games an arm, `openings-y.txt` (2,000, new), the same for both, GitHub, ten runners, `ci-opponents-q106.json`. Interval about +-6.
- **Bars, by the score, each with the lower end above 0: N16 +8, N64 +4.** They were +5 and +3; raised before any game, because asking costs some 5 and 1 Elo of time, and at +5 N16 would only pay for itself.
- **What the bars mean at this precision** (added after the review, before any game): with an interval of about +-6 the lower end is above 0 only from about +6 on. So N64 passes at about +6, not at +4; a +5 is no pass.
- **Some nodes have the big net's priors before the limit** (found in the review): the engine keeps a position's policy with its value, so when a position that has had the big net comes up again, in the next search or by another order of moves, its new node starts with those priors. Counted over 72 searches of 3 games, a search in the mean: N16 141 such nodes beside 625 that passed
  the limit, N64 25 beside 154, of some 11,400 nodes with moves. That can only flatter the pair a little, and a real pair would do the same.
- **Both miss: the pair is closed, and the 4096 net with it.** One or both pass: the better one, counted above its bar, plays 128,000 simulations, 1,500 games on new openings, as the tree of 8 threads; only then is anything built.
- One look, when both arms are in; whole and clean as in question 102.
- **Dropped:** S16 and S64 (a search of its own at the node: S16 alone would take some 17 runner hours, not the 6 I had written, and it says nothing about a net that can be trained), P16 and P64 (means of several nets; the real net now exists).
- **Checked before the games:** with the big net never asked (`MCTS_LATE=4294967295`) the engine is the base node for node: 679 searches of 2,000 and 16,000 simulations in 6 whole games, the tree kept from move to move, same move, count of positions and score. With the played net in both places and asked again from 16 visits: the same in 479 searches of 4 games. Every job on GitHub repeats
  the first check on one position before it plays.
- The big net as it plays: held-out loss 2.1266 on 200,000 positions (trainer 2.1225; the played net 2.1461 and 2.1420, so both lose 0.004 to their 8 bits). Order of units tuned in the same way as the played net's.
- Trial of the job's script on our own machine after the bars were written, on the first three openings: 1.5 of 6 points for either arm. It says nothing (+-1,200 Elo) and changed nothing; the same games count in the match.
- **Expected:** N16 +3 to +7, N64 +1 to +4. One chance in four that either passes, one in ten that the pair ends up in the engine.

**Result of question 106** (2 January 2027, run 53256926403, 4,000 games an arm, whole, no faults): **N16 +9 [+2, +15], N64 +7 [+1, +14]. Both pass** (+8 and +4, each with the lower end above 0), against my expectation of +3 to +7 and +1 to +4.
- N64 stands further above its bar and goes on. Less the price of asking, N64 is worth some +6 and N16 some +4 at equal time, by estimate: the price has not been measured with this net in the played tree.
- N16 cleared its bar by less than a point, and the two arms cannot be told apart. Asking four times as many nodes brought next to nothing more, so what the big net is worth lies mostly in the nodes with many visits.
- Not shown: that it pays on the clock, and that a bigger tree makes more of it.

### Questions 107 and 108: the pair in the played tree (rules written 2 January 2027, before any game of either)

**Changed order, with the coordinator's word.** The plan was: first 128,000 simulations, then build. Now both at once, for the code is small and the test on the clock is the one that counts. What each of them decides:

- **Question 107, the match on the clock, decides adoption, and nothing else does.**
- **Question 108, 128,000 simulations, decides only whether the tree for threads is worth building for it.**

**What was built** (branch `mcts-pair-0102`): the pair in the one-thread compact tree (`fast.rs`), off by default, with the settings of question 106 (`MCTS_NET` big, `MCTS_LATENET` small, `MCTS_LATE=64`). No node is changed: a node asks when it has exactly 64 visits, which happens once. The tree for threads and the shared tree refuse it, as before. What differs from question 106: within one search an
answer serves every later node with that position, but when the tree is copied for the next move it is lost if no kept node uses the shared block, or if a kept node with the small net's priors for the same position is copied later; then the net is asked again, which costs a little time and nothing else; and `MCTS_QUICK` is on, as played.
- **Never asked is today's engine, node for node:** 737 searches of 2,000, 16,000 and 100,000 simulations in 4 whole games against a build of 605c841, and as many with the pair switched off. Each job on GitHub checks it again on one position before it plays.
- **Asked, it is the older tree of question 106, node for node,** over whole games at 2, 16 and 64 visits (test `pair_searches_as_the_older_tree`, with policies that have nothing to do with each other; for that test without keeping answers for other nodes). A second test checks every block of priors as played.
- Speed: a question costs about 6 us on a Zen 5 with AVX-512 and 7.6 with AVX2, against 2.8 and 3.2 for the small net; 0.9% of the simulations ask, **some 2% of the time**. The big net has all the small one has: head in 8 bits, its own tuned order of units, the same kernels. Fetching its rows or its second layer ahead did nothing that could be told from the noise and is left out.
  The price on the runners is measured with question 107 (four of them, each once as it is and once held to AVX2, null pair).

**Question 107.** Today's engine with the pair (N64) against today's engine, one build, 10+0.1, one thread, 4,000 games, `openings-z.txt` (2,000, new), GitHub, ten runners, `ci-opponents-q107.json`. **Adopted if and only if the lower end of the 95% interval is above 0.** Interval about +-6, so it needs some +6. Else the pair is closed for one thread, and with it a 4096 net.
**Question 108.** The same two engines, 128,000 simulations, 1,500 games, `openings-za.txt` (750, new), `ci-opponents-q108.json`. Interval about +-10. **The tree for threads is built for the pair only if question 107 adopts it and this one scores +4 or more;** at 0 or less it is not; between, the coordinator decides. It can show that the gain vanishes in a big tree, hardly more.
- One look at each, when it is in; whole and clean as in question 102. More than 1% time losses of the pair's side in question 107 void it.
- Trial of question 107's script on our own machine after these rules were written, its first three openings: 4 points of 6. It says nothing and changed nothing.
- **Expected:** question 107 +2 to +8, question 108 +3 to +9. Two chances in five that 107 passes: the two arms of question 106 flatter the better one, and its lower end was +1.

**Results** (2 January 2027; both matches whole, no faults on either side)

- **Question 107 (run 53270688198): +7 [+1, +13] on the clock, 4,000 games. The pair (N64) is adopted,** by the rule and only just: the lower end is a little above 0.
- **Question 108 (run 53270748229): +3 [-6, +13] at 128,000 simulations, 1,500 games.** Between 0 and +4, so the coordinator decides about the tree for threads. It shows neither that the gain grows in a big tree nor that it vanishes.
- **Price on four runners: 3.2% of the time as the CPUs are (2.1, 3.3, 3.1, 4.2), 2.6% held to AVX2 (1.7, 2.9, 2.9, 3.0);** null pair within 0.7%, but for one reading of 1.7%. That is 4 to 5 Elo, not the 1 Elo of my estimate. N16 would cost 7.3%, 11 Elo: asking earlier is out.
- **Switch:** settings of its own, `MCTS_BIGNET` and `MCTS_BIGAT=64`, which only the one-thread compact tree reads; node for node the engine of question 107 (329 searches in 3 whole games), and without them node for node the engine before (509). With several threads nothing changes and the big net is not loaded. (`MCTS_LATE`, the measuring option, would have made the engine fall
  back to one thread.)

**Decided by the coordinator, 2 January 2027: no pair in the tree for threads for now, and no 4096 net. What would reopen them:** a ceiling match of the pair with 4 threads, its time free or paid, that shows **+6 or more**. Until then +3 [-6, +13] in a tree of 128,000 simulations is all there is for it. The same result would reopen the 4096 net; at some 5 hours of the card and a higher price a question it is not worth it
on today's +7.

### The policy arms (as registered on 1 January; replaced by question 106, nothing of it was played)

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
- **V16, V64 and PV16 of this table are replaced by the value arms above.**

**Bars, by the score, with the lower end above 0:**

| result of P16 or N16 (or P64) | then |
|---|---|
| **P16 +12 or more, or P64 +8 or more** | a 4096 net is proposed for that K: by a third more loss than the stand-in's 0.026 it would bring some +16 (+11), less 8 (2) for its time |
| P16 +5 to +12, P64 +3 to +8 | no 4096 net. The pair is tried once with rows-full-2048, which then exists, on the clock |
| below that | closed for the policy, whatever S says |
| S16 and S64 both under +30 | closed at once, and P is not played |

- P16L 8 or more above P16: a sign that large trees gain more; then the threaded arm is worth its hook. Both are known to about +-7 and +-9, so less cannot be seen.
- Order: after the value arms; S (600 games each, under an hour), then P and N, then P16L.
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

**Question 96 has reported and agrees** (47 mistakes, 94 controls, positions inside our own games): the median prior of the replies that matter is 9%, none of 29 has under 2% with the new net, and in our repetition all 67 important replies had been visited. By the rule above W and F are closed, and D with them.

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

- (Judged by the yardstick that failed in question 102: read it as a description, not as what a net is worth.) **No net we have sees these moves at first sight, and none is better than another at it** (all with Rustduck's columns within 62 to 64%). Width, labels, pawn pairs and averaging change nothing here. The set cannot tell small differences between nets (+-2.6), but a net that cured this would show.
- **What is missing is looking ahead.** Of the 132 open pairs our value gets wrong, 1,000 nodes put 105 right and 10,000 nodes 128. (The judge is the same engine with more nodes, which flatters these two lines.)
- **The point of the missed moves comes 3 to 5 plies later.** Along the judge's line our own value is above that of the wrong move in 6 of 18 after the move itself, 10 after two more plies, 13 after four. So the value would come right if the tree went there; it does not, because first sight is bad and the prior is low.
- **What they have in common: quiet moves with the queens on.** 17 of the 18 take nothing, and in none does the best reply take the moved piece, so they are not sacrifices of that piece. Queens are off in 1 of 18 (47% in the open set), and no more of them than elsewhere land near the king (3 of 18, 15% in the open set). In 6 the right move wins where the wrong one does not, in 3 it holds where the
  wrong one loses. By eye: preparing moves of an attack, pawn pushes, retreats that keep everything covered; no fortress. The found ones are alike in most of this, so it describes what the *policy* buries rather than what the value lacks.

**What follows** (the first sentence was taken back after question 102)**.** No value net is trained for this. Of question 102, S (a real search of its own at the node) becomes the arm that matters for buried replies, and it must be big: 1,000 nodes find 6 of 18, 10,000 find 10. Question 58 (300 nodes at nodes with 32 visits: weaker, its time free) fits that. The rest of step 0 of question 102, the mean of values at
nodes with 16 and 64 visits, is not done by this.

(Not needed any more:) **step 2, games:** 16,000 simulations, 2,000 games each, then 800 at 128,000, since the losses were seen at long clocks. On to the clock if the score is **+5 or more** in the first with the second not below 0; closed below 0 in either. Adopted only at 10+0.1 and at a long clock, with the lower end above 0 in the two together.


## What would stop the whole line

For the policy: rows-full-2048 above 2.125; or S under +30; or P16 under +5 and P64 under +3. For the value: both B arms under 0, N0 under -3 and V64 under +60. Then the next step for many cores is not a bigger net.
