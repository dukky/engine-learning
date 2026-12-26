# Four ways to limit a search, and which is best for which job

Written on 26 December before any run of this study. Names, used only in this sense:

| | name | a search ends | in the lab program (`gamemem/memlab.rs`) |
|---|---|---|---|
| a | **hard** | dead at N nodes; the unfinished depth is thrown away. All our training data so far | `nodes=1000` |
| b | **finish** | after the first depth that ends beyond a limit; limit lowered until the average is N again | `soft=S,nodes=3500` |
| c | **settled** | as b, the limit moved by how settled the best move is (earlier called node rules) | `soft=S,nodes=3500,tm=7` |
| d | **clock** | a bank of nodes and an increment for the game, the engine's own time management | `bank=B,inc=I` |

b and c stop dead at 3.5 N. "Equal" means average nodes a search within 1.5%; a comparison outside that is named as such.

## What was known before

| step | nodes a move | Elo (95%) | where |
|---|---|---|---|
| a to b | 5,000 | +60.6 (+52.9 to +68.4) | CPU, 140 KB player, 2,000 pairs |
| b to c | 5,000 | +33.5 (+25.8 to +41.1) | same |
| a to c | 5,000 | +102.0 (+94.0 to +110.1); card +98.8 (+92.8 to +104.9) | same; 700 KB player, 3,000 pairs |
| a to c | 25,000 | +73.9 (+64.9 to +83.0) | CPU, 1,000 pairs |

At 5,000 nodes b is thus about 60% of c's gain. Missing: the same split at 25,000, and d against c at either.

## Runs

**1. Labels.** 300 self-play games of a and 300 of c, by the rules of `src/datagen.rs` (seed 771001; 5,000 nodes). Each way searches every position of all 600
games in order, keeping its tables from move to move as datagen does, while the games' own moves are played: same positions, same past. Reference: 1,000,000
nodes from empty tables of 64 MB, on every 12th position (about 6,000). Way a also at 2,500, 7,500, 10,000 and 20,000 nodes, as a yardstick.
- Error: in the unit the trainer sees, the difference of 1/(1+exp(-label/400)) between way and reference. Main figure: its mean square over positions all four
  ways would keep (datagen's filters: not in check, best move no capture or promotion, no mate score). Intervals by resampling games.
- *Better labels* means: mean square at least 5% below a's, interval of the difference clear of 0, and the same sign on a's games and on c's games.
- Also: mean error (bias), share of errors beyond 0.10, share with the wrong side ahead when the reference is beyond 100, share of positions kept, all of it also for
  tactical positions (in check, or the reference's move is a capture or promotion).
- Unevenness: error by fifths of the nodes spent, in each way.
- Yardstick: how many nodes a needs for the same error, read off a line through a's five sizes.

**2. Games.** 2,000 self-play games of each way, same openings (seed 772001). Length, draws, how games end, kept positions for each million nodes. Of the first 300 of each,
every position is searched to 100,000 nodes; a move is a blunder if it gives away 0.10 or more of expected result, a big one from 0.20. Also the mean square of
result against reference: the other half of the training target.
- *Cleaner games* means fewer blunders for each 100 moves than a, interval clear of 0. Length and draws are described, not judged.

**3. Strength,** on the card (moved there on 26 December before any match; the CPU was needed elsewhere): players with 444 KB tables, constants of today, all matches in one run (`matches=` in `cuda/rdtune.h`): b against
a, c against b, d against c, at 25,000 nodes (1,500 pairs each) and at 5,000 (2,000 pairs each). Same openings for the three matches of one size. First the references, afterwards the engine replays 24 whole games of each match; any difference
voids the run. A match that is cut off has no result. The limits are set on the CPU beforehand so that averages agree; outside 1.5% a match is reported with the difference and what it is worth at 2.2 Elo a per cent (5,000) and 1.5 (25,000), an estimate.
Main question: is b already most of c's gain? *Yes* if (b against a) is at least two thirds of the sum of both steps at that number of nodes, *no* if it is less; with the interval, by resampling pairs.
A player without a clock counts for a clocked opponent as having the same clock (the engine's rules look at both).

**What these runs cannot say:** whether a net gets stronger. In this project loss and label quality have predicted games badly when the target changed. A better label or
cleaner game is a reason for the decisive test, not a substitute.

## The decisive test for training data (first draft, 26 December)

**Handed over on 26 December:** the test hard against finish is designed and run on another branch, `data-finish-1226`. This draft is kept for its figures only; the rules there count.

**Question.** Is a net trained only on kind b (or c) at an average of 5,000 nodes stronger than one trained only on kind a?

**What exists.** About 252M fresh positions of kind a, in two batches that must not be taken as one kind:

| batch | positions | engine and net | checked by |
|---|---|---|---|
| 2 (20 December) | 111.4M | rustduck 4f7c4318, net blob 1c11f961, full tables | that engine makes the first 12 games of one of its files again: 1,200 of 1,200 records identical |
| 1 (18 and 19 December) | 140.9M | rustduck 57ed46be, the older net (blob fa5c41fe), full tables | that engine makes the first 6 games of one of its files again: 505 of 505 records identical |

So batch 2 is the a side. Its own engine, unchanged, can make kind b (`nodes=17500 softnodes=S`), and kind c after a change of a few lines: same net, tables, openings and filters, only the limit differs. Data from the
card, or from today's engine, would differ in net and tables as well and would need a new a side.

**Smallest size that shows 10 Elo.** 111M positions a side; three nets a side, seeds 1 to 3, 4 passes each with the 1/30 recipe otherwise; every net of one side plays every net of the other, 9 pairings of 600 pairs at 25,000 nodes.
Error: 5,400 pairs give a standard error of 2.0 Elo (from 5,000 pairs: +-4.1 at 95%); nets of the same kind differ by about 3 Elo each from their seed (a guess from past pairs, itself uncertain), which adds 2.4; together about 3.2.
A true +10 is then seen (interval above 0) about 88% of the time, +5 about 35%. With two seeds a side it would be about 75%.

**Rule, fixed now.** The new kind wins if the pooled result is at least +5 and its interval, seeds included, lies above 0. If the interval's upper end is below +10 and it did not win: closed at this scale. Between the two: no answer, and more
data has to be argued for anew. A win allows the same comparison at 1/10 scale or a share of new data in a full net, not a switch by itself: small scale has once ranked a change of the target wrongly.

**Cost.** One kept position takes about 7,000 nodes (4,997 a search, 135.7 plies and 96.4 kept a game).

| step | where | time |
|---|---|---|
| 111M positions of the new kind | desktop CPU, 12 threads (3,246 a second measured) | 9.5 h |
| the same | the eight servers together, about 5,000 a second (five measured, three calculated from their speed) | about 6 h |
| the same, with tables of the card's size and a new a side as well | GTX 1080 Ti, 10 to 15 M nodes/s | 14 to 21 h a side |
| the same | rented RTX 5090, 75 to 86 M nodes/s | 2.5 to 2.9 h a side, both about $4 to $5 at $0.75 to $0.90 an hour (worked out from past bills, not a quote) |
| six nets | GTX 1080 Ti, 0.45 billion samples each at about 1 M/s | under 1 h with exports |
| 5,400 pairs | GTX 1080 Ti at 25,000 nodes, 8.8 M nodes/s | about 1.1 h |

At 1/10 scale (2.17 billion positions a side) the data alone would take a rented 5090 about 50 h a side: not a test, a decision to make data.

## Settings, fixed before the matches (26 December, 10:30 UTC)

CPU, average nodes against the hard limit's, 444 KB player: finish 2,715 at 5,000 nodes (+0.8%, 200 pairs) and 14,375 at 25,000 (between 14,250 at -1.2% and 14,500 at +1.7%); settled 3,500 (+0.1%) and 25,250 (+0.5%); clock 202,000 and
2,020 a move (between 200,000 at -2.1% and 205,000 at +3.6%) and 1,000,000 and 10,000 (-0.3%). In self-play, where both sides share the tables, the same average needs lower limits: finish 2,200, settled 3,400, clock 190,000 and 1,900.

**Added before the start, at the request of another agent: `level5`.** How many nodes does *settled* save at equal strength? Settled with a limit of 2,500 (hard stop 8,750, about 0.70 of the average) against hard at 5,000, 2,000 pairs, openings 32,000 to 33,999,
played last. If the interval contains 0: 30% fewer nodes play as well, within that error. Settled clearly ahead: 0.6 is worth a try; clearly behind: 0.8. Averages are reported and the result corrected for the difference from 0.70. All games are kept with moves
and scores (`limits.dump.NAME`), for a study of ending games earlier.

**Labels, a correction made before any error was looked at (26 December, 11:10 UTC).** Walking fixed games, b, c and d spend fewer nodes than in games of their own (4,490, 4,875 and 4,835 against 4,995): the limits levelled in self-play are not level here. By the
rule on equal averages the main comparison is therefore made with limits raised until the averages over a's games agree within 1%. The first set, with self-play limits, is reported beside it.

## Results

**Strength** (GTX 1080 Ti, 26 December 13:00 to 14:22 UTC, 27,000 games, 444 KB player; `results/limits-2026-12-26/`):

| match | nodes a move | average nodes, first / second | Elo for the first (95%) | pairs |
|---|---|---|---|---|
| finish against hard | 5,000 | 4,950 / 4,968 | **+58.0** (+50.4 to +65.5) | 2,000 |
| settled against finish | 5,000 | 4,971 / 4,946 | **+34.0** (+26.8 to +41.2) | 2,000 |
| clock against settled | 5,000 | 5,024 / 4,969 | **-28.3** (-35.6 to -21.0) | 2,000 |
| finish against hard | 25,000 | 24,769 / 24,822 | **+49.7** (+42.6 to +56.8) | 1,500 |
| settled against finish | 25,000 | 25,839 / 24,755 | +39.1 (+32.1 to +46.1), with 4.4% more nodes: about **+32** at equal ones | 1,500 |
| clock against settled | 25,000 | 24,425 / 25,899 | -15.1 (-22.2 to -8.0), with 5.7% fewer nodes: about **-7** at equal ones | 1,500 |
| settled at 0.71 of the nodes against hard | 5,000 | 3,529 / 4,967 | **-22.7** (-30.0 to -15.4) | 2,000 |

The corrections use the 1.5 Elo a per cent fixed beforehand, itself an estimate. The two matches at 25,000 with settled miss the 1.5% rule: the CPU's 20 to 40 pairs were too few to set that limit.

**Is finish already most of settled's gain?** It is more than half, but by the rule (two thirds) *no*: 63% (57 to 69) at 5,000 nodes, 56% (50 to 62) at 25,000, or 60% (54 to 67) after the correction. Both steps are clearly real at both sizes.
**Level match:** 0.71 is too few at 5,000 nodes; by the rule 0.8 is the next to try.

**Exactness:** 2,600 single searches before the start; afterwards the engine repeated the first 24 finished games of all eight matches, 192 of 192 identical. 22 of about 3.4 million searches ran over their fixed memory and are not the engine's; at most 22 of 27,000 games are touched.

**Labels** at equal average nodes, squared error against a 1,000,000-node search, relative to hard, on 4,464 positions all four ways keep: finish +3.9% (-4.5 to +13.2), settled +5.7% (-2.4 to +14.0), clock +8.4% (+0.1 to +17.2). None is better by the rule.
For scale, hard with twice the nodes has 14% less. Share of positions kept 75% for all. With the limits levelled in self-play instead, finish spent 12% fewer nodes and had 8.8% more error.
So the 58 Elo of finish come from better moves, not from visibly better scores: when the depth is cut off, the score of the last whole depth is about as good, but the move played is worse. That reading is a guess, not tested.

**Games** in self-play, 2,000 each, same openings: length 125.0, 126.1, 129.0, 127.3 searched moves; draws 42.9, 43.7, 44.0, 46.1%; mean depth 8.05, 8.35, 8.40, 7.71 (hard, finish, settled, clock; the clock spent 3.6% fewer nodes). Against hard only the clock's draws
(+3.1 +-3.0 points) and settled's length (+4.0 +-3.7) reach beyond the error, barely. Blunders: being counted.
