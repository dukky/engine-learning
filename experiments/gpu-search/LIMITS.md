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
