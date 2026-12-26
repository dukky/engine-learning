# gpu-playouts

**Result (26 December): closed.** No use of the free card time showed a gain. With the fault of the first matches repaired, the offline data gave quick games no weight above zero (b = -0.004 +- 0.017, 750 positions), so by the
rule fixed beforehand the repaired match was not played. **The matches `mquick`, `msmall`, `mshuf` and `mlight` below are faulty** and their losses say nothing about quick games; only `mdouble` is sound.
What stays open: every judge that works here is a longer Rustduck search, which shares the search's blind spots.

While Rustduck searches on one CPU thread, a graphics card is free for the same time. **Can that free time add anything to the choice of the move?**
Two uses are closed (`../gpu-single-game`, branch gpu-single-game): alpha-beta for one game on the card, and the card filling the CPU's hash table.
Here the card gets the search's best two or three moves and plays quick games from them, or runs many small searches. No tree of games.

## Fixed on 25 December, 19:25 UTC, before any result was seen

(Only speeds, lengths of games and the number of different games had been looked at, on 12 positions that are not used again.)

**Where it runs.** On the CPU of a Mac (M3), in turns and with fixed work: the search gets the nodes one Ryzen 5 9600X thread does in the time (2.75 M
nodes/s, so 2.75 M for 1 s and 27.5 M for 10 s), the card's work gets nodes and games that the card could do in the same time. Everything
about a card is therefore *scaled* from its measured speeds. Nothing is taken from the search. Not counted: a card's program takes about one CPU
thread, and the card must know the candidates before the search has ended. Both favour the card.

**What a card can do.** A game is a chain: its nodes follow each other. From the measured time of a node on the GTX 1080 Ti (`../gpu-search`, `../gpu-single-game`):

| scaled | games at once | nodes in a row, 1 s | 10 s |
|---|---|---|---|
| GTX 1080 Ti (measured time a node) | 4,096 | 2,400 | 24,000 |
| | 30,000 | 550 | 5,500 |
| RTX 5090 (80 us + 0.0065 us x games a pass, 1.42 passes a node; the 80 us is a guess) | 16,384 | 3,800 | 38,000 |
| | 110,000 | 890 | 8,900 |

So in 1 s a game can have about 2,400 nodes in all, in 10 s about 24,000. More games only lower the noise, which is extrapolated from subsets.

**Positions.** From 3,000 games of Rustduck against rated engines at 120+1 (24 December): one position a game at random, Rustduck to move, own score within
1.5 pawns, 12 or more points of pieces; about half of them with 46 or more points (full board), kept apart in the results. Taken in file order until 300 have two
or three moves within 25 cp of the best at 2.75 M nodes, found by searching again without the better ones. Those scores are "the search's own".

**References.** (1) *Main:* long games from the position after each candidate, both sides Rustduck with the clock's rules on nodes, about 20,000 nodes a move, node
limits varied by up to half, so that games differ; as many a candidate as the night allows (about 70). Value: mean result. (2) *Second:* a search of each
candidate alone with 27.5 M nodes, ten times the 1-second search; it shares the search's blind spots, and is used for the 1 s question only.

**Arms** (each candidate; the small player of the card: 2,048 hash entries, no continuation history):

| arm | what | fits into |
|---|---|---|
| q100 | quick games, 100 nodes a move, first two plies chosen at random among near-equal moves (noise of 10 cp) | whole: 10 s; cut at 16 plies: 1 s |
| q300 | the same with 300 nodes | whole games: 10 s |
| q1000 | the same with 1,000 nodes; only on a 5090 cut short, otherwise too long: shows what better play would add | - |
| leaf2k, leaf24k | four random plies as above, then one search of 2,400 or 24,000 nodes, averaged; nothing is played on | 1 s, 10 s |
| vary2k, vary24k | searches of the candidate itself with 27 constants of the search varied, averaged | 1 s, 10 s |

Games are cut after 4, 8, 16, 24, 32, 48, 64 plies as well and then count as the expected result of their last score.

**Rule for the choice.** Highest `a x search score + b x arm's value`; a and b by least squares on the differences between candidates of a position,
against the main reference. Positions are halved by number (even, odd). On one half the best arm (and cut) and its a, b are chosen, on the other
they are judged, then the other way round; the two are put together. 95% intervals by resampling positions.

**Yardstick:** the mean gain, in points of the main reference, of the chosen move over the search's own first move; next to it the share of positions where the choice is the
reference's best move, counted only where the reference tells the best two apart by two standard errors.

**Pass mark** (owner, 25 December): a gain clearly above zero (interval above zero), at 1 s or at 10 s, while the same procedure with the arm's values shuffled between
positions shows none. Also reported: the smallest gain this sample can show, and what it would take to see 5 to 10 Elo.

**In Elo:** gain x near-equal decisions a game / 0.00144 points an Elo. Checked against a second way: the search with 2 and 4 times the nodes, judged by the same
yardstick, whose worth in games is known roughly (76 Elo a doubling near 100,000 nodes a move, less at longer times).

**Controls.** (a) the search itself with 2 and 4 times the nodes; (b) arms shuffled between positions; (c) leaf and vary arms: no playing on.

**Sure or not.** Does an arm tell when to think longer? Positions are split into halves by the arm's signal (arm and search disagree, or the
combined scores are close), and the gain of the ten times longer search's choice is compared between the halves, against a split by the search's own score gap.

**Stop rule.** If nothing adds to the search's own scores, that is the answer.

## Added on 25 December, 20:55 UTC, before their results

At 10 long games a candidate the arms with random first plies spread candidates twice as far apart as the reference does: a choice among moves by searches of 50 to 100 nodes
lets blunders in. Three arms with a better choice (two plies, 1,000 nodes for every legal move) are added: `leaf2b` and `leaf24b` (300 and 100 searches of 2,400 and
24,000 nodes) and `q300b` (300 games). They join the arms of the two tests; the results without them are given as well.

A fault in the agreement figure was mended at 20:27 (positions where all games of both moves were drawn had counted as told apart); the yardstick itself was not touched.

## The main reference does not work; matches instead (25 December, 23:45 UTC, before the first game of a match)

The long games are repeatable (halves of the games agree, correlation 0.56) but do not see what is known to be real: judged by them, a search with 110 times the nodes (25,000 to
2.75 M) chooses no better, and they correlate only 0.14 with the 10-second search. Games from one position follow a few lines, so their value is that of the
line one player happens to choose, not of the move. More games do not mend that, so they stop at 30 a candidate. The 10-second search does see more nodes (4 times the nodes: +4.7
[+2.3, +7.6] thousandths of a point), but shares the search's blind spots. **The test fixed above therefore cannot decide.**

Instead, real games at a smaller scale. A and B are Rustduck with 50,000 nodes a move, hash 2 MB, 16 book plies from the ladder games, each opening with both colours. A also gets, on every
move with two or three moves within 25 cp, free work: the scores of the other moves (searches of 50,000 nodes each, not counted) and

| match | free work for every candidate |
|---|---|
| `mquick` | 60 quick games, 100 nodes a move, cut after 16 plies |
| `msmall` | 40 searches of 2,400 nodes, two random plies on |
| `mshuf` | control: as `mquick`, but the values are dealt to the candidates at random (half as many games) |
| `mdouble` | control: no helper, A searches 100,000 nodes: the test must see this |

A plays the move with the highest 0.0015 x cp + 0.1 x value (0.0015 points a cp is the slope of the logistic; 0.1 is what the least squares against the 10-second search give, 0.08 to 0.2). One setting each, no
tuning. `mdouble` 300 pairs; the other two in turns of 60 pairs until 04:15 UTC, read at the end. Pass: interval above zero.
The scale favours the helper: a quick game of 100 nodes a move knows more beside a search of 50,000 nodes than beside one of 2.75 M.

> **FAULTY MATCHES.** In `mquick`, `msmall`, `mshuf` and `mlight` rivals were scored by fresh searches, often equal to the own move, and quick games decided those ties at any weight. Do not quote their Elo as the worth of quick games.

### First look, 26 December, 00:35 UTC: stopped, one lighter setting instead

The first look came after two rounds. `mdouble` +94 Elo [+79, +109]: the matches see strength. `mquick` -51 [-76, -26], `msmall` -45 [-72, -19] (120 pairs each), `mshuf` -95 [-133, -59] (60 pairs). The
helper changed 20 to 25% of all moves: at 0.1 it speaks far too loudly. Values dealt at random cost more than the real ones, so quick games know something. **Stopped early because both were clearly behind**, not at the planned time.

If the harm grows with the square of the weight and the use in proportion to it, these figures put the best weight at 0.023 and its worth at about +5 Elo, a guess from few games. So one more match, `mlight`, fixed
before its first game: as `mquick`, weight 0.025, candidates within 10 cp (others could hardly win), openings from number 1000 on, until 04:10 UTC, read once at the end.

### `mlight`, read once at the end, and the fault it uncovered

**-19 Elo [-25, -13], 2,100 pairs.** Yet at this weight the values should move a choice by about 3 cp, and 20% of the moves were changed. The cause: the other candidates' scores come from fresh searches of their own, and in
half of the positions one of them scores at least as high as the search's own move (counted at 2.75 M nodes). The rule treats those as ties, so the quick games decide however small their weight: at a weight of 1e-7 still 17.7% of the
moves changed (30 pairs, for the count only). The search's own choice, made with everything it has in its tables, deserved a lead and got none. So most of the loss may come from overruling it,
in all helper matches alike. What remains usable: `mdouble` (the matches see strength), and `mquick` above `mshuf` by +46 +-42 Elo over 60 pairs: the values are better than random ones.

### What the offline tests can and cannot see

In 1/1000 of a point a decision, 300 positions; about 31 such decisions a game (0.56 of 55 moves), so 1 is about 21 Elo by simple addition.

| test | gain over the search alone | shuffled values |
|---|---|---|
| 1 s, long games (the test fixed first) | -5.3 [-12.6, +1.7] | -5.8 |
| 1 s, 10 s search as judge | +1.3 [-1.8, +4.8] | +1.1 |
| 10 s, long games | -0.4 [-6.7, +6.6] | -4.7 |
| 4 times the nodes, long games as judge | +1.2 [-4.6, +7.2] | |
| 4 times the nodes, 10 s search as judge | +4.7 [+2.3, +7.6] | |

The long games could only have shown something like 150 Elo, the 10 s search as judge about 70. The 10 s question has no working judge here. Full boards show no gain either (-8.6 [-18.8, +1.4] at 1 s, -11.8 [-22.8, -0.3] at
10 s, long games). Knowing when to think longer: the small gap between the search's own scores tells as much (+9.3 +-5.5 for flagged positions, 10 s search as judge) as any arm (best +7.6 +-5.5), and is free.

The noise falls as one over the root of the games (0.138 with 10 whole games of 100 nodes a move, 0.046 with 100, 0.017 with 750); the systematic error against the long games stays at 0.09 to 0.12, where candidates differ by about 0.05.

### Time of a batch on a card

Mac GPU, CPU idle, whole games of 100 nodes a move until the last has ended (`results/mac-gpu-batch.txt`): 1,024 games 6.7 s, 4,096 10.4 s, 16,384 25.3 s; 300 nodes, 4,096 games 27.7 s. Scaled by speed, a GTX 1080 Ti needs
some 4 to 5 s for 4,096 whole games of 100 nodes (its 9 to 10 M nodes/s with that many against 3.2 to 5 M here), so in 1 s only cut games fit. A card program also takes about one CPU thread, not counted anywhere above.

### If someone goes on (written before the repair; now answered below)

One fair match: the other candidates' scores from the same tables, the search's own move with a lead, the helper only where the lead is small; `mshuf` beside it. From the spread of `mlight`, seeing 10 Elo (80% of the time) takes about 1,500 pairs, 5 Elo
about 6,000: 3 and 11 hours on this Mac at 50,000 nodes. At 10 s a move 1,500 pairs are about 1,000 hours of play, so only a gain at small scale would justify the card.

### Build

Rustduck 1a657d23 + `../gpu-search/gamemem/lab.patch`, `memlab.rs`, `coro.rs` (as there) + `quick.patch` + `quick.rs` in `src/` (and `copy_from` in `src/tt.rs`, `tt-copy.txt`); `cargo build --release --features tune`. `run1.sh` to `run4.sh` in that order; `an.py`, `judge.py`, `ctl.py`, `mres.py` read the runs.

## The repaired match (26 December, 04:35 UTC, fixed before its offline data were fitted and before its first game)

**Repair.** The rivals' scores come from searches of 50,000 nodes that start from a copy of all of the main search's tables, taken when it has ended; the main search is untouched. A rival is played only if
`b x (its quick games' value - the own move's) > a x (own score - its score) + lead`, so the own move wins every tie and at b = 0 nothing can change. Rivals: at most two, within 25 cp. Quick games as before: 60 a move, 100 nodes a move, cut after 16 plies.

**One weight, from offline data only.** Positions 700 to 1,899 of `pos.txt` (not used before); the last four own moves are searched first so that the tables are warm as in play. Judge: each move alone with 5 M nodes, 100 times the search.
Least squares over all rivals: judge's value of the rival minus that of the own move = -lead - a x gap + b x difference of the quick games. These a, b and lead are used as they come out (lead at least 1 cp's worth). If b is not above zero, the
judge finds no use for quick games, there is nothing to play, and the idea is closed.

**Before the match:** at b = 0 (helper working, 20 pairs) 0 moves change and every game equals plain play in moves, scores and node counts.

**Match:** against plain play at 50,000 nodes, openings of games 1,900 and later (not in the offline data), both colours. The number of pairs is set from the speed of the first test runs and written here before the first game.
No stop for a good result; stop only if the upper end of the 95% interval is below zero at 300 pairs or later. **Verdict:** lower end above zero: worth discussing a timed test with the owner. Otherwise closed.

### Outcome of the repair, 26 December, 04:54 UTC

**At zero weight** (20 pairs, helper working): 0 of 1,694 moves changed, 40 of 40 games equal to plain play in every move, score and node count.

**Fit** (`results/repaired-fit.txt`; 1,200 positions, 750 with rivals, 1,249 rivals; 95%): lead 0.0025 +- 0.0040, a 0.0013 +- 0.0004 a cp, **b -0.004 +- 0.017**. The search's own score gap correlates 0.21 with the
judge, the quick games' difference -0.005. b is not above zero: **no match was played**, by the rule above. At b as it came out 0.4% of these positions would change, for -0.3 +- 0.4 thousandths of a point.

Looked at afterwards, only to see that this is no accident of one weight (`results/repaired-curve.txt`, thousandths of a point a position with rivals, 95%):

| b | positions changed | gain | values dealt at random |
|---|---|---|---|
| 0.013 (upper end) | 9% | +0.1 +- 1.4 | -0.4 |
| 0.03 | 19% | -0.7 +- 1.9 | -0.7 |
| 0.05 | 26% | -0.9 +- 2.0 | -1.2 |
| 0.1 | 36% | -2.3 +- 2.3 | -3.0 |

A perfect choice by the judge would gain 13. The intervals alone still allow a gain of some 30 Elo at the upper end of b (about 34 such decisions a game), so this is "no sign of use", not proof of none.
