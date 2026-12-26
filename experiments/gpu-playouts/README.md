# gpu-playouts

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

### First look, 26 December, 00:35 UTC: stopped, one lighter setting instead

The first look came after two rounds. `mdouble` +94 Elo [+79, +109]: the matches see strength. `mquick` -51 [-76, -26], `msmall` -45 [-72, -19] (120 pairs each), `mshuf` -95 [-133, -59] (60 pairs). The
helper changed 20 to 25% of all moves: at 0.1 it speaks far too loudly. Values dealt at random cost more than the real ones, so quick games know something. **Stopped early because both were clearly behind**, not at the planned time.

If the harm grows with the square of the weight and the use in proportion to it, these figures put the best weight at 0.023 and its worth at about +5 Elo, a guess from few games. So one more match, `mlight`, fixed
before its first game: as `mquick`, weight 0.025, candidates within 10 cp (others could hardly win), openings from number 1000 on, until 04:10 UTC, read once at the end.
