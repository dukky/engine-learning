# One log of our own search trees, to decide four ideas before building them (31 December 2026)

## The answer

**Two ideas are closed: fading old visits, and policy learning inside the tree. Two pass their bars as written, but looks taken afterwards say that neither passes in a way that promises Elo.** Build no full prototype of any of the four now.
Of what is left, the cheapest next step is a game test that hands the search better node values for free (the partial oracle in the plan for the record idea). It caps ideas 1 and 3 together.

| Idea | Bar | Found on unseen games (95%) | Control, must be nothing | Planted effect | Verdict |
|---|---|---|---|---|---|
| 1. Error correction by shared keys | 5% on nodes with 64 visits **and** on new leaves | nodes **18.3%** [16.9, 19.8]; leaves **5.5%** [4.7, 6.3] | -0.1% [-0.2, 0.1]; 0.5% [0.3, 0.7] | 10% planted: total rises to 22 to 26%, and 8 to 13% | **passes as written; not worth building as it is** (below) |
| 2. Fading old visits | 5%, one sign at three sizes | **0.5%** [0.2, 0.9]; the sign is the same at all three | -0.1% [-0.1, 0.0] | 8% planted: 11.5% [10.2, 12.9] | **closed** |
| 3. The node's record, all columns | 10% | **11.0%** [10.0, 11.8] boosted trees; 10.2% [9.4, 11.0] with 16 hidden units | 1.5% [1.3, 1.8], **not nothing**: a curve in the mean | 15% planted: 22.5% [21.3, 23.8] | **passes as written, at the bar; without the curve 9.6%** |
| 4. Policy learning in the tree | 0.030 lower loss than a standing correction | **0.0208** [0.0178, 0.0238] | 0.0000 | 0.061 planted: 0.057 [0.051, 0.062] | **closed** (under 0.030, in the zone set to close) |

**Idea 1: right about new leaves, silent about the values the search acts on.** The first reading asks about a node's *static* value. A search does not play by that, but by means over many leaves. So the correction, as fitted, was applied to every evaluation below each logged node:

| visits of the node | error of its mean taken off, best strength | same, correction at full strength | judged by Rustduck's alpha-beta, best strength |
|---|---|---|---|
| 64 | 0.6% [0.2, 1.0] | **2.5% worse** [1.3, 3.5] | 0.0% [-0.4, 0.4] |
| 256 | 0.1% [-0.2, 0.3] | 7.4% worse [5.9, 9.0] | 0.0% [-0.2, 0.2] |
| 1,024 | 0.0% [-0.2, 0.2] | 11.0% worse [8.2, 14.2] | - |

My reading: what the neighbours know about a node, the node's own first 64 visits find out too. What stays wrong in a mean is something the neighbours do not know either.

**Idea 3: real, but at the edge, and wrong at the root.** Every group of columns can be left out at little cost (10.4 to 11.1% without any one). The values of the best moves alone give 8.0%, and leaning towards the best move is what `MCTS_BEST` did when it lost in games.
Four other judges find at least as much (11 to 52%), so it is no quirk of one judge; the large figures of the single-net judges also contain what separates that net from the mix.

**How often the root's move would change** (4,188 unseen trees; agreement with a root search of 480,000 simulations in 556 of them, 76.6% before):

| Correction | moves changed | the long search's move is met | the same shifts dealt to the wrong moves or keys |
|---|---|---|---|
| Error correction, applied to all evaluations | 10.4% [9.5, 11.3] | -2.0 points [-4.1, 0.0] | 15.7% changed, -6.3 points |
| Fading | 7.0% [6.2, 7.8] | 13 changes towards it, 14 away | 17.7% changed, 16 towards, 62 away |
| Record (boosted trees) | 18.0% [16.8, 19.2] | **-7.6 points** [-10.3, -5.0] | 24.2% changed, -11.3 points |
| Policy learning | not measured: it acts through later visits, and it is closed | | |

Better than chance, worse than leaving it alone. This table is rough: visits come from the formula and not from a search, the long search is a longer run of the very same tree and so leans to the old move, and moves of the root have more visits than any node the record model saw.

**What I would do first.** The partial oracle: when a node reaches 64 visits its mean moves 5% of the way to the value of a private search of 1,024 simulations, free of charge; 400 games at 16,000 simulations, about 15 to 30 core-hours, closed if the upper end is under +40 Elo.
It says what 10% less error in the means is worth at all, and if that is little, ideas 1 and 3 close together. My odds: 20% that it stays open, 5% that the record idea ends as a merged gain, 5% for error correction, whose one untested hope is that better *new leaves* steer the first few visits. Not measured, judgement.

## What the log says about the engine

- The mean's squared error against a search 64 times as long: 0.0119 at 64 visits, 0.0084 at 256, 0.0061 at 1,024; a new leaf's 0.051. Sixteen times the visits only halve the error, so most of it is common to the whole branch.
- The truth is steady enough: its value at half its length differs by 0.0004 to 0.0006 in square, with other exploration by 0.0008 to 0.0011. That is 5 to 10% of the error at 64 and 256 visits, so no idea could have taken off all of it.
- **Errors shared by the nets.** With the value net alone as the judge the "error" of a mean correlates only 0.47 with the one used here (64 visits), with Rustduck's net alone 0.80, with Rustduck's own search 0.69. So a good part of what is called error is the judge's.
  Idea 1's first figures hold with every judge (nodes 8.5 to 17%, leaves 3.5 to 5.2%, so under 5% with three of the four). All these judges share a net or training data with the engine; an error common to all of them cannot be seen here.
- Policy learning does work: 0.021 lower loss, growing to 0.023 to 0.025 for nodes opened after simulation 30,000, and lessons from another game give exactly nothing. By the rough rate (0.01 = 7 Elo) that would be about 15 Elo before its cost; the bar asked for more, and the rate is unproven.
  The escape clause of the plan (replies in lost games gain a third in prior) was **not** tested: those positions are not in this log.

## How it was run

- 8,961 trees of 1,624 openings, 161,248 judged nodes, 4.0 million lessons, 23,920 policy nodes (23,523 count). The run ended at its time limit; openings were taken in random order, so what is missing is missing at random. One server with four cores, its worker stopped for 2 h 45 min and 36 min.
- **The search is unchanged:** 109 of 109 searches of 60,000 simulations have the same move, visits and values with the log as through the engine's own `go`. The log calls the played `simulate` and looks at the tree afterwards; the search code itself has no new line in it.
- The controls: "keys dealt out anew" gives 0.5% on new leaves, and "records exchanged" 1.5%. Neither is chance, and both have a dull cause: the mean error of the whole search without weights (with that taken out first too, the control gives 0.1% [0.0, 0.3] and the leaves 5.2% [4.4, 5.9]), and a curve in the mean that a constant and a factor cannot follow (1.8% [1.5, 2.2] with the mean and the size as the only columns).
- After the first reading and marked as such: the correction applied to whole means (a second pass over the same trees), the parts of the record, the better root table, the unweighted mean error. They change no verdict of the rules, only what I advise.
- Code: `src/mcts/fast/log.rs` (`mcts_uci treelog`), `match/treelog/` (`values.py`, `policy.py`, `second.py`, `judge.py`). Measuring code, not for merging into the player.

## Doubts

- The correction was judged on trees it did not steer. In play it would change which nodes are opened. Only games show that.
- Factors of idea 1 were fitted on new leaves and used for all nodes; at the best strength the result is the same, so this matters little.
- Two of four bars were met within a point. With another draw of games idea 1 (leaves) and idea 3 could each have failed; the advice does not hang on it.
- Trees start empty; in play part of the tree is kept from the move before.

## Rules, written before any result

**The data.** Six positions from the two games of each of the 1,818 openings of question 64 (our engine on both sides, 10+0.1), three a game, drawn evenly over the game without its last ten plies.
(The first version said one position; a time trial of 19 trees showed that six fit. Changed before any figure was computed.) "Game" below means the pair of games of one opening. Left out: forced moves and
endgames that our conversion search plays. Each is searched from an empty tree with the played settings (`t80-bootstrap/played-settings.txt`), 60,000 simulations, about a move at 10+0.1.
Openings with an even number fit and choose, odd ones are read once. Every interval is 95% from 2,000 draws of whole games.

**What is written down.** Nodes when they reach 64, 256 and 1,024 visits (6, 4 and 2 a tree, drawn evenly from all that do so in the first 40,000 simulations); 6 new leaves of the last 20,000;
all nodes with 8 visits or more at simulation 40,000; for the policy, in the first 3,636 trees, every node that reaches 32, 128, 512 and 2,048 visits and 8 nodes that get their policy later than simulation 6,000.

**Truth.** For each drawn node a search of its own from an empty tree with 64 times its visits (leaves 4,096 simulations, policy nodes 5,000), knowing the game and the path before it.
Such a search begins with the very simulations the node had, so those are **taken out of its mean**. It shares no other visit with the tree judged. "Error" below is against this.
What this cannot see: whatever both nets get wrong in the whole branch stays in the truth too, so a correction that only repeats the nets' common error looks useless, and one that undoes it cannot be recognised.
Four more judges show how much hangs on that, in every fourth tree (not for 1,024 visits): other exploration (constant and growth times 0.7, policy temperature times 1.25), the value net alone, Rustduck's net alone;
and Rustduck itself, an alpha-beta search with 100,000 nodes, on a part. All of these share nets or training data with the engine. A 480,000-simulation search of the root in every eighth tree says whether a changed root move is a better one. They change the verdict of nothing; if one contradicts it, that is said.

**A pass** needs the figure at the bar or above it on the unseen games, and the lower end of its interval above half of the bar. Else the idea is closed. A pass is a reason for a prototype and games, not for a merge.

1. **Error correction.** Error = the net's value of a node less the truth. Keys, no others: pawns; material; last move (piece and target); last move with its origin, and pawns; last two moves (piece and target).
   The mean error (net's value less the mean of the visits below, weight visits^0, ^0.5 or ^1, shrunk) of the other snapshot nodes with the same key, without the node, its ancestors, its descendants and nodes of the same position.
   Taken out first: a constant, the node's own value, and the mean error of the whole search (seen from the mover and from White). Key, weight and shrinkage are chosen on the fitting games; all five keys together is a sixth choice.
   **Bar: 5% of the remaining squared error, both for nodes with 64 visits and for new leaves** (there ancestors count too, for a new leaf may use them). Leaves are what the correction would act on.
   Control: the same keys dealt out anew among the nodes of the tree. Planted: a random offset for each key in each tree, in the nodes' errors and in the truth, worth 10% of the squared error.
2. **Fading.** Trend = mean now less mean at half of the visits. **Bar: 5% of the squared error of the mean** (after a constant and a factor, which are free), averaged over the three sizes, **with one sign at all three.** Also read, no second chance: weights falling geometrically over eight parts of the visits.
   Control: trends dealt out among nodes of the same size. Planted: a share of the trend added to the truth, worth 8%.
3. **The node's record.** Columns: the mean over eight parts of the visits, spread, own value, both nets' values, the five most visited moves (prior, share and value, now and at half the visits), policy surprise, the nets' disagreement at the node and below it, depth, proven moves,
   finished games, check, clock, material, number of moves. Models: ridge with squares, a net with 16 hidden units, boosted trees (more than the engine could afford, so kind to the idea); chosen by cross-validation on the fitting games. **Closed under 10% of the squared error of the mean** (after a constant and a factor), all three sizes together.
   Control: records exchanged between nodes with nearly the same mean and size. Planted: a crooked function of the record in the truth, worth 15%.
4. **Policy learning in the tree.** Replay in order of simulations: each node that reaches a visit mark gives one step on the last layer, `rate * (share - prior) * h`. A node opened later gets its prior from the changed layer. Loss: cross-entropy of its own fresh search's visit shares, over legal moves. Left out: nodes whose position has taught.
   Compared with **one standing correction**, made the same way over all fitting trees (with the best temperature) and applied to all; learning starts from it. Rate, marks (32, 128, 512, 2,048 up or only some) and decay are chosen on the fitting trees.
   **Bar: 0.030 lower loss than the standing correction, lower end above 0.015.** Under 0.015 closed, between closed too.
   Control: steps of another game's tree. Planted: a tendency for moves that belongs to the tree, in teachers and truth alike, which by itself is worth 0.06.

For whatever passes, and where the log allows it for the others: in how many trees would the root's move change? Visits are worked out from the exploration formula with the old and the new values, so both sides carry the same simplification.
