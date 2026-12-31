# One log of our own search trees, to decide four ideas before building them (31 December 2026)

> RESULT PLACEHOLDER: this part is written after the log is read. Everything under "Rules" was committed before.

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
