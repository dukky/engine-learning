# What the search needs from a value net: rules (22 Dec 2026, 12:45 UTC, before any number)

- **Positions** (one in five for the tree dumps, all for the searches): two random plies per game, our engine to move, from the 1,200 games of question 1 (MATCHES.md; p1 + v1 against
  v2-engine, 10+0.1). Never used for training. Games are split by opening into a choosing half and a reporting half (hash of the
  start FEN); calibrations are fitted on the first, every quoted number comes from the second. Intervals resample whole openings.
- **Leaves**: p1b + v1, today's settings, game history, 40,000 simulations, fresh tree (`MCTS_LEAFDUMP`). Kind U: 100 leaves drawn
  from the whole tree (what the net sees). Kind S: 12 leaves from the subtree of each of the four most visited root moves with
  200 visits or more (what averaging does).
- **Reference**: Stockfish 18 as a black box, 1 thread, fresh hash, its expected score (win + draw / 2): 100k nodes for leaves,
  200k nodes for the moves played in (4); 300 leaves also at 1M for the noise of the reference.
- **Calibration**: each value gets a slope and an offset on its logit, fitted to the expected scores of the choosing half
  (log loss), so scale differences are not counted as errors. A mix is built as the engine builds it, then calibrated.
- **Bias and noise**: error of a leaf = calibrated value - reference, from the root side. Within a subtree the error variance splits
  into a part shared by the subtree (bias, stays however many leaves are averaged) and the rest (averages out): one-way random
  effects. "Shared by v1 and the NNUE" = correlation of the two bias parts.
- **Candidate offline scores**, all four reported whatever they show: (1) rank correlation on U leaves, (2) log loss on U leaves,
  (3) bias of the *difference between sibling root moves*, (4) expected score lost per move by real searches at 8,000 simulations on
  the same positions, judged by Stockfish at 200k nodes.
- **Test against known games** (fixed simulations): mix > NNUE only (-80) > own net only (-349); net weight 0.35 (r5's own head) > 0.5
  (-48) > 0.65 (-118); not separated in games: 0.2 vs 0.35, v2 vs v1 in the mix. A score passes if it orders every separated pair
  correctly with an interval excluding zero for the pairs of 80 Elo or more, and does not separate the tied pairs by more than their games allow.
