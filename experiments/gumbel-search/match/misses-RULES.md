# Why does our search miss the moves that lose games? (rules written on 29 December, 18:00 UTC, before any search was looked at)

Ordered by the coordinator, after `losses.py` (174 of 196 losses to Jackal with one move that cost 1.5 pawns or more, no control group). Answer wanted: which net to train next.

**Truth**: Rustduck 2bfc4f3d. Every turn of ours in the 196 lost games at 100,000 nodes; the miss is the costliest move of the losing stretch, as in `losses.py`. Position before it and after it again at 400,000:
kept if the move still costs 150 centipawns or more. The *good move* is Rustduck's best at 400,000. The cost of any other choice: that score minus the one after the choice (400,000 too, scores cut at +-1000).
**Control**: for each miss a turn of the same game where our move cost under 30 at both node counts, same phase (pieces besides pawns and kings: 9+, 5-8, 0-4; else any), score nearest to that of the miss, not used twice.

**Searches**: today's nets and settings, fresh tree, history of the game, 60,000 simulations (a game's average), then 4, 16 and 64 times that (64 only for misses unsolved at 16). A choice is *right* if it costs under 75, *wrong* from 150.

**Causes**, for misses that the fresh search at 60,000 repeats (wrong). *Reply*: Rustduck's best move after our choice. First that fits:
- (d) *clock or chance*: not repeated: the fresh search is right. Shown with the time used for that move against the game's average of its neighbours.
- (a) *policy*: the good move has a prior under 2% and under 1% of the visits; or the reply has a prior under 3% and under 5% of the visits after our choice.
- (c) *too few visits*: right at 4 times the simulations.
- (b) *value*: the rest: both moves are looked at and the values stay wrong.

**Help**, one part at a time, 60,000 simulations, on the misses repeated and on the controls:
- *policy*: the good move and the reply get the highest prior of their node (then all are scaled to 1). Placebo on the misses: the same for another move drawn at random in both places.
- *value*: when a node reaches 32 visits its mean is replaced by Rustduck's 5,000-node score (tanh(cp / 297)), all the way up; so every part of the tree of 32 visits is worth what Rustduck says.
  Placebo: none; this help brings a search of its own, more than any net can give, so its share is a ceiling and not to be read as what a value net would repair.
- *visits*: 4 times the simulations, for comparison.
*Repaired*: right with the help. On controls: how often the choice is wrong without and with it.

**Bar** for "train this net next": its help repairs at least 40% of the repeated misses, and clearly more than the other (95% interval of the difference, drawn by game, above 0). Added by me: more than its placebo too.
