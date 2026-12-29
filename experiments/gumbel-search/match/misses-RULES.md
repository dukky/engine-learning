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

## Afterwards (written 29 December, 19:00 UTC, with the first result known: value 56%, policy 13%): is it the value *net* or the judge's search?

Exploratory, no bar. On the same positions, the value help again with weaker judges: Rustduck at 500, 50 and 1 nodes (1: about its net alone, no better than what our leaves have: the placebo missing above), and
the 5,000-node judge moving the mean only a fifth of the way. If the help is worth much less from judges without a search, a better value net of our size will not repair these moves.

# Results (29 December, 19:15 UTC, MacBook, one process, 80 + 12 minutes)

165 misses in 196 lost games; 136 confirmed at 400,000 nodes; 163 controls. The fresh search at 60,000 simulations repeats 116 (85%) of the 136 and is wrong on 3 of the 163 controls.
Causes of the 136: value 59 (43%), policy 42 (31%: the reply 31, our move 7, both 4), too few visits 15 (11%), not repeated 20 (15%). Of the 89 not right at 16 times the simulations, 64 times solves 13.
The games were played with own-B, the searches here use K186, so "not repeated" holds more than clock and chance. Time for the move against its neighbours: 1.08 (repeated), 1.14 (not repeated), 0.81 (controls).

| help | repaired of 116 | wrong on 163 controls |
|---|---|---|
| none | 0 (by definition) | 3 |
| policy: the good move and the reply first | 13% [7, 20] | 1 |
| placebo: random moves first | 0% | 2 |
| 4 times the simulations | 16% [10, 23] | 1 |
| 16 times | 26% [18, 34] | 2 |
| value from 5,000 nodes at nodes with 32 visits | **56% [47, 65]** | 0 |
| the same, only a fifth of the way | 25% [17, 33] | 2 |
| value from 500 nodes | 38% [29, 47] | 4 |
| value from 50 nodes | 37% [28, 46] | 12 |
| value from 1 node | 12% [7, 18] | 26 |

By the bar, value is the cause (56%, 43 points more than policy [33, 53]). But the bar was meant to choose a net, and for that it says less: a static judge (1 node) repairs 12% and spoils 26 controls, so what
repairs these moves is mostly the search behind the value. The judge of the help is the judge of the truth, which flatters every row of value help.
