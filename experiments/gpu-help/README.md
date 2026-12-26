# gpu-help

Can a graphics card do anything useful for one game of Rustduck while the CPU searches as normal? Before a helper is built,
its **ceiling** is measured: what would perfect help be worth? The helper is a small search on the CPU whose nodes are not counted.
Engine: Rustduck 4cb09edb + branch `help-ceiling` (`src/help.rs`, all off by default, with everything off or the helper unused the search
is node for node the same).

## My list, written before the other experiments were read in detail (26 December)

| | what the card would do | its ceiling is measured by |
|---|---|---|
| a | a better evaluation of the few nodes with much depth left | `HelpEval` |
| b | that better evaluation passed down: its difference to the net's value corrects every evaluation below the node | `HelpLeaf` |
| c | a better first move there | `HelpMove` |
| d | knowing the first move is right, reduce the others there more | `HelpRest` |
| e | a value far outside the window: search less there | `HelpFar` |
| f | its small searches used as hash entries (cutoffs) | `HelpCut` |
| g | a second opinion on the chosen move or on when to think longer (MCTS on the card) | later, offline: is it right where the search is wrong? |
| h | work on the opponent's time: all replies, or the deep nodes of the next move | the delay arms: answers that arrive too late for one move serve the next |
| i | endgame tables made on the card for the material on the board | not measured: few games reach it, and tables on disk do the same |

## What published work says

- No paper was found on a large network on a card beside an alpha-beta search on the CPU.
- A bot on Lichess (NNUEandTheVoices) says in its profile that it does just that: a CPU engine, and a large Lc0 net on a card whose policy orders moves near the root and
  shapes pruning and whose value corrects the evaluation. No strength figures were found (known from a search summary; the page itself could not be opened).
- Rapfi (Gomoku, arXiv 2503.13178) uses a policy net to order moves and to set the depth inside alpha-beta, on the CPU.
- Maddison et al. (Go, arXiv 1412.6564): a big net that answers late beside an MCTS is clearly weaker than one that answers at once.

## How many deep nodes there are

Means of 20 middlegame positions, nodes left after hash cutoffs (`count.py`). A 1080 Ti makes about 12 M nodes a second in small
searches, so 12,000 answers of 1,000 nodes, but each takes some 0.17 s or more; a net answers in about a millisecond.

| depth left at least | 20,000 nodes: visits / positions | 100,000 nodes | 2.75 M nodes (1 s of a 9600X thread) | 1 s: first met at depth 6 or more at least 0.2 / 1 / 10 / 170 ms before |
|---|---|---|---|---|
| 6 | 323 / 166 | 2,830 / 1,550 | 147,000 / 89,000 | |
| 8 | 57 / 38 | 913 / 473 | 66,000 / 38,000 | 37 / 36 / 32 / 17% |
| 10 | 1 / 1 | 220 / 117 | 27,700 / 15,200 | 69 / 68 / 63 / 39% |
| 12 | | 33 / 21 | 10,900 / 5,600 | 87 / 86 / 82 / 62% |
| 14 | | | 4,200 / 2,100 | 95 / 95 / 92 / 79% |

So depth 6 at 20,000 nodes is about what depth 10 to 11 is in a one-second search (0.8% and 0.6% of the nodes).

## Step 1, fixed before the first game (26 December, 09:25 UTC)

**Question.** What is ideal help at the nodes with much depth left worth, in games, and how much of it is lost when it comes late?

**Games.** Rustduck with help against the same Rustduck without, 20,000 nodes a move each, 16 MB hash, UHO openings in one fixed random order, both colours,
the helper's nodes not counted. The helper is a search of 1,000 nodes (own tables, 16 MB, kept through the game), one answer a position,
asked at every node with 6 or more plies left. Result: Elo with 95% interval from pairs. First round: **500 pairs an arm**, all read at the end.

| arm | use of the answer |
|---|---|
| `two` | no help, 40,000 nodes: the scale |
| `eval` | its score is the node's static evaluation |
| `leaf` | half of (its score - static evaluation) added to all evaluations below, only if its move is quiet |
| `move1`, `move2` | its move first where the hash table has none / always |
| `both` | `eval` and `move2` |
| `rest` | `move2`, and the other quiets reduced one ply more there |
| `far` | score further than 40 cp a ply outside the window: two plies less |
| `cut` | as an exact hash entry of the depth it reached |
| `evalR`, `leafR`, `move1R` | controls: the error found at another node, or a random legal move |

**Second round** (new openings, 1,000 pairs): the best arm, or the best two uses together, with 1,000 and with 10,000 nodes a question (the latter 300 to 500 pairs, it is slow). **Third:** the best
arm with answers from the second visit on, and 550, 2,750 and 13,750 nodes late (0.2, 1 and 5 ms of a 9600X thread). **Fourth:** the best arm at 100,000 nodes, from depth 8.

**Marks.** *Closed* if in the second round no use of ideal, instant help reaches +20 Elo with the upper end of its interval also below +30. *Worth going on* if the second round gives +20 or more with
the lower end above zero, and the sign holds at 100,000 nodes. In between: said as it is. A use is believed only if it is clearly ahead of its control.
Arms are chosen in round one and judged in round two only, because the best of twelve looks too good.

**Added 09:30 UTC, after `two` (about +156 Elo for twice the nodes) and before any arm with help:** at 20,000 nodes a gain in Elo is cheap. Each arm is therefore also given
as *worth how many times the nodes* (`2^(Elo/156)`), and the fourth round has a `two` of its own. A gain of 20 Elo at 100,000 nodes, where a doubling is worth 76 to 94, means 1.16 to 1.20 times
the nodes; the same factor is 33 to 41 Elo here. An arm that has +20 but less than that factor would probably miss the mark in long games.

## Step 3, the second opinion, fixed 26 December before its first full run (`second.py`)

**Question.** Is our MCTS, with what the 1080 Ti would give it in a second (233,000 simulations, the measured rate), right where Rustduck's 1-second search (2.75 M nodes) is wrong?
**Positions.** 300 from ladder games (numbers 2000 to 2299 of the list in `../gpu-playouts`, not used there), all on the CPU with fixed work.
**Judge.** Rustduck with 27.5 M nodes on each chosen move alone. It shares the search's blind spots, which favours the search over the MCTS.
**Control.** A second Rustduck search of the same size with three constants changed: what any second opinion of equal strength gives.
**Figures.** Where the choices differ: how often the MCTS move is judged better, by how much; the gain of an ideal chooser between the two moves
(the most a second opinion could give) for the MCTS and for the control; whether disagreement marks positions where the search's move loses more than elsewhere.
**Mark.** Worth a match only if the ideal chooser with the MCTS gains clearly more than with the control (95% interval of the difference above zero), or if the least-squares weight of the MCTS's
opinion beside the search's own score is above zero with its whole interval.

**Changed 26 December, 09:51 UTC, while `leaf` was running and stood at -64 [-87, -40] after 199 pairs.** The Mac is shared and games take twice as long as planned. From here every arm is
read at 250 pairs; it goes on to 500 only if the upper end of its interval is +10 or more. `leaf` was stopped. The controls come last.

**09:52 UTC: that `leaf` result is void.** A fault: a node's correction stayed in place for its siblings and added up. Mended in the engine branch; `leaf` is played again, and with 20%
instead of 50% (`leaf20`, new). The other arms do not use this correction and are not affected.

## Round one, results so far (26 December, 14:25 UTC)

20,000 nodes a move, instant and free answers at nodes with 6 or more plies left. Twice the nodes: +148 [+134, +162].

| arm | nodes an answer | pairs | Elo (95%) |
|---|---|---|---|
| `both` | 1,000 | 500 | -3 [-16, +10] |
| `rest` | 1,000 | 500 | +4 [-10, +18] |
| `leaf`, repaired | 1,000 | 250 | -13 [-32, +6] |
| `cut` | 1,000 | 500 | +16 [+4, +29] |

The 1,000-node answers cost about 8 times the CPU's own nodes; the 1080 Ti makes 4 to 5 times as many nodes as one 9600X thread, and each search takes it some 0.2 to 0.4 s.

Order changed at 11:15 UTC, after `both` and `cut`: the arms with 10,000 nodes an answer (150 pairs, `cut10k` and `both10k`) come before the remaining single uses.
