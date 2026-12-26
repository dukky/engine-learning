# gpu-help

**Verdict (26 December 2026): closed. No way was found for a GTX 1080 Ti to help one game of Rustduck by 20 Elo, and nothing here justifies a prototype.** The card itself was never used: the ceilings, measured on the CPU with free and
mostly instant help, were already too low, or needed far more work than the card can do.

| route | best result (95%) | verdict |
|---|---|---|
| searches on the card as better evaluation, first move, reductions or a correction passed down | -13 to +4 Elo, each free and instant, 20,000 nodes a move | closed |
| searches on the card as hash cutoffs | +16 [+4, +29] free and instant at 20,000 nodes (1.08 times the nodes); as the card could do it: 1.00x [0.99, 1.02] at 1 s, 1.09x [0.97, 1.25] at 10 s | closed |
| our policy net sparing late quiet moves | -0.3 [-12.4, +11.7], free and instant, 50,000 nodes | closed for this net |
| MCTS as a second opinion | its move is judged worse 63 times, better 27 times; no more use than a second search of our own | closed |

**Not proven:** a much larger net trained for this job (the ceiling with perfect knowledge of wrong reductions at 6+ plies is +46 [+30, +63] at 50,000 nodes, by the search agent); other uses of a net, such as sparing or skipping other kinds of moves; long games (nothing was
played above 50,000 nodes a move); a much faster card; a better choice of which nodes to search ahead. Several planned arms were not played, see below.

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

## Round one, results (26 December, 14:25 UTC)

20,000 nodes a move, instant and free answers at nodes with 6 or more plies left. Twice the nodes: +148 [+134, +162].

| arm | nodes an answer | pairs | Elo (95%) |
|---|---|---|---|
| `both` | 1,000 | 500 | -3 [-16, +10] |
| `rest` | 1,000 | 500 | +4 [-10, +18] |
| `leaf`, repaired | 1,000 | 250 | -13 [-32, +6] |
| `cut` | 1,000 | 500 | +16 [+4, +29] |
| `cut10k` | 10,000 | 150 | +218 [+197, +241] |

The 1,000-node answers cost about 8 times the CPU's own nodes; the 1080 Ti makes 4 to 5 times as many nodes as one 9600X thread, and each search takes it some 0.2 to 0.4 s.

Order changed at 11:15 UTC, after `both` and `cut`: the arms with 10,000 nodes an answer (150 pairs, `cut10k` and `both10k`) come before the remaining single uses.

### Help by search on the card: closed (decision of the coordinator, 26 December, 14:23 UTC)

- With answers from 1,000 nodes, already about 8 times the CPU's nodes and more than a 1080 Ti has to give, no use reaches +20 Elo at 20,000 nodes, where a doubling is worth 148. The best, `cut`, is worth 1.08 times the nodes.
- `cut10k` shows that hash answers do pay when they are deep enough, but at about 80 times the CPU's nodes and with no delay: +218 is what 2.8 times the nodes would give.
- **Not played, so not known:** `far`, `move1`, `eval` and `move2` alone, `leaf20`, `both` from 10,000 nodes, the controls with random help, late answers, 100,000 nodes a move. The plan's second round was not played either, so the
  mark fixed for closing was not formally applied. The reason to stop is the cost: help that is late or searched on this card can only be worth less than these rows.
- What it does not prove: anything about a net on the card that knows something the search does not. `both` stands in for one only as far as a 1,000-node search does.

## The net route: one offline test, fixed 26 December before any figure was seen

**Question.** Does our own policy net (policy-2048-long of the MCTS) pick out late quiet moves that the search wrongly reduces, better than the search's move history does?
**Why.** By the search side's games at 50,000 nodes, knowing every wrongly reduced quiet is worth +63 Elo, those with 6 or more plies left +46, knowing 35% of the reduced ones +10. A small net on the card could look at each such position in time.
**Data.** Late quiets at nodes with 6 or more plies left, labelled wrongly or rightly reduced; if possible from the search agent. Positions are split by root position into five parts; every figure is out of sample.
**Compared.** (h) a logistic fit on what the search has: main and continuation history, move number, depth, reduction; (p) the net's probability and rank of the move alone; (hp) both.
**Mark, all three needed:** AUC of (p) above that of history alone, 95% interval of the difference above zero; AUC of (hp) above (h) by at least 0.03 with its interval above zero;
(hp) finds at least 35% of the wrong ones while marking at most 5% of the right ones. Control: the net's values dealt to other moves of the same position.
A small gain in ranking is a no: a model with AUC 0.94 for skipping moves still lost 18 Elo in games (Rustduck branch `budget-search-1226`, docs/budget-search.md). A pass would only justify a proposal, not a build.

### Net test, first result (search agent's list: 270 positions, 200,000 nodes each, 24,216 wrong, 129,639 right rows standing for 40 each; 0.46% are wrong)

The comparison fixed above. Out of sample, 95% by resampling root positions:

| ranked by | AUC | found at 1 / 2 / 5% of the right ones marked |
|---|---|---|
| main and continuation history alone | 0.584 [0.576, 0.592] | 3 / 5 / 11% |
| (h) with move number, depth, reduction | 0.693 [0.685, 0.701] | 4 / 8 / 17% |
| (p) the net alone | 0.841 [0.834, 0.848] | 8 / 15 / 30% |
| (hp) both | 0.860 [0.853, 0.866] | 10 / 17 / 35% |
| control: (h) and another move's net values | 0.700 [0.692, 0.709] | 4 / 8 / 18% |

The three marks are met, the third only just (35%). **But (h) was too weak a rival:** it lacks what the search has at hand for free, the evaluation against alpha before and after the move and the node type. And at 5% false marks there are about
30 of them for every wrong reduction found.

**A stricter check, fixed before its data were looked at:** the same on my own labels (300 other positions, 2.75 M nodes each), the rival now also having both evaluations against alpha, cut and PV node, improving, hash move, check. Read where it would be used, at 0.3% of the
right ones marked: there the search agent's model found 24% and still gained nothing in games (-2.2 [-8.8, +4.4]). The net counts as adding something only if the rival with the net finds at least 1.5 times as many there as the rival alone.

**Result of the stricter check** (300 positions, 7,555 wrong; here "wrong" includes those the reduced search would have found itself):

| ranked by | AUC | found at 0.3 / 1 / 2% of the right ones marked | the same, only misses of 30 cp or more (509) |
|---|---|---|---|
| all the search has | 0.936 [0.932, 0.939] | 9 / 22 / 35% | 41 / 59 / 67% |
| all that and the net | 0.955 [0.953, 0.958] | 13 / 32 / 48% | 48 / 62 / 71% |
| control: another move's net values | 0.936 [0.933, 0.940] | 8 / 22 / 36% | 41 / 58 / 67% |

At 0.3% the net finds 1.52 times as many [1.31, 1.79]: over the mark of 1.5, but the interval is not. On the misses that matter it is 1.16 times [1.07, 1.29]. (A first fit gave 1.61 [1.40, 1.90] for all, and
did not settle for the large misses; the penalty was raised for both.)

## The net in the search, free and at once: fixed 26 December, 14:32 UTC, before any game

Ranking has misled before, so games decide. The policy net runs inside Rustduck at every node with 6 or more plies left where a quiet is about to be reduced; neither its time nor its nodes count. A quiet whose fitted score is above a line is searched
unreduced, everything else is unchanged. The lines are those that mark 0.3% and 1% of the rightly reduced quiets in the labels above. 50,000 nodes a move, 500 pairs an arm, same openings, against plain Rustduck:

| arm | score | line |
|---|---|---|
| `net03`, `net1` | all the search has, and the net | 0.3%, 1% |
| `own1` | all the search has | 1% |

**Mark.** +20 or more with the lower end above zero in `net03` or `net1`, and ahead of `own1`: propose a prototype on the card. Below +10 in both: the net route is closed for today's net. In between: said as it is.

### Result, 26 December, 15:39 UTC: the net route is closed for today's net

50,000 nodes a move, 500 pairs an arm at their planned length, the net free and instant:

| arm | Elo (95%) |
|---|---|
| `net1`: with the net, 1% false marks | **-0.3 [-12.4, +11.7]** |
| `net03`: with the net, 0.3% | **-3.8 [-16.3, +8.6]** |
| `own1`: the same without the net, 1% | -10.4 [-22.7, +1.8] |

Both are below +10, so the mark closes it. The net's knowledge is real (it ranks better, and `net1` came out ahead of `own1` by 10, which is within the noise), but it is far too little: about 13 to 33% of the wrong reductions found, paid for with
unreduced searches of moves that were rightly reduced. A gain of 20 Elo is excluded at this setting, one of a few is not.

**What it does not prove.** One way of using the net (sparing late quiets), one net (2,048 wide, made for the MCTS), two lines, 50,000 nodes a move. A much larger net could rank better; training one needs the owner's word, and nothing here
suggests how much it would gain: knowing every wrong reduction at these nodes, without a single false mark and for free, is worth +46 [+30, +63] in the search agent's games at 50,000 nodes.

### Second opinion, result, 26 December, 17:06 UTC: closed

300 positions. Judge: 27.5 M nodes on each chosen move. Points are `1 / (1 + 10^(-cp / 300))`, in thousandths a position; 95% by resampling positions.

| second opinion | differs | judged better / worse / equal | off by 20 cp or more: better / worse | always taking its move | ideal chooser between the two |
|---|---|---|---|---|---|
| MCTS, 233,000 simulations | 105 | 27 / 63 / 15 | 6 / 29 | -7.8 [-12.0, -4.1] | +2.7 [+1.4, +4.1] |
| second Rustduck search, 2.75 M nodes | 63 | 31 / 26 / 6 | 7 / 4 | +1.6 [-0.2, +3.5] | +3.3 [+1.8, +5.0] |

- The ideal chooser gains no more with the MCTS than with a second search of our own (difference -0.6 [-2.1, +0.9]): first mark missed.
- The second mark, a least-squares weight beside the search's own scores, could not be computed as written: the rivals have no score from the 1-second search. In its place: where the MCTS differs, its move is judged 12 cp worse on average [-18, -6].
- Where it disagrees the search's own move is indeed worse than elsewhere (loss 16.0 against 8.9, difference [+1.8, +12.7]), but the second search shows that as well (18.7 against 9.4), and by the results in `../gpu-playouts` so does the gap
  between the search's own scores, for free.
- Not proven: the judge is Rustduck and shares its blind spots, which favours Rustduck's move.

### A last check at the real size of a search, fixed 26 December, 17:07 UTC, before its run

All ceiling games were short searches. How much sooner does a search of 2.75 M nodes (1 s) reach its depth when a helper's answers are hash cutoffs? 40 positions (numbers 2400 to 2439), nodes to the deepest iteration both finish, geometric mean:
`all1000` every node with 6 or more plies left, 1,000 nodes, at once; `all10000` 10 or more plies left, 10,000 nodes, at once; `card` as a 1080 Ti could do it: 1,000 nodes, one answer every 278 nodes of the CPU, 1.1 M nodes (0.4 s) late, asked again when not deep enough.
The first two are far more than the card can do (about 30 and 55 times the CPU's nodes). **Below 1.15x in `card`: the hash route is closed at this size too.**

First run (17:32 UTC): `all1000` 1.03x [0.90, 1.16], `all10000` 1.04x [0.91, 1.18]. `card` gave 1.00x [0.98, 1.01] but used only 39 of 13,831 answers: my model let questions wait up to 0.4 s before their own 0.4 s. A real program would drop them.
So `card` is run again with at most 64 waiting, and added at 10 s (27.5 M nodes, `card10`, the same positions). Same rule: below 1.15x is closed.

### Last check, result, 26 December, 17:50 UTC: closed

| 40 positions, nodes to reach the same depth | speed-up (95%) | answers given / used, mean |
|---|---|---|
| `all1000`, 1 s | 1.03x [0.90, 1.16] | 87,106 / 142,933 |
| `all10000`, 1 s | 1.04x [0.91, 1.18] | 16,432 / 29,704 |
| `card`, 1 s | 1.00x [0.99, 1.02] | 9,937 / 29 |
| `card10`, 10 s | 1.09x [0.97, 1.25] | 98,958 / 1,186 |

Both `card` rows are below 1.15x. The interval at 10 s does reach above it. Few answers are used because they are asked for only when the search is already at the node; asking ahead was tried in `../gpu-single-game` (1.03x, 3 positions). Even instant
answers for every node gain little at this size: 1,000 or 10,000 nodes are not deep enough for the nodes where cutoffs would save much. The helper starts each position empty here; in a game it would also keep answers from the move before.
