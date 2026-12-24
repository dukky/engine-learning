# gpu-single-game

Can one graphics card make the alpha-beta search of a SINGLE chess game strong? `../gpu-search` runs Rustduck's whole
search on a card with one independent game a thread: 12-14 M nodes/s on a GTX 1080 Ti in all, but only about 400 nodes/s a
thread at full load. Here all threads must share one tree.

## What counts as success (fixed 24 December, before any measurement)

At equal wall time a move, 1 s and 10 s:

- **"It works":** clearly stronger than ONE thread of a Ryzen 5 9600X, on the GTX 1080 Ti. In numbers: the depth a
  single thread completes in that time is reached at least **1.5 times** sooner (geometric mean over positions, 95%
  interval above 1.2), and the move chosen agrees with an independent deep search at least as often.
- **"Worth having":** the same against all 12 threads, on a current card (RTX 5090).
- Below 1.0 on the 1080 Ti for every design: a "no" for that card.

Reference speeds: one 9600X thread 2.75 M nodes/s (the range 2.4 to 3.0 is also reported); all 12 threads count as 6 times one
thread in time to depth (a guess on the generous side for the card: a shared-table search on 6 cores rarely gets more).

## Time model for the simulator

From the card's own runs at 1,000 nodes a move (4,096 / 16,384 / 30,000 lanes: 9.0 / 13.2 / 14.0 M nodes/s) a lane needs
191 us + 0.0648 us x lanes for a node; the three points lie on that line within 1%. At 1.42 passes a node a pass (one step
kernel and one net batch) takes **134 us + 0.0456 us x active lanes**. Below 4,096 lanes this is extrapolated until measured.
5090: 80 us + 0.0065 us x lanes; the slope from its 95-111 M nodes/s at 110,000 lanes, the 80 us a guess.

## Pure alpha-beta on the card for one game: closed, too slow

The simulator (`sim.cpp`, `tree_lane.h`, `tree.h`) runs the real search and the real net in N lanes that share one hash
table and one set of histories, all in steps of the card's time model. With one lane its depth, score, move and node count
equal Rustduck's own at every depth compared (68 of 68 iterations in 10 positions). Time to depth against one 9600X thread
(2.75 M nodes/s) on a 1080 Ti:

| design | lanes at work | 1 s a move | 10 s a move |
|---|---:|---:|---:|
| one lane | 1 | 0.002x | |
| every lane searches the root, moves another lane is on are put off | 32 / 256 / 1,024 / 4,096 | 0.004 / 0.004 / 0.003 / 0.001x | |
| moves after the first go to other lanes, from depth 3 | 5 to 50 | 0.004x | 0.012x |
| the same, all moves of expected all-nodes at once | 7 to 70 | 0.005x | 0.013x |
| also null move and second move beside the first, four iterations at once, several steps a launch | 400 to 2,000 | 0.05x [0.03, 0.08] | **0.07x [0.04, 0.13]** |

10 positions at 1 s (8 in the last row), 10 at 10 s (4 in the last row, stopped there). 30,000 lanes at the root were not run. A
5090 was not simulated for these designs: its steps are not known to be much shorter, only wider, and width is not what
is missing.

**Why.** Rustduck's tree is narrow: depth 14 takes about 110,000 nodes, so there is work for only tens of lanes unless most of it
is guesswork. What counts then is the longest chain of steps that must follow each other, and a step takes about 134 us
(first extrapolated from runs with 4,096 and more lanes, then measured, see below), in which a CPU thread searches 370 nodes. With steps of 30 us one
position reached depth 19 instead of 14 in 5 s, still far behind. The rule set by the coordinator (under 0.1x at 10 s: close it) applies.

Simplified in the lanes' favour: no lost updates between lanes, results arrive at the next step, handing out work is free.

### Small searches under a best-first top tree

Built (`batch=1`), run on 6 positions at 1 s with 6-ply leaves: 3 of 6 moves equal to the deep search. Too few to judge. Not pursued.

### The card as the CPU's helper, through the hash table

The nodes where the CPU's search goes from more than 7 plies to 5-7 are searched ahead by the card, one to three plies deeper than
last time. The CPU uses the results for cutoffs only, from a table of their own (`help=2 apart=1`): **1.03x [0.72, 1.46]** on 3 positions at 1 s;
with a card ten times as fast against the CPU 1.28x [1.00, 1.65] on 6. In two positions about a fifth of the CPU's nodes lie below
such a node met before at the same depth or one less, a quarter to two fifths below one never met: the next iteration is hard to foretell.
Mixing both tables made the CPU reach its depths later in the few positions tried, perhaps because moves from the table switch off
reductions; so depth is then no fair measure.

## Fitting the net to the game while it is played

**The idea.** Take positions from the search just made, label each with a small search of its own (work a card is good at), and fit a
linear correction of the evaluation on the 1,536 inputs of the net's head. Use it from the next move on. Today's net (engine b8b47ba6,
layout `a+skip`) already has one first-layer neuron that goes straight to the result, so the correction could be added to its weights.

`adapt.cpp` measures the error, `amatch.cpp` plays games at equal nodes (the labels' nodes are not counted), `nettest.cpp` checks the
net: its evaluations differ by 0.31 cp on average from the trainer's floating-point ones on 2,000 positions; they were not
compared with the engine's own. The search around it is that of engine e9f66702. `positions.txt` holds the positions; the figures
are for its first 12 lines (numbers 0 to 11), the fits "on other games" for the matches used lines 100 to 159.

```sh
./build.sh
./bin/adapt NET:a+skip positions.txt 0 12 1 300000 1000 3000          # first last step, nodes of the search, of a label, labels
./bin/adapt NET:a+skip positions.txt 0 12 1 1000000 1000 3000 1000 curve
./bin/adapt NET:a+skip positions.txt 100 160 1 200000 300 1500 300 general.w   # a fit on many games, to a file
./bin/amatch NET:a+skip BOOK.epd kind=1 weights=general.w pairs=300 nodes=20000 # kind=2: fitted during the game
```

`BOTH_SIDES=1` gives the first form of the fit, which must not be used: see below.

**Error is not Elo.** In its first form the fit on other games lowered the error by 14% and **lost 156 Elo [-243, -85]** over 19 pairs
of games (stopped there on purpose, not a planned length). Its weights show why: an offset of +68 cp for the side to move and
weights of mostly the same sign for both sides, so that it no longer was one score seen from two sides. The labels invite
this: a search nearly always finds the side to move something. `one_score` in `common_sim.h` now allows only what
counts for one side and equally against the other. All error figures before this paragraph's change are inflated by it.

With one score for both sides (12 positions, 3,000 labels of 300 nodes, tested on 2,000 positions of the next move's tree with 1,000-node
labels), the squared error falls by 3.0% with the correction history, **7.4% with the fit on this game**, 3.4% with the fit on other games
(both on top of the correction history). Of the 21% and 14% above, most was the bonus for the side to move.

**Games, fixed on 24 December before they start:** 300 pairs an arm at 20,000 nodes a move against the plain net, quiet labels only (the
label search's best move is no capture): (b) the fit on 60 other games, (c) the fit on this game, 300 labels of 300 nodes a move, the last
6,000 kept, used from the next move on. Read at 300 pairs, not before; (c) minus (b) is what this game itself adds.

(d), added at 20:18 UTC after 12 pairs of (c) at about -110: the same as (c), but what the correction history already adds is taken off before the
fit (`joint=1`), as in `adapt.cpp`; in (c) both learn the same error. Also 300 pairs. (c) goes on to its end.

(e), fixed at 20:55 UTC before it starts: ten times the labels, made by the 1080 Ti: 3,000 labels of 300 nodes a move, the last 9,000 kept, otherwise
as (d). 200 pairs, read at the end. `gmatch.cpp` plays all games side by side, `label_server.h` (with `-DLABEL_SERVER` in
`../gpu-search/cuda/rdsearch.cu`) answers it from the card. The labels' searches use the card's small tables, empty for each label.

### The step's time, measured on the 1080 Ti

`results/card-timing-2026-12-24.txt`, 1,000 nodes a move, one step a launch, 8 s each, two rounds, games just out of their openings:

| lanes | 32 | 128 | 512 | 1,024 | 2,048 | 4,096 | 8,192 | 16,384 | 30,000 |
|---|---|---|---|---|---|---|---|---|---|
| assumed, us a node and lane | 193 | 199 | 224 | 257 | 324 | 456 | 722 | 1,253 | 2,135 |
| measured, first round | 171 | 191 | 260 | 284 | 324 | 413 | 655 | 1,077 | 1,809 |

So few lanes do not make a step much shorter, as the simulator assumed. With steps of 40 us instead of 134 the best design reaches 0.12x [0.07, 0.20]
at 10 s in the simulator (3 positions).

### Games with the fit so far (20,000 nodes a move, against the plain net)

| | pairs | Elo (95%) | |
|---|---:|---|---|
| (b) fit on 60 other games | 300 | -2.3 [-19.5, +14.8] | planned length |
| (c) fit on this game, 300 labels a move | 227 | -19 [-38, -1] | stopped early on request |
| (d) the same without what the correction history adds | 207 | -13 [-32, +7] | stopped early on request |

The two stopped while behind, so they say "no gain", not how much is lost.

### Ten times the labels, made by the 1080 Ti: no gain

(e), at its planned length: 3,000 labels of 300 nodes a move, the last 9,000 kept, 200 pairs: **-3.5 Elo [-24.2, +17.2]**. The card made 75.5 million
labels in 2,012 s of waiting (11 M nodes/s with all games together), no search ran out of room, and in a check afterwards 5,000 of 5,000
labels were the CPU's own. With 200 pairs a gain of 20 Elo or more is unlikely, a small one is not excluded. The labels cost the corrected side
nothing here, so an equal-time match could only be worse. Old hash entries kept evaluations made with older weights; that was never tested apart.

**So the card adds nothing we could measure:** more labels lower the error further (quiet positions, against the correction history alone,
6 positions: 300 labels -3%, 3,000 -8%, 10,000 -11%; `results/label-curve-quiet.txt`), but the games do not follow.

## All ideas in one table

| idea | result | how it is known | effort left | needs |
|---|---|---|---|---|
| pure alpha-beta on the card | 0.07x [0.04, 0.13] of one CPU thread at 10 s | simulated, step time measured | weeks | closed |
| the card fills the CPU's hash table | 1.03x [0.72, 1.46]; 1.28x [1.00, 1.65] if the card were ten times as fast | simulated, 3 and 6 positions | days | a far faster card and more positions |
| a correction fitted to this game | -3.5 Elo [-24, +17] with 3,000 labels a move | played, labels by the card | - | closed for the card |
| small searches under a best-first tree | 3 of 6 moves equal to a deep search at 1 s | simulated, too few to judge | days | - |
| the card checks the few root moves that matter | not tried; each check is one search on the card, the case of the first row | reasoned | - | - |
| a much bigger net, evaluated in batches | not tried | see below | weeks | training a net: the owner's word |

**The bigger net, by count only.** At 76 Elo a doubling of nodes (measured near 100,000 nodes a move; probably less in longer searches) a net that
gets 100,000 evaluations a second instead of 2.75 million would have to be about 360 Elo better at equal nodes, at 1 million a second about 110. How
fast a net of a given size would run was not measured. The narrow tree stands in its way too: wide batches exist only with guesswork.

No idea reached the mark for a prototype (+20 Elo for CPU and card together, or better than one CPU thread).
