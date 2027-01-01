# The next policy net, and the best size of net for the CPU (31 December 2026)

## The answer

**Result, 1 January 2027, 12:40 UTC: the new net is adopted. +40 [+28, +51] at 10+0.1** in the 1,200 games of question 82, against today's net with its head in 8 bits: 1024 units with the four kinds of move rows, trained in full in 1.7 h (loss 2.142). The forecast was +36 +-15 (section 5b, against the float head). What follows is the plan as it was written before.

**Recommended: today's net (2048 units, 256 hidden) with a richer description of each move in its last layer, trained in full on the GTX 1080 Ti.** Today a move's score comes from one row of numbers chosen by its from- and to-square. The new net adds: which
piece moves, what it takes, whether its target square is attacked and covered, what it attacks from there, and the state of the square it leaves.
Screen of at most 1.3 hours first, then about 3 hours. The screen is done and passed (2.1484, bar 2.181). **The rows now cost 3.9% [2.0, 5.9] of a simulation's time with an engine on every core** (1 January, 07:45 UTC), after 11 to 19% that morning. What is expected on the clock: section 5b.

- **A better policy is worth 6 Elo a hundredth of held-out loss** at today's settings, the same as before the tune, and as much at 48,000 simulations as at 16,000.
- **This kind of information is where the loss falls.** Trained from nothing for 10,000 steps, 1024 wide: 2.360 without, **2.234 with** the rows. From today's finished net: 2.173 without, **2.149 with**, after 8,000 steps and still falling.
- **It turns into Elo, at equal simulations:** two short-trained nets, equal but for the rows: **+108 [+86, +132]** (403 games). Today's net trained on for 8,000 steps with the rows, against today's net: **+22 [+13, +30]** (1,800 games) for 0.021 less loss.
  **Those games were played with rows of 256 columns, and their number was raised twice after looking** (600, then 1,200, then 1,800), so the interval is too kind. The net that is to be trained has rows of 64 columns and has played no game yet; it has to earn its own.
- **Which width is trained in full is open again** (section 5b): 1024 units now run 8% faster than today's net and equal its loss after an eighth of the training. With the rows narrower nets fall behind less in short runs (1024 by 0.013, 512 by another 0.011) and are faster; short runs may flatter them.
- **Today's size is about right**, for the policy (2048) and the value net (512). The top is flat: half or twice the policy's width costs about 15 to 25 Elo.
- Closed: teaching by the mean of several nets, relations between pieces, second layers by number of men, a third layer (too dear), a bigger net for busy nodes only.

**A correction to an earlier conclusion.** The move-class net was closed on 30 December because three offsets lowered the loss by 0.0037 where 0.010 was asked. That test measured next to nothing of the idea: an offset cannot depend on the position, a row can.
The same facts as rows are worth 0.06 to 0.12 in short runs.

## 1. What a policy is worth (question 78)

16,000 simulations unless said, tuned settings on both sides, 95% intervals by pairs, no faults.

| arm | change of loss | games | Elo | Elo a hundredth |
|---|---|---|---|---|
| A: mean of two 2048 nets | -0.020 | 1,000 | +3 [-8, +15] | 2 |
| B: policy-18-more | +0.044 | 800 | -23 [-37, -10] | 5 |
| C: p1b | +0.105 | 600 | -69 [-87, -52] | 7 |
| E: as C, 48,000 simulations | +0.105 | 300 | -67 [-89, -45] | 6 |
| F: p1b only at nodes with 9 visits or more | | 600 | -33 [-47, -19] | |
| G: move rows against none, short trained nets | -0.126 | 403 | +108 [+86, +132] | 9 |
| H: today's net trained on with the move rows, against today's net | -0.021 | 1,800 | +22 [+13, +30] | 11 |
| I: as H, check bonus 0.7 in place of 1.4 | -0.021 | 600 | +20 [+5, +35] | |
| D: oracle priors | | not played | | |

- Slope by the rule (A, B and C): **6.0 [4.6, 7.4] Elo a hundredth.** A lies below the line but within its error. H asked whether gains shrink for a net that is already good: they do not. Loss won by the rows seems worth more than loss won by size or training (9 and 11 against 6), but the intervals overlap.
- F: 15% of the policy calls carry about half (48%) of the damage, by the point values; the intervals overlap widely. The rule asked for half; no separate net for busy nodes.
- D was dropped for G before any game of G. H was written down with 600 games and was extended twice after looking (+14 [+0, +29] after 600, +17 [+7, +27] after 1,200); only the first figure is by the rule. Its rows have 256 columns, not the 64 that will be trained. The check bonus needs no change.

## 2. Where the policy fails

On 200,000 held-out positions; "misfit" is the loss less the target's own spread (1.516 of 2.170 is spread that no net can remove).

- **Ordinary quiet, safe moves: 75% of the misfit.** Captures 15%, checks 7%, sacrifices 4%.
- **Positions with 13 to 24 men: 53%** (37% of the positions). Rook and queen moves are worst, king and pawn moves best.
- A tenth of the positions holds a third of the misfit. In 14% the most visited move has a prior under 5%.
- In our own trees (tree log): surprise is largest with more than 24 men, where 60% of our nodes are. Of 1,207 roots searched with 480,000 simulations the long search chose the prior's first move in 37%; where it chose a move with a prior under 5%, the usual 60,000 simulations found it in 60%, against 90% above 20%.
- What costs Elo: C, E and F say heavily visited nodes. Not measured: Elo by phase or by kind of move.

## 3. The candidates

Loss from nothing, 1024 wide, 10,000 steps (41 M positions), same positions and start for all (`lab/`, on a processor). It gives the GPU trainer's known 2.357 as 2.360; errors +-0.001 to 0.003. Cost: microseconds a simulation in the search, AVX2, today 10.9.

| change | loss | against none | cost |
|---|---|---|---|
| none | 2.3599 | | |
| rows by moving piece | 2.3401 | -0.020 | +0.1 |
| and by what is taken | 2.3193 | -0.041 | |
| and by state of the target square | 2.2575 | -0.102 | |
| and by what is attacked from there | 2.2388 | -0.121 | |
| **and by the square left ("all move rows")** | **2.2336** | **-0.126** | **see section 3b** |
| relations between pieces | 2.3342 | -0.026 | +0.8 |
| relations on top of piece, taken, target | 2.2405 | -0.017 more | +0.8 |
| four second layers by number of men | 2.3563 | -0.004 | +0.6 |
| third layer | not run from nothing | | +2.8 |

1. **All move rows, 64 numbers each: recommended.** Expected full-length gain 0.03 to 0.05 over today's net: +20 to +35 Elo free of time, less 6 for 4% of the time.
2. Relations: 0.017 on top, worth 10 Elo, for 7% of the time, worth 10. Closed.
3. A wider net: section "Size". Closed.
4. Teaching by the mean of nets: the mean of two that started apart (2048 and 1024) has 0.009 less loss, of the two 2048 nets 0.020; 0.03 was asked. Closed.

### 3b. The rows' cost, and which variant is trained

What brought it down from about 20%: the further rows in 8 bits with a step for each column, the moves' own rows in 16 bits (both parts together are fewer bytes than the float rows of today), all of them fetched before the trunk runs, 64 columns in place of 256, and
the facts about the moves worked out without branches (0.25 us a call). Nets without rows use the old code: 120 searches of today's net are the same to the last node.

| variant | loss, 1024 wide, 10,000 steps | against all rows at 256 |
|---|---|---|
| all four rows, 256 columns | 2.2336 | |
| all four, 128 columns | 2.2404 | +0.007 |
| **all four, 64 columns** | **2.2491** | **+0.016** |
| piece, target state, hits, 64 columns | 2.2635 | +0.030 |
| piece, target state, 64 columns | 2.2805 | +0.047 |
| no rows | 2.3599 | +0.126 |

Cost in the search against the plain 2048 net, % of the time of a simulation (stand-ins; negative is faster):

| | desktop, AVX2 build | desktop, AVX-512 build | server B, AVX2 | mean |
|---|---|---|---|---|
| 2048, 64 columns | +4 | +9 | +8 | **+7** |
| 2048, 128 columns | | | +10 | |
| 2048, 256 columns | | | +12 | |
| 1024, 64 columns | 0 | 0 | -4 | -1 |
| 512, 64 columns | -13 | -10 | -19 | -14 |
| 256, 64 columns | -17 | -12 | -26 | -19 |

**None of the timings in this table is clean**: the desktop was busy, and on server B the other study still had two processes running when mine began at 02:01 UTC. Errors about +-5 points each.

**The clean one** (1 January, 07:01 to 07:15 UTC, server A, AVX2, four cores, worker off, nothing else above 4% of a core; server B was still in use). Against the plain 2048 net in the same form, % of a simulation's time:

| | one process | one on each core |
|---|---|---|
| all rows, 64 columns | **+11** | **+19** [+5, +33] |
| all rows, 256 columns | +17 | +20 |

Each net ran beside the played one, so two policy nets shared the caches; alone it may do a little better. server A has the slowest memory of our servers.
**Correction, 1 January 2027: the 12% rule is back.** The first version of section 5 said: "What kills it before the card: the speed cost not under 12% on a quiet machine". The sentence fell out when the section was rewritten in the night. It holds again, in this form:
**no full run while the chosen form costs 12% or more of a simulation's time with one engine on every core of a quiet server; if no form gets there, the line stops and the card is not asked for.**

**The price after the work on it** (1 January, 07:37 to 07:45 UTC, server A, AVX2, worker off; `mcts_uci price`, `pslot.sh` and `prices.py` in `gumbel-search/match/price/`). Real nets of the screen. Each net works alone in place of the played one, on one and the same tree (its priors
are recorded first), and all nets take turns in one process, so no second net is in the caches. Time of a whole simulation against the mean of two copies of today's net, 95% intervals over 96 positions:

| net | loss in the engine | one process | **one on each core** |
|---|---|---|---|
| today's net, its two copies (null pair) | 2.1732 | -0.2, +0.2 | +0.1 [-1.0, +1.2], -0.1 |
| **rows-2048, head in 8 bits** | 2.1504 | +0.9 [-3.0, +5.7] | **+3.9 [+2.0, +5.9]** |
| the same with the head in 16 bits | 2.1503 | +4.4 | +4.9 [+2.9, +6.8] |
| the same with two kinds of row (target state, hits) | | -0.7 | +1.7 [-0.4, +4.0] |
| **rows-1024, head in 8 bits** | 2.1692 | -5.5 [-7.5, -2.6] | **-7.9 [-9.8, -6.0]** |
| rows-512, head in 8 bits | 2.1914 | -12.9 | -14.9 [-16.6, -13.2] |
| today's net with its head in 8 bits | 2.1741 | 0.0 | -2.9 [-4.8, -0.6] |

What did it: the whole head in 8 bits, a move's own row and its four further rows added in one pass (8 cache lines a move where today's float row takes 16), the attack maps worked out once for the trunk and the rows, and a tuned order of units for each net (`NET.order` beside it), which today's net has too.
An earlier slot the same morning, without the orders, gave +8.6 and -2.1. The loss of the 8-bit head is 0.0002. The form that is trained has not changed, so **no new screen is needed**. Dropping two kinds of row saves 2% (3 Elo) and costs about 0.001 to 0.004 of loss (1 to 2 Elo): not worth a new net.

**Trained: all four rows, 64 columns.** In a full run the differences between the variants shrink with the whole gain, to a third or a quarter: 128 columns would bring 2 to 3 Elo more loss-wise and cost about as much. Dropping kinds of rows loses more than it saves.
Not done: rows only for moves with a prior worth having. The prior is not known before the rows are added.

Targets sharpened for the flatter temperature, and training weighted by surprise, were not tested. **1% of time is worth 1.5 Elo** (105 Elo a doubling, question 2).

An independent check: the exported nets scored by a second implementation (PyTorch, the move facts from the engine's own library) give the same losses to four decimals. The rows use only board and move, not the order of the moves in the record.

## 4. Size

Elo at equal time against today's CPU engine, one thread, AVX2. Policy, one hidden layer of 256:

| width | loss against 2048 | from loss | from speed | **sum at 10+0.1** | sum at four times the clock |
|---|---|---|---|---|---|
| 512 | +0.083 (guess) | -54 | +36 | **-18** | -28 |
| 1024 | +0.038 (measured) | -25 | +11 | **-14** | -17 |
| **2048** | 0 | 0 | 0 | **0** | 0 |
| 4096 | -0.028 (guess; the mean of two 2048 nets has -0.020) | +18 | -42 | **-24** | -12 |
| 8192 | -0.05 (guess) | +33 | -75 | **-43** | -21 |

- **Best: 2048, range 1024 to 3000.** Costs are measured, with units of trained nets so that the share of active units is real; the losses of 512, 4096 and 8192 are not. Errors of the sums about +-15.
- Two layers or 512 hidden units cost 60 to 80% more of the policy's time: no.
- Threads: 4096 costs 1.72 times 2048 with four threads, 1.75 with one. No shift.
- More time moves the best size up slowly: at four times the clock 2048 still leads. The published scaling laws say the same in kind (best size grows as a power of the compute, [Neumann and Gros](https://arxiv.org/abs/2210.00849)); I took no number from there.
- If the 57% of policies left before 4 visits were free, 4096 would draw level with 2048, no more.
- **Value net: 512, range 256 to 512.** Own-A (1024) had 1.5% less loss than own-B (512) and scored 10 Elo less [-26, +7] at equal simulations; it takes 8% more time, 11 Elo. 256 was never trained; it could save 7% at most.
- Cheapest test for the policy: a full run of a 512- or 1024-wide net with the rows, judged on the clock. With the rows a narrow net may lose less, so the best size may move down; the screen's figures at 100,000 steps are a hint and no more. For the value net: a 256-wide correction net, about 12 minutes of the card.
- Not measured: AVX-512 (the desktop was busy). The policy's share is 35% there against 39%, so little should change.

## 5. The training

Data: the 14 folders of policy-2048-xl (473 M positions, April to December 2024 without March and July); held-out `val200k.f` with the added facts, never trained on. Batch 4096, AdamW, rate 1e-3 to 0 by a cosine, seed 1.

1. **Check on the card, 5 minutes:** the new kernels against the reference (`check4.py`). They are compiled but **have never run**: the card was not to be touched. A failure stops everything.
2. **Screen, about 1.2 hours, 100,000 steps each:** 2048 units with the rows; then 1024 and 512 for information only, if they can start within 55 minutes. Control: the plain run of 29 December, same data and steps, 2.2107. **Go on only at 2.181 or less for 2048** (0.030 better); stopped at 30,000 steps if it is not 0.020 ahead there.
3. **Full run, 800,000 steps:** 2048 units, or 1024 by the coordinator's decision (5b). **Bar: 2.130 or less** (today 2.1699). Stopped early if at 200,000 steps the loss is not at least 0.03 below policy-2048-xl's at that step.
4. **Games:** 1,000 at 16,000 simulations, +20 or more; then 1,200 at 10+0.1, adopted if the lower end is above 0. The engine needs the net's own order of units first (`regroup`), as every new net.

Scripts: `cuda/rows-0101.sh` (two turns, `DRY=1`, pins, stop rules, last line PASS, FAIL or STOPPED), `cuda/rows-pin.sh`, and `cuda/rows-test.sh`, which plays the rules through with a stand-in trainer (26 cases, all right). Checks before the first step: kernels against autograd in four shapes, and
memory at the full batch with everything a run does; at least 1,500 MB of the card must stay free. At least 25,000 MB (`df -m`) must stay free on `/`. Nothing outlives the script or the turn's lock, also after `kill -9`.
The limits of the kernel check rest on a measured rounding floor (`floor4.py`, the kernels' arithmetic on a processor, 256 to 1024 units): gradients 4e-7, optimiser alone 2e-7 (limits 1e-5). The first version compared 20 whole steps, where rounding alone ended up to 4,600 times
beyond autograd's own error, and would have stopped right kernels; whole steps are now only printed. The check itself was run on a processor with the emulated kernels (`test4.py`).
Parity: `mcts_uci heldout` gives the trainer's held-out loss to four decimals for three nets; in 8 bits the new net loses 0.0034, today's 0.0033.

### 5b. Which full run (written 1 January, 08:00 UTC, before any further card time)

By 6.0 Elo a hundredth of loss [4.6, 7.4] and 105 Elo a doubling of speed, against today's net:

| | now (100,000 steps) | after 800,000 steps | card time |
|---|---|---|---|
| 2048 | +14 - 6 = **+8** | loss about 2.11: +35 - 6 = **+29** | 2.4 h |
| 1024 | +2 + 12 = **+15** | loss about 2.13: +24 + 12 = **+36** | 1.5 h |
| 512 | -11 + 24 = **+13** | loss about 2.16: +7 + 24 = **+31** | 1.3 h |

The long-run losses are guesses: the plain nets lost 0.035 to 0.041 from 100,000 to 400,000 and 800,000 steps, at 1024 as at 2048 units. Nothing is known for 512. Ranges about +-15 Elo; **the three widths cannot be told apart by this**.

**On the clock already** (10+0.1, one game on each core, server A, 320 games each, 07:45 to 09:17 UTC; rule at the end of this file): **rows-1024 +18 [-4, +41]**, rows-2048 +5 [-18, +29], against today's net. As forecast (+15 and +8), far from the -15 that would have stopped the line;
neither is separated from 0, nor the two from each other. Nodes a move: 1024 searched 13% more than today's net, 2048 3% fewer. One loss on time in 640 games.

**My advice: the full run at 1024 units first.** It is at least as good by every figure there is, costs 1.5 h of the card in place of 2.4, and its gain does not rest on loss alone. The argument against it: short runs may flatter narrow nets. The plain nets do not show that between 1024 and 2048 (0.038 apart at 100,000 steps
and at 400,000), but that is one comparison. The choice is the coordinator's; the script's default stays 2048.

- **Form:** four kinds of row, 64 columns, head in 8 bits, as screened.
- **2048 units** (`full`): bars as before, 2.1964 at 200,000 steps and 2.130 at the end; (since it would come after the 1024 run, 2.120 and the stricter reading of question 82 hold) then 1,000 games at 16,000 simulations (+20 or more) and 1,200 at 10+0.1 (lower end above 0).
- **1024 units** (`full 1024`), a question of its own: bars 2.2114 at 200,000 steps and **2.145** at the end, which by the rates above is worth as much on the clock as 2.130 is at 2048. Its gate is the clock alone, because its gain is speed: 1,200 games at 10+0.1, lower end above 0. No gate at equal simulations.
- **Stopping rules:** the 12% rule above; either bar missed: no games, and no second run of that width; no new search for widths or kinds of row after the first full run's match has been read.

**For the GPU agent:** the data records, the move facts (`chesscore::moverow`) and the trainer can be shared as they are. On a GPU the rows cost next to nothing, so they belong in its net too, whatever its size.

## Doubts

- Short runs flatter new inputs: a long-trained net finds part of it by itself. The gain fell from 0.13 to 0.02 between the start from nothing and the start from today's net after 8,000 steps; where a full run ends is my estimate.
- The price (3b) is from one server. On slower memory it may be higher.
- One seed throughout.

## Missing (1 January, 02:30 UTC)

No kernel has run on a card yet.

The variants again from today's net, 8,000 steps: all rows with 256 columns 2.1492, **with 64 columns 2.1520**, piece, target state and hits with 64 columns 2.1533, no rows 2.1730. So on a finished net 64 columns cost 0.003, as expected, and the choice stands. Two of the four kinds of row cost only 0.001 there: the first thing to drop if speed decides.

## Rules, written before any game

**Question 78: what is a better or worse policy worth at today's settings, its time free?** `played-settings.txt` on both sides, the same build, 16,000 simulations a move, against policy-2048-xl; openings of `openings-f.txt`
6100 on (used by question 55; this is a measurement and adopts nothing). Loss is the held-out loss on `val200k.f` in float at temperature 1.

| arm | policy | held-out loss, change | games |
|---|---|---|---|
| A | mean of the logits of policy-2048-xl and policy-2048-long (`MCTS_NET2`) | 2.1502, -0.0198 | 1,000 |
| B | policy-18-more (1024 wide) | 2.2142, +0.0443 | 800 |
| C | p1b (1024 wide, coarse threat states) | 2.2752, +0.1053 | 600 |
| D | policy-2048-xl moved a quarter of the way to the visit shares of our own search of 64,000 simulations, at its nodes with 256 visits or more (`MCTS_ORACLE=64000`, `MCTS_ORACLEMIX=0.25`) | no such loss | 300 |
| E | as C, at 48,000 simulations | +0.1053 | 300 |
| F | p1b only at nodes with 9 visits or more, policy-2048-xl before that (`MCTS_LATE=9`; both sides on the plain tree, `MCTS_FAST=0`) | | 600 |

- The slope: Elo a hundredth of loss, least squares through 0 over A, B and C, weighted by their errors, with a 95% interval. A by itself against B and C says whether the line is straight.
- **The slope decides what may be trained.** The training I recommend must promise, by its odds, at least +10 Elo on the clock: slope times expected fall in loss, less the cost of its time. If the slope is under 3, no policy net of ours can pay, and I say so.
- D is a ceiling, and a generous one: a real net cannot know what 64,000 simulations found. If its upper end is under +20 Elo, better priors near the root are worth little and the policy is the wrong place to work.
- F asks where the quality of the policy counts. Only 15% of the nodes that get a policy reach 9 visits. If F loses at least half of what C loses, a bigger net run only at busy nodes is a design to cost; if under a quarter, it is closed.
  (Question 60 had the weak net at the *early* visits: -22 at 9, with the settings of that time.)
- E against C: if the loss at 48,000 is under half of that at 16,000, gains at fixed simulations must be marked down for the clock.

**Teaching by the mean of several nets** goes on only if the mean of two nets that did not start from each other has 0.03 less loss (`outside-training-2026-12-31.md`).

**Size.** Cost at play is measured in the search on an unchanged tree (`MCTS_PSHADOW`, `MCTS_VSHADOW`: the net runs beside today's and its answer is thrown away; less the same for a copy of today's net), with stand-ins made of units of trained nets
(random weights would all be active, and the cost of the second layer hangs on the active ones). Speed becomes Elo at 1.6 Elo a percent (questions 2 and 66), loss by the slope of question 78.

**Added at 19:55 UTC, after arms A, B, C, E and F and before the games named here.** Arm D is not played: it cost five times its share and could only have closed the work, which B, C and E have shown to be worth doing. Its time goes to

| arm | nets | games |
|---|---|---|
| G | two nets of 1024 units trained on a processor from nothing for 10,000 steps on the same positions: with the move rows (`kind+hv+hc+ha` and, if it is better by 0.005, `+hf`) against without | 400 at 16,000 simulations, `MCTS_XCLIP=8` for both |

It asks whether loss that is won by telling the net more about the move turns into Elo at the same rate as loss won by size and training. Expected from the slope: 6 Elo a hundredth. **If it reaches less than half of that (the point value), the recommended training is not
worth its card time and I say so.** The check bonus stays as played on both sides; it was tuned for a net without these rows, which speaks against the new net, not for it.

**Added at 22:20 UTC, before the games named here.** Arm G goes on to its 400 games on another server (same engine, nets and openings from where it stopped). Two more at 16,000 simulations, on openings 6100 on:

| arm | nets | games |
|---|---|---|
| H | policy-2048-xl trained on for 8,000 steps on a processor with all move rows (256 wide; loss 2.1492) against policy-2048-xl (2.1699) | 600 |
| I | as H, with `MCTS_CHECKBONUS=0.7` instead of 1.4013 on the side with the rows | 400 |

H asks whether the slope holds where today's net is, the doubt that arm A left. Expected +12 from the slope. A measurement: it adopts nothing and stops nothing unless its upper end is below +5; then the full run is put to the coordinator again. I only says whether the bonus must be tuned again with the new net.

**Added on 1 January, 07:50 UTC, before the games named here.** The screen gave 2048 units 2.1484, 1024 units 2.1673, 512 units 2.1890 (100,000 steps; today's net 2.1699). Two of these nets play today's net on the clock:

| arm | net against policy-2048-xl | games |
|---|---|---|
| T1 | rows-1024, head in 8 bits, its own order of units | as many as fit, up to 300 |
| T2 | rows-2048, the same | as many as fit, up to 300 |

10+0.1, one thread, one game on each of four cores, the same engine build, `openings-f.txt` 6100 on (used before). Expected from loss and speed: T1 +5, T2 +2 to +11. **A measurement: it adopts nothing**, and about +-17 Elo an arm cannot choose between the widths unless
they lie more than 25 apart. What it can do is show that the forecast from loss and speed is badly wrong: if either net scores under -15, no full run is asked for before that is understood.

## Question 82: the full 1024 net on the clock (written 1 January 2027, 09:35 UTC, before the net was trained)

**Sides.** A: `rows-full-1024`, head in 8 bits, its own order of units. B: policy-2048-xl **with its head in 8 bits**, the best that can be shipped without a new net (that head makes it 2.9% [0.6, 4.8] faster, about +4 Elo, and costs it 0.0009 of loss). Same build, same settings, profile of the build recorded on both nets as each plays.
Both have the new stop on the clock. It costs both sides alike 0.5% [0.2, 0.8] of speed, under 1 Elo (null pair on server C, 1 January, 09:42 to 09:45 UTC, five cores, 120 positions).

**The 320 games each of T1 and T2 do not answer this.** Their opponent had the float head and neither side had the stop; against today's opponent T1's +18 would be about +14 and T2's +5 about +1. They were played with nets of 100,000 steps on used openings. They are **not pooled** with question 82.

**Games.** 1,200 at 10+0.1, `openings-q.txt`, 600 pairs, nothing else ever plays them. The number is fixed and **there is one look, at the end**. A shard that fails for a reason outside the games (runner, download, build) is run again on the same openings; its own games, if any, are thrown away whole.

**Before it:** the net passes its bar (2.145) in `rows-0101.sh`; its order is made (`regroup/order.sh`); the engine's own held-out loss with the 8-bit head is within 0.005 of the trainer's. Either side without its order refuses to start (`MCTS_NEEDORDER=1`) and the shard fails.

**Faults count as losses:** on time, by a crash, by hanging, by an illegal move. If either side has more than 12 of them (1%), all kinds together, the run is void, whichever way it points.

**The result needs exactly 600 pairs, 1,200 games.** When a shard is played again, its old file is left out whole: of each shard number only the file of its last finished run is taken. `match/complete.py openings-q.txt FILES` then checks it before the score is looked at: every opening
of the file has exactly two games, one with each colour, and no other opening occurs. A game counted twice or missing makes it say NOT WHOLE, and then there is no result. It counts the faults of each side too.

**Reading,** 95% interval by pairs:
- lower end above 0: adopted;
- upper end below +5: closed, rows at 1024 are dropped;
- anything else is **unclear: not adopted, no more games with this net.** The engine keeps policy-2048-xl and takes the 8-bit head by a match of its own.

**A full run at 2048 after a failed or unclear 1024 is a second try at the same idea**, and two tries find a lucky one more easily. So it asks for more: its bar of loss is 2.120 instead of 2.130 (changed in `rows-0101.sh` on the branch on 1 January; the copy that trains is replaced only when the 1024 run is over), and it is adopted only if the lower end of the **99%** interval is above 0, in 1,200 games on openings of their own. There is no third try.

**Where.** GitHub's runners: 24 shards of 25 pairs, 12 at a time, some 27 minutes each, about an hour in all. To start, after the coordinator's word: net and order to `nets-own` with the data notice, `ci-newnet.env` with the two sums, `ci-opponents-q82.json` copied over `ci-opponents.json`, pushed.
