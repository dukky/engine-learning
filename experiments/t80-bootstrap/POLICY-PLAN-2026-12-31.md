# The next policy net, and the best size of net for the CPU (31 December 2026)

(Work in progress: the answer goes here.)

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
