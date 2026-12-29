# Own value net, steps 1 and 2: rules, written before the first measurement (22 Dec 2026)

Engine to beat: p1b + v1 (0.35) + Rustduck cc39ca13 (0.65), NNUE after the best capture line (question 8b).

**Step 1, speed.** Simulations per second at a fixed number of simulations, as user cycles per simulation, one
thread, interleaved with today's engine and a second copy of it (control), random weights in the shape measured.
Random weights give other trees, so each shape is measured by the cost of its evaluation inside the same tree:
the net is evaluated at every leaf, its result is thrown away and v1's is used (`MCTS_VSHADOW`), and the same is
done with v1 itself for the cost of v1. Two roles, two limits:
- *alone* (the net replaces v1 and the NNUE): at least 1.15x today's simulations/s, the plan's limit, unchanged.
- *in the mix* (the net replaces v1; the NNUE stays, as in 8b): at least 0.93x. New: with 8b the NNUE stays, so no net
  wider than v1 can reach 1.15x. 0.93x costs about 12 Elo (~115 per doubling, the plan's own budget line), the smallest
  difference 1,000 games resolve. A shape must pass on AVX2 and on AVX-512; it is dropped if it fails in both roles.
"AVX-512 off" must be shown, not assumed: an x86-64-v3 build with every run-time switch off, glibc's too, and the
processor's own count of retired 512-bit operations next to the AVX-512 run's (large there, about zero here).

**Step 2, nets.** Only games choose (1,000 at 16,000 fixed simulations, then 1,200 at 10+0.1). A net is rejected
offline only if it is broken: held-out loss worse than v1's by more than 5%, or trainer and engine disagree.

## Result of step 1 (22 Dec, 18:33 UTC)

Ryzen 9600X beside other jobs, 60 rounds of 8 positions x 24,000 simulations; simulations/s against today's engine [95%]. 512-bit operations
per simulation: 2,661 in the AVX-512 runs, 4 in the AVX2 runs, so AVX-512 was off there.

| | in the mix, AVX-512 | in the mix, AVX2 | alone, AVX-512 | alone, AVX2 |
|---|---|---|---|---|
| control (today again) | 1.005 [0.982, 1.026] | 1.026 [1.004, 1.050] | | |
| v1 | 1 | 1 | 1.232 [1.209, 1.255] | 1.248 [1.214, 1.281] |
| A, 1024 | **0.944** [0.918, 0.970] | **0.963** [0.931, 0.998] | 1.140 [1.110, 1.172] | 1.179 [1.139, 1.223] |
| B, 512 | **0.966** [0.940, 0.992] | **1.042** [1.013, 1.072] | **1.171** [1.135, 1.208] | **1.257** [1.204, 1.309] |
| C, 512 | 0.899 [0.877, 0.924] | 0.917 [0.889, 0.946] | 1.111 [1.078, 1.145] | 1.157 [1.114, 1.197] |
| C, 768 | 0.872 [0.853, 0.890] | 0.870 [0.849, 0.895] | 1.043 [1.016, 1.071] | 1.063 [1.018, 1.107] |

Bold: passes on both. A passes in the mix, B in both roles, C in neither: dropped. The AVX2 control is off by 2.6%, so read every number as
+-3%; A's pass is inside that. A first run (40 rounds, medians) had a control of 0.964 [0.920, 1.015]; the estimator was changed after seeing it.

## Games for the nets (fixed before any training)

A and B differ only in width. A-direct also starts at learning rate 1e-3 instead of 2e-4, so its result credits both changes together. A run whose last loss is NaN or out of range fails (own-arms.sh).

A, A-direct and B each replace v1 in the head (question 8b with the newer NNUE), weight 0.35, 1,000 games at 16,000 simulations. The best
goes on if it scores at least +10 Elo (A is about 5% slower, worth 6 to 10); then 1,200 games at 10+0.1 on fresh openings, adopted if the 95%
interval is above 0. If none reaches +10, stop and change the data or the labels, not the width.

## Day run of 23 December: two longer runs, rules written before the start

Why: the last value net (own-B, +23) and policy net (policy-18, +13 on the clock) both paid, and both were short runs (18 and 51 minutes of GPU).

- **own-B-long**: own-B's shape, 8.0 G samples instead of 2.0 G in the first stage, one pass of own32.bin instead of three. The held-out loss of A
  and B was lowest after the first pass (B 0.03012, then 0.03025, 0.03031), and the first stage was still improving. Expected: loss 0.0295 to
  0.0298, +10 to +20 Elo. Goes to games only at a loss of 0.0300 or less (own-B 0.03032), engine = trainer. Then question 27.
- **policy-18-long**: policy-18 with 360,000 steps instead of 90,000 (7 passes of the 210 M positions instead of 1.75). Expected: policy loss about 2.22
  to 2.23, +8 to +15 Elo on the clock. Risk: it learns its data by heart; the held-out loss shows it. Goes to games only at 2.236 or less (policy-18
  2.2492), inputs and outputs as in the trainer. Then question 28.

Each is played against the head of that time: 1,000 games at 16,000 simulations, then, if the score is at least +10 Elo, 1,200 games at 10+0.1 on new
openings; adopted if the lower bound is above 0.500.

## More unfiltered positions (prepared 23 December, rule written before any training on them)

The second stage has 210.5 M positions of every kind, from about 40 hourly files of April to December 2024 (not July alone, as own-arms.sh said), and its second
pass already raises the held-out loss. 41 further files (43.6 GB, drawn by lot with a fixed seed from April, May, June, August to December 2024; none used
before, none of March or July; the held-out hour is 26 July 09:17) should add about 200 M. They are streamed, not stored: about 9 GB packed, 7 GB as records.

**own-B-data**: own-B-long with one pass over old and new positions together in the second stage. Goes to games only if its held-out loss on val200k.f is
at least 1.5% below the better of own-B and own-B-long; then as question 27: 1,000 games at 16,000 simulations, +10 Elo or more, then 1,200 at 10+0.1.
Nothing is trained before the trainer report the coordinator asked for (about 13:00 UTC).

The policy run (policy-18-long) is on hold until train2.py has been made faster; its rule stands.

## Afternoon of 23 December: four runs, rules written before the start

The policy trainer is six times as fast (branch policy-trainer-speed); nothing starts before its review is passed. All held-out losses on val200k.f.

1. **policy-18-long** (360,000 steps on the old data): the rule above stands, at most 2.236. If it is not met, the reason is looked for first (a full-length
   run of the new trainer has not been compared with the old one).
2. **own-B-data**: the rule above, now in numbers: 0.02941 or less (1.5% below own-B-long's 0.029855).
3. **policy-18-more** (360,000 steps on old and new data): plays instead of policy-18-long if its loss is lower; the same limit of 2.236.
4. **policy-2048** (2048/256; changed at 11:15 UTC, before its start: on the old data, 200,000 steps, about the time of run 1, because the new data was not
   ready and the GPU stood idle): costs 15 to 21% of the simulations, about 25 to 35 Elo, so it
   goes to games only if its loss is at least 2% below the best of 1 and 3.

Run 1 is done: policy loss **2.2191**, top move 43.0% (policy-18 2.2492, 41.9%): it passes. The loss fell to the end, but hardly over the last 40,000 steps.

Run 4 is done (32 minutes, as run 1): policy loss **2.1949**, top move 44.1%: 1.1% better than run 1 in the same time, short of the 2% it needed. No games. Width helps
learning; it does not pay for a search 15 to 21% slower by this rule.

Of the policy nets one plays: 1,000 games at 16,000 simulations, then 1,200 at 10+0.1 if it scores at least +10 Elo.

Run 2 is done: **0.02971**, only 0.5% below own-B-long's 0.029855; it needed 0.02941. No games. own-B-long itself had 1.5% less loss than own-B and scored +6 [-5, +17]
in games (question 27): at this shape more data and longer training no longer pay, and a small gain in held-out loss is no promise of a gain in games.

Run 3 is done: **2.2142**, 0.2% below run 1's 2.2191 (top move 43.1%): twice the data is worth little at this length. By the rule it takes policy-18-long's place. policy-18-long
had already scored +29 [+17, +41] at 16,000 simulations (question 28), so policy-18-more goes straight to the timed match, which decides in any case.

Further runs, rules written at 13:00 UTC, before their start:

5. **own-B-r25, own-B-r00**: own-B-data with the result weighing 0.25 or 0 instead of 0.5 in the second stage (Lc0's Q for the rest). Their loss is measured on another
   target, so it cannot choose: a net plays 1,000 games at 16,000 simulations against own-B unless its loss on the usual target is more than 5% above v1's; +10 Elo or
   more goes on to a timed match.
6. **policy-2048-long**: 400,000 steps on old and new data (about 65 minutes). To games if its loss is at least 2% below the best 1024-wide net's.
7. **policy-18-xl**: 720,000 steps at 1024 on old and new data, the same time: says whether width or time is the better use, and is the control for run 6.

Runs 5 to 7: own-B-r25 +4 [-7, +14] and own-B-r00 +2 [-9, +13] at 16,000 simulations (question 31): no. policy-2048-long 2.1759: short of its 2% against policy-18-more, but its search
is only 9% slower, so it plays one timed match (question 32). policy-18-xl was stopped at step 260,000 of 720,000 for a Rustduck run: no verdict.

**Where the value net stands.** Three nets of own-B's shape with 1.5 to 2.2% less held-out loss on T80 positions scored +6, +4 and +2 in 1,000 games each. More steps, more T80 data and
other result weights are closed at this shape and at 0.35 of the leaf value. What is left untried: training on positions our own search evaluates (T80 has the positions of
games, not those of a search tree), and a net that is to replace the NNUE's 0.65, not v1's 0.35. Both need a plan before any run.

## Night of 23 to 24 December: policy-2048-xl, approved by the owner, rule written before the start

2048/256, 18 states, 800,000 steps (twice policy-2048-long), on about 840 M positions: the 420 M so far and 80 further hourly files (84.9 GB, drawn by lot with a fixed seed from
April to June and August to December 2024; none used before, none of March or July 2024, so nothing of the held-out hour or of the openings of 26 July). About 2.2 GPU
hours. Expected loss about 2.15, +8 to +14 Elo; no cost in speed.

- To games at a held-out loss of **2.154 or less** (policy-2048-long 2.1759), inputs and float logits as in the trainer; the activation limit is chosen by the agreement of
  int8 and float as before.
- 1,000 games at 16,000 simulations against the head: +10 Elo or more. Then 1,200 at 10+0.1: adopted if the lower bound is above 0.500.

**21:59 UTC: download stopped, nothing trained.** 18 of the first 24 files failed (the server answered HEAD requests with an error, code not logged; the same links worked again minutes later),
6 arrived (about 30 M positions). The server's robots.txt disallows all automated access; the data is ODbL and offered for download, but no more is fetched before this has been
decided. The run stays armed only for the complete data and ends by itself at 06:00.

**22:05 UTC: the owner decided to go on, slowly**, knowing the robots.txt line and that the README of the Lc0 training repository tells people to fetch these files with wget: one connection,
one file at a time, at least 60 seconds between files; a refusal is waited out once, a second one ends it (`fetch/fetch_slow.py`). About 13 hours. The run follows in the night of
24 to 25 December with the rule above. What the 18 failures were stays unknown (only curl's exit 22, an HTTP error, was kept); the server's addresses are not blocked, the
same requests got status 200 from the same machine later.


## Partner nets (28 December 2026, 01:15 UTC, rules written before any training)

**Why another kind of net.** Three nets with less loss on T80 gained nothing, and own-B-leaf, 22% closer to Rustduck's own search, lost 37 Elo. All of them were trained as if they
judged alone. But the engine uses 0.65 of the NNUE and 0.35 of ours: what counts is the error of the sum, and an error that both share cannot be averaged away. So the net
is trained on what the NNUE gets wrong: with q the expected score of Lc0's search and n that of the NNUE after the best capture line (as in the search), the label is
q + K (q - n), cut to 0.002 to 0.998. K = 0.65 / 0.35 = 1.86 is the least squares target of the mix; smaller K keeps more of the net's own judgement and has fewer cut labels
(17%, 12%, 10% for K = 1.86, 1, 0.5; 6.5% with K = 0). The idea is residual fitting (gradient boosting, Friedman 2001) with a fixed first model.

- Data: the 210.5 M positions of own32.bin, nothing new. Start: own-B-long-quiet, as own-B-data; one pass, then the 8-bit grid. Same shape as own-B, so the same speed.
- Three arms, K05, K10, K186, about 2 minutes of the card each, one turn (`cuda/partner-arms.sh`). Closest control: own-B-r00 (labels q alone, +2 [-9, +13], question 31).
- Games: 500 each at 16,000 simulations against the head, weight 0.35, same openings. The best goes on at +10 Elo or more: 1,000 further games on new openings, and only these count
  (three arms make the best one look better than it is). Adopted after a timed match as usual. If no arm reaches +10, the idea is closed.
- Expected: +5 to +20 if it works; I give that one chance in three.
- An offline test was tried first and is not used: twelve comparisons with known results, scored on fixed trees against Rustduck's 200,000-node searches of the root moves (1,082 positions,
  `mcts_uci treescore`), gave a rank correlation of only 0.61 (loss of the chosen move) and 0.47 (correlation of the values); 0.8 was the limit set before. It does see the big failures
  (own-B-leaf, weights 0.5 and 0.65), but it ranks the NNUE alone first, which loses 43 Elo.

Trained 28 December, 03:51 to 04:03 UTC, one turn of 12 minutes with the check below. Loss against their own labels (they differ, so the numbers do not compare): K05 see its log, K10 0.0302, K186 0.0465.
Games: question 44.

**Policy runs can be cut into turns.** 3,000 steps in one go and as 1,500 + 1,500 give the same net byte for byte (2048 wide, sums in a fixed order), so policy-2048-xl can run in bursts.

## 29 December 2026: policy-2048-xl at last, and fewer active units (written during its training, before any result)

**policy-2048-xl** started at 17:37:46 UTC with the trainer as reviewed (c343af5), 800,000 steps. The bars are those of 23 December: 2.154 or less, then 1,000 games at 16,000 simulations
at +10 Elo or more, then 1,200 at 10+0.1. Its data are fewer than planned then: the 420 M positions and 53 M of pack3 (10 files; the server refused the rest). The hour list of pack2 was not found: that it
has nothing of March or July rests on the note above. Check of two of 64 buckets (`old/` too): of the held-out hour nothing past ply 40 is in pack2.

**Net 2, a cheaper second layer** (`train_policy.py --l1`, `cuda/policy/activity.py`). The second layer's cost goes in proportion to the groups of four units with one
active. A penalty on the first layer's outputs makes fewer active. Ceiling test: 40,000 steps from policy-2048-xl at learning rate 2e-4 with l1 = 0 (control), 1e-4, 3e-4, 1e-3.
Exchange rates, both from earlier matches and rough: 1% speed = 1.6 Elo, 0.01 of loss = 7 Elo. Bar, changed at about 17:50 UTC, before the test ran: what counts is x86, where we play. With the new
kernels layer 2 is about 8% of the cycles there (AVX-512, interim figure of the speed work; 24% on NEON before), so halving the groups at no loss of quality is worth 4%, about 6 Elo. (The first bar, 5 Elo, came
from the NEON share.) If the best arm gains at least 3 Elo on the control by these rates, with that 8%, its l1 becomes a setting of the next long policy run; it gets no match of its own, because 1,200
games cannot show 3 Elo. Else closed. Before that: `--l1 0 --exact-order` gives the parent's bytes, and the logged sum falls with l1.

**Net 3, idea: the policy trained on positions of our own search trees, with our own search's visits as targets** (ceiling test only; written at 17:45 UTC on 29 December, before any number).
T80 has positions of games between strong players; most policy calls fall on side lines. No training unless both parts pass.

(a) `mcts_uci policygap 60000 10000 2` on 1,500 held-out T80 positions past ply 12 (`leafdata/policygap.py` reads the output). Each position is searched with 60,000 simulations as in a game; two nodes that asked for
a policy are drawn by their visits, two evenly. Position and nodes are then searched afresh with 10,000 simulations, and the policy is scored by its KL distance to the visits, which leaves out the visits'
own entropy. One temperature for all, fitted on the T80 positions. Tree positions drawn by visits are weighted so that visit entropy and number of legal moves are spread as in the T80 positions.
**Bar: that KL is higher on tree positions by 0.05 or more, and the lower end of the 95% interval (drawn by root) is above 0.03.** 0.05 is worth about 35 Elo by the rate above if training closed all of
it; I expect a third to a half. The visits here are sharper than Lc0's, so the rate is rough. Reported beside it: unweighted figures, evenly drawn nodes, agreement on the best move, shares of calls and visits.

(b) Games at equal simulations. A node's policy is moved a fifth of the way towards the visits of a small search of its own; control: moved as far at the T80-like nodes only (all moves on the way with 20%
prior or more) or at as many nodes drawn at random; the full answer beside it as the ceiling. **Bar: the fifth gains 20 Elo or more with the lower end above 0, and clearly more than the control.** Details, code review and
core-hours before it starts.

**Net 3, part (a): failed, idea closed** (17:53 UTC, 1,497 positions, 12 minutes on the MacBook). At equal visit entropy and number of moves the KL distance is the same on tree positions as on T80 positions:
**-0.001 [-0.048, +0.046]** drawn by visits, where +0.05 was asked; +0.026 [-0.022, +0.073] drawn evenly. Unweighted: T80 0.965, tree by visits 0.938, evenly 0.924; best move foreseen 40.4%, 40.9%, 44.2%.
So the policy is not worse in our side lines than in games, and (b) is not played. 70% of the policy calls and 47% of the visits (each counted once per level) lie behind a move with a prior under 5%; there the
distance is 1.03, against 0.71 to 0.87 behind likelier moves. That is small and not separated from harder positions. Not tested: whether our own search's visits are better targets than Lc0's on any kind of position.

**policy-2048-xl: 2.1699, bar 2.154, missed: no games** (19:49 UTC, 2 h 12 min of the card). Top move 45.2% (policy-2048-long 44.8%, loss 2.1759). Twice the steps and 13% more positions took 0.006 off the loss, where I had
expected 0.024; the last 30,000 steps took 0.0002. By the exchange rate above that is about 4 Elo, which no match of ours can show. At this shape longer training on T80 is closed.

**The owner takes policy-2048-xl all the same** (29 December, about 20:00 UTC, through the coordinator: "we should switch the net over if it's better right?"). An exception to the match rule, by his decision: loss 2.1699 against
2.1759, top move 45.2% against 44.8%, about +4 Elo guessed, never shown in games. Before the switch: its own order of units, engine = trainer (done: input rows equal, float logits to 0.00004 on 2,043 positions;
int8 agrees with float on 93.1% of best moves at `MCTS_XCLIP=10`, the present net 93.9%), the same speed within 1%, and 400 games at equal simulations against faults only: stopped if the upper end is below 0.

## 29 December, 20:05 UTC: the correction net against today's Rustduck net (rules written before relabelling)

K186 was trained on the errors of cc39ca13; the engine has used 2bfc4f3d since question 47. **K186n**: the same net, data (own32.bin), start and settings as K186 (`cuda/partner-arms.sh`), labels q + 1.857 (q - n) with n from
2bfc4f3d at scale 297. Two seeds, about 3 minutes of the card each.
- Choice between the seeds, before any game: the lower error of the mix (0.65 n + 0.35 net, squared error of the expected score) on the 200,000 held-out T80 positions.
- To games if that error is not higher than K186's there, nor on 4,000 positions of our own trees (nodes that asked for a policy, drawn evenly; truth: Rustduck at 100,000 nodes, a judge related to n, so this is a check for
  harm and no more). Question 36 is the warning: a net closer to such a judge lost 37 Elo.
- Games: 1,000 at 16,000 simulations against K186, new openings: +10 Elo or more goes on; then the usual timed match, adopted if the lower end is above 0. Expected +3 to +10, a guess.

## 29 December, 20:15 UTC: a mirrored policy net (rules written before training)

Training and held-out loss of policy-2048-xl are equal (2.17): the net lacks capacity, not data. A net that sees every position with its king on files e to h (board, moves, castling rights and threat states reversed when it stands
on a to d; `mirror` in `src/pack.rs`, input kind `finemirror`) need not learn both halves of the board. It costs no arithmetic; what it costs is the row cache: when the king crosses the middle every row changes.
- Screen: 2048/256, 100,000 steps from nothing, seed 1, all 14 data folders, once as it is and once mirrored; the held-out file mirrored the same way. About 17 minutes of the card each.
- **Bar: loss at least 0.020 lower than the plain run** (about 14 Elo by the rough rate), else closed. If it passes: speed in the engine at least 0.98 of the plain net's, then 400,000 steps with a bar of its own, then games.
- Expected: 0.005 to 0.025 lower; the king stands on files a to d in a minority of positions, so I give it one chance in three.
- Row cache, counted before training: 8.71 rows a call with mirroring, 8.64 without (12 games, 4,000 simulations a move; policy-2048-xl's weights, which mean nothing mirrored, so the trees differ). Kings on files a to d: 21% of game positions.

**Net 2, fewer active units: closed** (20:20 UTC). `--l1 0 --exact-order` gave the parent's bytes; the logged sum falls steadily with l1; no unit died. Against the control (40,000 steps, l1 = 0):

| l1 | held-out loss | active units | groups of four | speed, at 8% for layer 2 | Elo by the rates |
|---|---|---|---|---|---|
| 0 | 2.1715 | 185 | 117 | | |
| 1e-4 | 2.1749 | 145 | 101 | +1.1% | +2 - 2 = 0 |
| 3e-4 | 2.1832 | 107 | 82 | +2.4% | +4 - 8 = -4 |
| 1e-3 | 2.2071 | 61 | 52 | +4.7% | +7 - 25 = -18 |

Asked was +3. A better order of units gives more for nothing.

**K186n, first try void** (20:24 UTC): the label file was a link and the script took the link's own size, so the main stage trained on a single position; only the short last stage ran. Mix error 0.0392 on T80
against K186's 0.0383. The script now follows links; both seeds are trained again, rules unchanged. The mirrored pair, started a minute before, was stopped for it and starts afresh.

**K186n: no games, by the rule** (20:32 UTC). Seed 1, trained in full (210.5 M positions). Squared error of the mix, difference to K186 with 95% intervals from 20 blocks:
T80, 200,000 positions: 0.03816 against 0.03832, -0.00015 [-0.00019, -0.00011]; own trees, 4,000 positions: 0.10392 against 0.10350, **+0.00042 [+0.00011, +0.00073]**, where "not higher" was asked.
The gain on T80 is 0.4%; from own-B to K186 it was 7% (0.0412 to 0.0383) for about +10 to +23 Elo. So a correction fitted to today's net has next to nothing more to give, and K186 stays.
Seed 2 was not trained: less than 25 GB free on the desktop's disk stopped it (my own files of the evening, 5 GB, since deleted), and seeds differ by less than what was missing (the two void runs by 0.00003).

**The switch to policy-2048-xl is done** (29 December, about 20:35 UTC; branch mcts-xl-1229, net on nets-own). Own order of units: 102.9 active groups (the present net's 113.5); speed 1.006 [0.990, 1.022] of policy-2048-long on the MacBook.
Guard match, 400 games at 16,000 simulations (`openings-f.txt` 7500-7699): +60 =276 -64, **-3 Elo [-24, +17]**, no crash, no illegal move. Not stopped by the rule (upper end below 0); it shows no gain either.
