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

## Rule from 1 January 2027 on (coordinator, after question 102)

**No value net for this search is accepted or dropped on an offline error against an alpha-beta judge. Games decide.** Such an error failed here three times: own-B-leaf was 22% closer to the judge and lost 37 Elo; Rustduck's net alone is ranked first and loses 17 to 111; passing up the best move had 20% less error and lost 133. Offline figures only show that a net is broken, or
say what it costs. And before every new proposal: read this file, also on the branches where later parts of it lie (`mcts-nets-1229` has those of 29 December), and go through the questions in `MATCHES.md`.

## own-K186n plays after all (question 104, rules written 1 January 2027, committed 15:43 UTC, before any game)

own-K186n is own-K186 trained the same way on the errors of *today's* Rustduck net (2bfc4f3d) instead of an older one's (cc39ca13). It was kept out of games on 29 December by its offline error on 4,000 positions of our own trees (+0.4%), which by the rule above decides nothing.

- **One net, not two seeds.** Seed 1, trained on all 210.5 M positions (sha256 78a0406d8b59..., the run in `k2/out2`). Two files of the same name come from the void first try, whose main stage saw a single position; they are not used. Seed 2 was never trained.
- **Data:** first stage Lc0 test80 of January, February, April, May and June 2024, second stage about 40 hourly files of April to December 2024; never March, no self-play data of Rustduck. Rustduck's net enters through the labels q + 1.857 (q - n) only. Published on `nets-own` with the notice.
- **How different is it? Hardly.** On 19,841 held-out positions the corrections of the two nets have a correlation of 0.992 and spreads of 0.2810 and 0.2825; the played value differs by 0.016 (on -1 to 1) and by more than 0.05 in 0.8% of the positions.
- **Match:** today's engine with own-K186n against today's engine, 16,000 simulations, one thread, 2,000 games, `openings-s.txt` (never played), GitHub, `ci-opponents-q104.json`. One look, when all games are in, whole and clean as in question 102. The interval will be about +-8.
- **+5 or more:** on to 10+0.1, 2,000 games, `openings-v.txt` (new); adopted there if the lower end is above 0, else own-K186 stays. Same shape, so the same speed.
- **Under +5:** own-K186 stays, closed. That means *not shown*, not "worth nothing": with a true gain of +5 the net passes this match about half the time, and this and the clock match together about one time in eight (the reviewer's rough figures).
- **The bar was changed, before any game:** on 29 December the rule for this net was 1,000 games and +10 or more. Twice the games allow a lower bar.
- **No second try at another weight.** One was foreseen for a result between -5 and +5, at a weight rescaled from the spreads of the two nets, fixed beforehand. That weight is 0.4446 x 0.2810 / 0.2825 = **0.4422**: half a percent from today's, the same match again. So it is left out.
- Seed 2 and a wider net only if this one gains.
- **Dropped:** stronger corrections (K about 2.5 and 3.5). The mix is n + w (1 + K) (q - n), so K = 2.5 at today's weight is nearly own-K186 at weight 0.545; question 49 lost 20 [-34, -7] with more weight, and the joint tune (question 63) then settled on 0.4446.
- Trial of the job's script on our own machine after these rules were written, the first four openings: 4 points of 8. It says nothing and changed nothing; the same games count in the match.
- **Expected:** -4 to +8, most likely too small to be told from 0. One chance in six that it reaches the clock. It is played because it costs about five runner hours and the net exists.

**Result of the first match (1 January 2027, run 53160890151): +10 [+2, +19], 2,000 games, whole, no faults: it goes on to the clock.** The net that the offline error had kept out since 29 December. A first pass flatters itself; my expectation for the clock is +2 to +10. Request `ci-opponents-q104b.json`: 10+0.1, 2,000 games on `openings-v.txt`, 40 shards, ten runners.

**On the clock (run 53162871497): +17 [+9, +25], 2,000 games, whole, no faults. own-K186n is adopted.** More than I expected (+2 to +10), from a net whose played value differs from the old one's by 0.016 in the spread: small steady differences in the value are worth a lot here, and no offline figure of ours showed it.

## Proposals after own-K186n (1 January 2027, 19:00 UTC; not registered, nothing started)

Card minutes from the logs (GTX 1080 Ti; second stage 210.5 M positions at 2.2 M/s with 512 columns, 1.1 M/s with 1024; last stage 100 M), with a minute or two for reading the data.

| net | what | card | evidence | my guess at 16,000 simulations |
|---|---|---|---|---|
| **W**, 1024 columns | own-K186n twice as wide, from own-A-quiet (exists, 2.0 G samples; own-K186n started from 8.0 G) | **7 min** | weak, see below | -5 to +10, and it costs 3 to 10 on the clock |
| **D**, twice the positions | own-K186n with a second stage on own32.bin *and* own32b.bin (209.6 M more, drawn on 23 December, never used for a correction) | **6 min**, before that some 10 min of CPU for the labels | the same step for own-B gave 0.5% less loss and was never played | 0 to +8, no cost in speed |
| **seed 2** | own-K186n again, other seed | **5 min** | none that it is better; it shows how much a seed alone moves the score | -5 to +5 |

**Evidence for width, all there is.** own-A (1024) against own-B (512), 22 and 23 December: 1.5% less loss, but in games +16 [+4, +28] against +26 [+14, +37], and B over A on the same openings +10 [-7, +26]: **width has not shown a gain in games.** Its price then was 2 to 8% of the simulations; today's engine is faster, so more now, to be measured first. For it speaks that the
correction is a harder thing to learn than the value itself, and that small differences in the value have just proved to be worth +17. I give W one chance in six of being adopted.

- **My order: D and W in one turn of the card (13 minutes), seed 2 left out.** Choosing the better of two seeds by games is picking noise; it is worth the games only as a control if W or D gains.
- **Games decide, all of them:** 16,000 simulations, 2,000 games each on the same new openings, against own-K186n. Only the better one goes on, at +5 or more (W: +5 plus the price of its time in Elo, measured before), to 10+0.1 with 2,000 games on fresh openings; adopted if the lower end is above 0. Offline only the check that a net is not broken.
- **A standing rule worth more than any of these: whenever the Rustduck net in this engine changes, the correction net is trained again on it, and played.** 7 minutes of CPU, 5 of the card. own-K186n gained +17 over a net made for the previous one.

## Standing practice (coordinator, 1 January 2027): a new Rustduck net brings a new correction net

**Whenever the Rustduck net in this engine changes, the correction net is trained again on it and plays a match.** own-K186n gained +17 [+9, +25] on the clock over a net made for the previous one, after three days in which nobody played it. The steps, in this order, before the change counts as done:

1. The new net alone goes in with its own scale (`MCTS_NNUE_SCALE`) and its match, as questions 42 and 47.
2. Labels: `mcts_uci relabel` on own32.bin and val32.bin with K = 1.857, *built with the new net and run with its scale* (some 10 minutes of CPU). Check: the same command with the net and scale of the last time gives that time's file byte for byte.
3. Training: `cuda/partner-arms.sh` or its successor, second stage and 8-bit grid (5 minutes of the card).
4. **Games decide:** 2,000 at 16,000 simulations against the engine with the old correction net; +5 or more goes to 10+0.1, 2,000 games, adopted if the lower end is above 0. No offline error keeps it out; only a broken net (loss far off) is thrown away.

## D and W (question 105, rules written 1 January 2027, before any training)

Two correction nets, one turn of the card of at most 20 minutes (`cuda/corr-0101.sh`; expected 11). Both as own-K186n (labels q + 1.857 (q - n) with today's Rustduck net, seed 1, the same learning rates), except:

- **D, twice the positions:** second stage on own32.bin and own32b.bin together, 420.2 M positions, one pass (but for the shuffle buffer: some 6 M positions are never seen and as many twice, as with own-K186n). That is twice the steps too, so a gain would not say which of the two did it. own32b.bin is 41 hourly files of April to June and August to December 2024, drawn by lot, none of March or July. 512 columns, no cost in speed.
- **W, twice as wide:** 1024 columns, from own-A-quiet (first stage 2.0 G samples; own-K186n's had 8.0 G, so W starts from less, though not from a worse net: held-out loss 0.0326 against 0.0328). The data of own-K186n. If W fails, this net is closed, not width.

**Games.**
- Each against today's engine with own-K186n: 16,000 simulations, one thread, 2,000 games, the same 1,000 new openings for both, GitHub, at most ten runners. One look, when both are in; whole and clean as in question 102.
- **W pays for its time:** before its games its price is measured in the search, on the GitHub runners that would play the clock match, two copies on two cores, with a null pair (`match/price/vprice.py`, four runners, 15 minutes each, the mean of their figures); 1.5 Elo a percent. Its bar is +5 plus that price. D's bar is +5.
- **Only one goes on,** the one further above its bar: 10+0.1, 2,000 games on new openings, adopted if the lower end is above 0. If both pass, the other is asked again against the winner, as a new question.
- Two arms: the better one flatters itself, which is why nothing is adopted at fixed simulations. Under its bar a net is *not shown*, not worthless.
- Losses are not compared with own-K186n's: they decide nothing. A net is thrown away unplayed only if its loss is out of range (0.040 to 0.050; own-K186n 0.0446), the trainer and the engine disagree, or its weights leave the 8-bit grid.
- Expected at 16,000 simulations: D 0 to +8, W -5 to +10, less 3 to 10 for its time. Chances of adoption: D one in five, W one in six.

**Trained** (1 January 2027, 23:06 to 23:16 UTC, 583 seconds of the card): D held-out loss 0.044288, W 0.044343, own-K186n 0.044590; the engine works out the same figures to the sixth digit, both nets are on the 8-bit grid. So neither is broken, and both play.

**Price of W, first try** (run 53215447331): one runner of four ended, W +13.1% [+12.4, +13.8] of a simulation's time (null pair +0.3%, D +0.4%); the other three stopped at a position that was proven at once, a fault of the script. Measured again on four runners; the matches wait in the queue behind it. W's bar is set from that run before any score is looked at.

**Price of W** (run 53218294221, four runners of different make, null pair within 0.1%): a simulation takes +12.5%, +9.6%, +6.4% and +6.2% longer, mean **8.7%, 13 Elo. So W's bar is +18**, D's +5 (D costs nothing: -0.3 to +0.1%). Written before any score of question 105 was looked at.

**Result of question 105** (2 January 2027, run 53218364296, 2,000 games each, whole, no faults): **D +4 [-4, +13], W +0 [-9, +9]. Both under their bars (+5 and +18), closed;** own-K186n stays, nothing goes to the clock, `openings-x.txt` stays unused.
- D missed by less than a point of Elo. It is *not shown*, not worthless: the match cannot tell +4 from 0 or from +10. No second look: that would be asking until the answer pleases.
- W is the second wider net that gained nothing at equal simulations (own-A against own-B was the first), and it costs 13 Elo of time. With this recipe width is not where the gain lies; that does not say what another recipe would do.
- So own-K186n's +17 came from fitting the correction to the net it corrects, not from size or amount of data. The next correction net is due when the Rustduck net here changes ("Standing practice").
