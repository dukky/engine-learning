# Match register (from 22 Dec 2026)

Every question gets openings no earlier match has used, and its rule is written here before the
run. Openings: `openings-b.txt`, in the order `tc_match.py --seed 1` shuffles them; "block" is
the range of that order. 4,000 openings, none in `openings-t80.txt`.
Scores are per opening pair (`match/pairs.py`), 95% intervals.
`openings-t80.txt` is retired: its first 200 (shuffled) openings served all ~31 configurations before this date.

| # | Question | Block | Setup | Rule, fixed beforehand | Result |
|---|---|---|---|---|---|
| 1 | Is p1 + v1 (build with the merged mcts-simd speed work) stronger than v2-engine? | 0-599 | 10+0.1, 1,200 games | yes if the lower bound is above 0.500; no if the upper bound is below 0.500; else "not separated" | **Yes. 0.5283 [0.5086, 0.5481], +20 Elo [+6, +33]**, +346 =576 -278, pairs [29, 127, 238, 159, 47], no time losses (run 51017222302) |
| 2 | What are twice the simulations worth? p1 + v1 against itself: 32k vs 16k, 64k vs 32k, 128k vs 64k | 600-1099 | fixed simulations, 1,000 games each (same block for the three) | none, a measurement: Elo per doubling, prices all speed work | **32k vs 16k +138 [+126, +150]; 64k vs 32k +119 [+108, +131]; 128k vs 64k +97 [+86, +107]** (scores 0.6885, 0.6650, 0.6355; self-play, so gains against others are likely smaller) |
| 3 | Policy or value first? Policies r5, p1b x values NNUE only, our net only, mix 0.35; each against p1 + v1 mix | 1100-1599 | 16k simulations, 1,000 games each, then the same timed | the factor with the larger spread between its levels gets the GPU; "no decision" if the intervals of the two spreads overlap | Fixed simulations done, Elo vs p1 + v1 mix: **p1b mix +23 [+11, +35]**, p1b NNUE only -57 [-70, -43], p1b own only -326 [-351, -303]; r5 mix -84 [-99, -69], r5 NNUE only -156 [-174, -138], r5 own only -354 [-382, -328] |
| 4 | Rating at 10+0.1 | 1600-1649 per anchor | 7 anchors 2932..3273, normal draw rules, 100 games each, for p1 + v1 and v2-engine | none, a measurement | **p1b + v1: 3209 [3184, 3234]; v2-engine: 3169 [3144, 3194]**, 700 games each (run 51070387251), no time losses; intervals widened by 15% to their real coverage, see the notes |
| 5 | Rustduck's newer NNUE (cc39ca13, `MCTS_NNUE_SCALE=309`, fitted on positions beforehand) instead of c4d48286? | 3450-3999 | 10+0.1, 1,100 games, p1 + v1 on both sides, same code | adopt if the lower bound is above 0.500; drop if the score is below 0.500; else keep the old net and repeat once on a new block only if the score is 0.515 or more | **Yes, adopted: 0.5223 [0.5083, 0.5362], +15 Elo [+6, +25]** (run 51082517706), no time losses |
| 6 | Value net after the captures are resolved (`MCTS_VRESOLVE=1`): (b) in the mix with net weight 0.65, (c) alone, without the NNUE (`MCTS_VALUE=0`) | 2250-2849, both arms | 10+0.1, 1,200 games each against today's engine | (b) as in 5. (c) adopt over (b) only if its lower bound is above 0.500; if its interval includes 0.500 it still counts as "the NNUE can go", to be decided with the coordinator | **No, both arms. 6b 0.4179 [0.4021, 0.4337], -58 Elo [-69, -46]; 6c 0.1796 [0.1636, 0.1955], -264 [-283, -246]** (run 51067722232, no time losses, gate passed on every runner) |
| 7 | Spend the clock faster: `MCTS_TMDIV=6` instead of 8 | 2850-3449 | 10+0.1, 1,200 games against today's engine, same build and nets | adopt if the lower bound is above 0.500, else keep 8; any time loss by our side is a failure whatever the score. One value, no second try with another divisor on this block | **No.** 0.4975 [0.4883, 0.5067], -2 [-8, +5]; 8 stays. It used 432 ms against 373 in moves 1-10; no time losses |
| 8 | Resolving captures with the mix weight kept at today's 0.35: (a) our value net only (`MCTS_VRESOLVE=1`), (b) the NNUE only (`MCTS_NRESOLVE=1`), (c) both. And as first registered: (d) both, half and half (`MCTS_VMIX=0.5`), (e) the NNUE alone, resolved (`MCTS_VALUE=1 MCTS_NRESOLVE=1`) | `openings-c.txt` 0-499, all arms | 16k simulations, 1,000 games each against today's engine; an arm whose lower bound is above 0.500 is then played timed, 1,200 games on `openings-c.txt` 500-1099 | fixed simulations only decide what is timed. Timed: adopt if the lower bound is above 0.500; if several pass, the best two meet on a new block before one is adopted. If (a), (b) and (c) all stay below 0.500, resolving is dropped | Fixed simulations: (a) -16 [-28, -4]; **(b) +46 [+33, +60], goes on to the timed match**; (c) -20 [-33, -7]; (d) -30 [-44, -16], (e) -17 [-32, -3]: both no. **(b) timed: 0.5246 [0.5103, 0.5389], +17 Elo [+7, +27], 1,200 games: adopted** (run 51097710797) |
| 9 | Activation limit 3 instead of 2 in the int8 trunk (`MCTS_XCLIP=3`, both nets) | `openings-c.txt` 1100-1599 | 16k simulations, 1,000 games, p1b + v1 against itself; after question 6 | adopt if the score is above 0.500 and the lower bound above 0.485, and the search is not slower: it only brings the engine closer to the trained net. Drop if the upper bound is below 0.500 | **Not adopted.** 0.5005 [0.4847, 0.5163], 0 Elo [-11, +11]: the lower bound misses 0.485 by 0.0003, and no gain shows |
| 10 | Mix weight of our value net with the NNUE resolved (`MCTS_NRESOLVE=1`): 0.2 and 0.5 against 0.35, all with it | `openings-c.txt` 1600-2099, both arms | 16k simulations, 1,000 games each against `MCTS_NRESOLVE=1` at 0.35 | the better arm goes on to a timed match if its lower bound is above 0.500; else 0.35 stays | **0.35 stays.** 0.2: -15 [-25, -5]; 0.5: -23 [-34, -12] |
| 11 | Tactical probe (`MCTS_PROBE=0.5`) | `openings-c.txt` 2100-2699 | 10+0.1, 1,200 games, both sides with the settings current at that time (with `MCTS_NRESOLVE=1` if question 8b's timed match adopts it) | adopt if the lower bound is above 0.500; drop if the score is below 0.500; else off, and no repeat without a change to the probe | **No: 0.5067 [0.4918, 0.5215], +5 Elo [-6, +15]** (run 51121054608), near zero, left out. Mean ms a move with / without it: moves 1-10 468 / 415, all 211 / 206; no time losses on either side |
| 12 | Does the newer NNUE still help when it is resolved? cc39ca13 against c4d48286, both with `MCTS_NRESOLVE=1` | `openings-c.txt` 2700-3249 | 10+0.1, 1,100 games; only if question 8b's timed match adopts resolving | both stay if the score is above 0.500; if the upper bound is below 0.500, the better of the two single changes stays alone | **Both stay: 0.5109 [0.4972, 0.5246], +8 [-2, +17]** (same run); smaller than the +15 without resolving, so the two gains do not simply add |
| 13 | Rating of the new head at 10+0.1 | `openings-b.txt` 1600-1649 per anchor, the same as question 4 on purpose | the seven anchors of question 4, 100 games each, one thread, with every setting adopted when it starts | none, a measurement. Quoted as in question 4 (interval widened by 15%), and the change since question 4 from the paired openings | **3233 [3205, 3261]**, 700 games (run 51134130863), no time losses; on the same 350 opening pairs as question 4 a change of +24 [-14, +62] from 3209; intervals widened by 15% |
| 14 | Does MCTS add anything to a move that Rustduck finally chooses? | none used | hybrid against plain Rustduck with the same share of the time | - | **Dropped before any game** (owner, 22 Dec): the MCTS engine makes its own decisions |
| 15 | Rating with 4 threads at 10+0.1 | `openings-b.txt` 1600-1649 per anchor, as questions 4 and 13 | the head of question 13 with `MCTS_THREADS=4`, 100 games per anchor, one game at a time on a GitHub runner; and the same with one thread, also one game at a time, as the control (`match/threads/rating.py 1,4`). Changed before any game: the control was going to be question 13, which played two games at once | none, a measurement: the difference between the two, on the same openings. The runner has 4 vCPUs, probably 2 cores: not a figure for 4 real cores. A hung engine loses the game and is counted | **4 threads 3317 [3286, 3348], one thread 3213 [3185, 3241]**, difference on 350 paired openings **+104 [+70, +137]** (run 51165070299, 700 games each, no time loss or hang). `lscpu -e` in the two job logs read: 2 cores with two threads each. Without question 18's value spread |
| 16 | Exploration that follows the spread of a node's values (`MCTS_VSPREAD`, `MCTS_VREF=0.25`): (a) half, 0.5, (b) full, 1.0; or its visits: (c) `MCTS_CGROW=0.4`; control: (d) flat `MCTS_CPUCT=2.2` | `openings-c.txt` 3250-3749, all arms | 16k simulations, 1,000 games each against the head of question 13 | an arm goes on to a timed match (1,200 games, new openings) if its lower bound is above 0.500; (c) also needs a higher score than (d), else the gain is only "more exploration". If several pass, the best one is played. If only (d) passes, `MCTS_CPUCT` is the question. Nothing is adopted from this screen | run 51142053929, no hung engine, no illegal move: (a) +14 [+3, +24], **(b) 0.5380 [0.5225, 0.5535], +26 [+16, +37]**, (c) +22 [+13, +32], (d) +5 [-6, +16]. (a), (b) and (c) pass, (b) is the best: question 18 plays it. (b) and (c) are not told apart |
| 17 | Own value nets A, A-direct and B, each in place of v1 (`vnet-RULES.md`), question 18's value spread on both sides | `openings-c.txt` 3750-4249, all arms | 16k simulations, 1,000 games each against the head, weight 0.35. First the held-out check: the net's loss equals the trainer's and is at most 1.05x v1's | the best goes on to 1,200 games at 10+0.1 on new openings if it scores at least +10 Elo, and is adopted there if the 95% interval is above 0. If none reaches +10: change the data or the labels, not the width | Held-out loss (200,000 positions, engine = trainer to 0.00001): v1 0.03089; **A 0.02988** (-3.3%), plays; **A-direct 0.03488** (+13%, over the limit of 5%: training loss 0.0200, so it learnt its data by heart), rejected without games; **B 0.03032** (-1.8%), plays. Games: **A 0.5230 [0.5056, 0.5404], +16 [+4, +28]** (run 51239842099); **B 0.5370 [0.5206, 0.5534], +26 [+14, +37]** (run 51240952395); B against A on the same openings +10 [-7, +26], so not told apart. B has the higher score and is the faster one: question 21 |
| 18 | Exploration by value spread, timed: `MCTS_VSPREAD=1.0 MCTS_VREF=0.25` (question 16b) | `openings-c.txt` 4250-4849 | 10+0.1, 1,200 games against the head, one thread | adopt if the lower bound is above 0.500; drop if the score is below 0.500; between: parked. The shared tree cannot do it yet: if adopted, 4 threads need it built and reviewed first | **Adopted: 0.5254 [0.5133, 0.5376], +18 [+9, +26]**, 1,200 games (+151 =959 -90), no time loss (run 51165070299). One thread only for now |
| 19 | First-play value of a new move from the node's mean, not from its raw evaluation (`MCTS_FPUMEAN=1`, `gumbel-search/AUDIT.md` finding 2) | `openings-c.txt` 4850-5349 | 16k simulations, 1,000 games against the head | on to 1,200 games at 10+0.1, new openings, if the lower bound is above 0.500; else no. If question 18 is adopted first, the timed match has it on both sides | **No: 0.4560 [0.4399, 0.4721], -31 [-42, -19]** (run 51186438988). Off |
| 20 | Early stop when the lead is over a quarter of the simulations left, with a larger budget (`MCTS_STOPSHARE=0.25`, finding 4) | the same as 19 | 30k simulations with it against 16k without: about equal work, 1,000 games. The evaluated positions of both sides are quoted with the score | on to 1,200 games at 10+0.1 (`MCTS_STOPSHARE=0.25 MCTS_TMDIV=4 MCTS_TMCAP=2.5`) if the lower bound is above 0.500 and it evaluated at most 1.10 times as many positions a move; above that the score is corrected with question 2's Elo per doubling first. In the timed match any time loss is a failure | **No: 0.4640 [0.4513, 0.4767], -25 [-34, -16]** at 8,530 evaluated positions a move against 8,029 (same run). Off |
| 21 | Own value net B in place of v1, timed (question 17) | `openings-d.txt` 0-599 | 10+0.1, 1,200 games against the head, one thread. First match under the corrected draw rule | adopt if the lower bound is above 0.500; drop if the score is below 0.500; between: v1 stays, and B is the starting point for the next net | **Adopted: 0.5325 [0.5202, 0.5448], +23 [+14, +31]**, 1,200 games (+161 =956 -83), no time loss, equal evaluated positions a move (44,275 against 44,528) (run 51247953301). In `nets/own-B.bin` |
| 22 | Policy net policy-18 (18 threat states, 1024/256, trained longer) in place of p1b: (a) timed, (b) at equal simulations | `openings-d.txt` (a) 600-1199, (b) 1200-1699 | (a) 10+0.1, 1,200 games; (b) 16k simulations, 1,000 games; against the head with v1 on both sides. Held out: policy loss 2.2492 (p1b 2.275, limit 2.263); engine and trainer agree on every input row and to 0.00002 in the float logits (2,043 positions); int8 agrees with float on 94% of best moves at activation limit 4 (p1b 93% at its limit) | (a) decides: adopt if its lower bound is above 0.500, drop if its score is below 0.500, between: p1b stays. (b) only shows how much of the result is speed | **Adopted: (a) 0.5192 [0.5038, 0.5346], +13 [+3, +24]**, no time loss, 44,582 evaluated positions a move against 44,687; (b) 0.5375 [0.5193, 0.5557], +26 [+13, +39] (run 51250669694). It was as fast, so (a) is lower by chance or because a better policy helps less in longer searches |
| 23 | Weight of the new value net B in the mix: (a) 0.5, (b) 0.65, against today's 0.35, which was tuned for v1 (question 10) | `openings-d.txt` 1700-2199, both arms | 16k simulations, 1,000 games each against the head with B | the better arm goes on to 1,200 timed games if its lower bound is above 0.500; else 0.35 stays | **0.35 stays**: (a) -22 [-33, -11], (b) -74 [-87, -62] (run 51263892249) |
| 24 | Audit switches: (a) `MCTS_REPCOUNT=1`, a position from the game counts as a draw only when the rule says so; values fading with the fifty-move clock from ply 50, (b) `MCTS_CLOCKFROM=50`, or from ply 20, (c) `=20` | `openings-d.txt` 2200-3199, (b) and (c) the first half of it | 16k simulations, (a) 2,000 games, (b) and (c) 1,000 each, against the head with B | (a), and the better of (b) and (c), go on to 1,200 timed games if the lower bound is above 0.500; else off | **All off**: (a) -1 [-5, +3], (b) -1 [-3, +1], (c) 0 [-3, +3] (same run). Both sides play the same moves in most games, hence the narrow intervals: nothing to win here |
| 25 | Rating of the new head at 10+0.1: policy-18, own-B, value spread, 1 thread and 4 threads | `openings-b.txt` 1600-1649 per anchor, as question 15 | the seven anchors, 100 games each per thread count, one game at a time (`match/threads/rating.py 1,4`) | none, a measurement; the change since question 15 from the paired openings. The draw rule differs from question 15's (it moved ratings by 1-5 Elo) | |
| 26 | Settings for the new nets, one change each: (a) `MCTS_CGROW=0.4` on top of the value spread, (b) more spread, `MCTS_VSPREAD=1.5`, (c) flatter policy, `MCTS_PTEMP=1.2`, (d) sharper, `0.85`, (e) `MCTS_CPUCT=2.2`; and (f) `MCTS_PROVENMEAN=1` | `openings-d.txt` 3200-4199, (a) to (e) the first half of it | 16k simulations, (a) to (e) 1,000 games each, (f) 2,000, against the head with policy-18 and B | the best of (a) to (e) goes on to 1,200 timed games if its lower bound is above 0.500; (a), (b) and (c) must also score above (e), or the gain is only more exploration and (e) is the question. (f) is a correction: on if its score is above 0.500, else off | |
| G1 | mcts-gpu: Elo cost of batching, 8, 32, 128, 512 leaves in flight | 2000-2199 | 16k simulations, on the servers, run by mcts-gpu | none, a measurement | |

Notes
- Requested together on 22 Dec, ~09:05 UTC, before any of these games was played. The timed half of question 3
  follows in the next batch, with the same rule.
- From here on every game record holds the time of each move (`ms`).
- r5 is an old-format net: with more than 32 active inputs (mostly the first moves) it uses f32 instead of int8,
  which changes its searches slightly since the speed merge. p1, p1b, v1 and v2 are not affected.
- Questions 5 and 6 were added on 22 Dec, ~09:45 UTC, before any of their games. The offline reason for 6: rank
  correlation of v1 with 100k-node labels on 3,000 leaves rises from 0.817 to 0.880 when it is evaluated at the
  end of the best capture line (NNUE + captures: 0.893). That metric has failed to predict games before.
- Time use in question 1 (mean per move, ours / v2-engine): moves 1-10 464 / 598 ms, 11-20 282 / 358, 21-40 201 / 202,
  41-70 143 / 112; left on the clock at the end, median 1.27 / 0.12 s. Our clock use is a candidate for a later question.
- Question 7 was added on 22 Dec, ~10:05 UTC, before its games, because of the time use in question 1. Against it: with r5 + v1
  and the slower build, a fifth of the clock per move was no better than an eighth (0.472 and 0.486 vs v2-engine, 400 games each).
- Question 5 was moved from block 1650-2249 to 3450-3999 on 22 Dec, 10:10 UTC, before any of its games, because G1 uses
  2000-2199. Free blocks: 1650-1999 and 2200-2249; then `openings-b.txt` is used up and a new set is needed.
- r5 is not one engine across 296e0a3 (first speedup): from there until 1504732, positions with 33-36 active inputs ran its
  layer 2 in f32 (independent review; 5 of 60 positions gave another search). Never pool r5 results from before and after.
  Question 3 at fixed simulations uses one build for all its arms, so its comparison stands. Its timed half will use a
  build with the fix, so that r5 is not charged for slower float layers.
- Both sides of question 6 were cleared by the independent review on 22 Dec (b1903e1, b7d2644).
- Question 6 (b): the weight 0.65 was fixed on 22 Dec, 11:56 UTC, by the rule agreed beforehand: lowest log loss on the choosing
  half (1,329 leaves) of a new leaf set, split by game (mcts-nets). Reporting half against today's mix: log loss -0.0085
  [-0.0124, -0.0045]. (c) shows no clear difference offline; its case is speed.
- Since 587bd94 equal capture lines have a fixed order, so question 6 must run on that commit or later, both sides one build.
- The batch after questions 1-3 is sent in two halves: 6 and 4 first, then 5 and 7.
- Question 3, fixed simulations, paired by opening (score differences): policy p1b - r5: +0.151 +-0.026 with the mix, +0.129 +-0.028 with
  the NNUE only, +0.018 +-0.022 with our value alone. Value mix - NNUE only: +0.114 +-0.025 (p1b), +0.092 +-0.029 (r5); mix - own
  only: +0.400 +-0.023, +0.267 +-0.026. **By the rule as written, value has the larger spread and gets the GPU.** The rule was badly
  chosen: most of that spread is "drop the NNUE", which is not a training step. What to train is decided with the coordinator, openly
  against the rule if so.
- p1b replaces p1 as the policy net from here on (same shape and cost; +23 above). Questions 4 to 7 use p1b + v1 as "today's
  engine", changed on 22 Dec, 12:10 UTC, before any of their games.
- `openings-c.txt` (22 Dec): 6000 further openings from the same held-out hour, none in the two earlier files. Nothing has used
  them yet. New questions take their blocks from here (`"openings": "openings-c.txt"` in `ci-match.json`); reserve a block in
  the table before using it.
- G2 (mcts-gpu, batched search at the simulations a GPU would get, against 40k) uses 1650-1849 of `openings-b.txt`.
- **CPU paths, question 6 and later:** the engine picks its kernels at run time, so building for AVX2 does not switch AVX-512 off. Every CI
  job therefore first runs `match/gate.py` on its own CPU: 96 fixed-simulation searches (default settings, 6b, 6c) must equal both its own
  run with the AVX-512 kernels off and a stored reference from a server without AVX-512 (Broadwell; the M3 laptop gives the same 192
  lines), and perft must give the known counts. If anything differs, that job plays no games and names the CPU.
- Question 6 is played on the reviewed engine code 587bd94 (this branch adds only tests, match tools and notes), sent alone; question 4 follows as its own request.
- Question 8 was added on 22 Dec, 12:27 UTC, before its games and before any game of question 6. Reason (vnet-own, offline): cross-entropy
  of softmax(value/T) over all legal moves against Lc0's visit shares, lower is better: today's mix 2.384, NNUE + gain 2.425,
  v1 2.634, v1 resolved 2.468, v1 resolved at 0.65 + NNUE 2.351, NNUE resolved alone 2.360, both resolved half and half 2.338. It ranks
  question 3 correctly. Its forecast for question 6, given before the games: 6b better than today's mix, 6c worse.
- Question 9 was added on 22 Dec, 12:40 UTC, before its games. The review of the 18-state inputs found that activations above the limit of
  2 are cut in today's policy net. Agreement of the top move with the f32 net on 2,043 game positions, p1b: 93.0% at 2, 95.4% at 2.5, 96.0% at
  3, 96.3% at 4; mean logit error lowest at 3. The value net v1 does not change (mean value error 0.0024 at 2 and at 3).
- **Question 6 changed two things at once** in arm b: it resolved the captures and raised the weight of our net from 0.35 to 0.65. The weight came
  from an offline log loss; in games at 3,200 simulations 0.65 had already lost 70 Elo to 0.5. So 6b does not say what resolving does. Question 8
  was changed on 22 Dec, 14:27 UTC, before any of its games: arms (a) to (c) change resolving only.
- Offline forecasts for 6b, both given before the result: vnet-own's sibling-choice metric said better (wrong), mcts-search's judged positions said
  worse (right). For 6c the first said worse (right). Log loss and rank correlation on leaves also pointed the wrong way.
- Question 4: the fit's own 95% intervals (+-22) covered the true rating only 91-94.5% of the time in its self-test, so they are widened by 15%.
  They hold sampling error only. The anchors do not agree with one logistic curve: both engines score below expectation against the
  three weakest (2932-3024) and above it against Stash 31 and 33 (3208, 3273); single anchors imply 3137 to 3271 for us. So the level depends
  on the choice of anchors by some tens of Elo, and the anchors' ratings come from CCRL Blitz, not from 10+0.1. The difference between
  the two engines, about +40 +-35, rests on the same anchors and openings and is safer than the level. Not an official CCRL rating.
- Time use in question 4, mean of the first 40 moves: ours 298 ms, v2-engine 344, anchors about 280; left at the end 1.06 s, 0.11 s, about 2 s.
- Question 10 was added on 22 Dec, 15:35 UTC, before its games, after the fixed-simulation results of 8 (a) to (c). The timed match of 8 (b) runs with it.
- Question 8 (a) to (c) against the offline forecasts of vnet-own's sibling-choice metric: right for the NNUE (resolved better), wrong for v1
  (resolved better offline, worse in games) and for both together.
- Question 11 was added on 22 Dec, 15:58 UTC, before its games. On 61 held-out positions from lost games the probe raised good moves from 2 to 24; on
  2,000 ordinary positions at equal time +4.7e-3 expected score a move [+1.8, +7.7], with a tool that failed its calibration. Time per move
  against a 490 ms target (laptop, early stop off, medians): 438 ms without the probe, 440 with it, after the speed calibration was made to include it.
- Question 11, added 16:29 UTC after the independent review and before its games. The match alone decides: the review found no gain in ordinary
  play (+0.0012 +-0.0045 expected score on 966 game positions at equal simulations). The lost-game positions count for nothing in the verdict; the log
  of the first run is missing, and the review's rerun gave good moves 2 -> 27 of 61, but only 10 -> 21 with `MCTS_NRESOLVE=1` on. Engine code as reviewed
  (141c77d), played after question 8b's timed match. Reported with the score: mean time per move and time losses of both sides, because moves
  took about 13% longer with early stopping on (review, on a shared server).
- Known and left as it is for this match: priors raised by the probe stay in the reused tree and add up (over 10% of the prior mass moved in 343 of 934 reused
  roots); its overrule of the most visited move shows no gain (+0.009 +-0.022 each time); it is off with `movetime` and `MCTS_TIMED=1`; `ucinewgame`
  does not clear its table. If the match fails, resetting the priors at every move is the first thing to try, as a new question.
- Question 12 was added on 22 Dec, 16:40 UTC, before its games and before the timed result of 8b. From question 5 on, "today's engine" is p1b + v1 with the
  newer NNUE and `MCTS_NNUE_SCALE=309`; question 11 is played on it, plus `MCTS_NRESOLVE=1` if 8b passes.
- Question 13 was added on 22 Dec, 17:19 UTC, before its games. It repeats the openings of question 4 so that both ratings rest on the same games to play; the
  settings adopted since then were chosen on other openings, so this does not favour the new head.
- mcts-core-fine (bd6a2dd, reviewed) was merged on 22 Dec, 17:31 UTC, after question 11 had started. It restores the old move order, which the
  probe's alpha-beta uses to break ties: 7 of its 64 gate lines change (1 best move of 32), nothing else does. Question 11 is played on the code
  before that merge. If it adopts the probe, the merged version differs from the tested one only by those ties; this is to be stated with the result.
- Question 13 and later run on the merged code: with the probe off, its searches are identical to those of questions 5 to 12.
- Question 14 was dropped on 22 Dec, 17:36 UTC, before any game. The goal is an MCTS engine that is strong as its own thing: no design in which Rustduck's
  search picks the final move. Rustduck's NNUE at the leaves stays while it is the stronger choice; among about equal options our own is preferred.
  The adapter is parked, unreviewed and unused, on branch `hybrid-parked` (732e562). The pilots before it (`rustduck-p1b-shortlist`, `ROOT-HYBRIDS.md`) used
  5900-5931 of `openings-c.txt`: do not use those again.
- Question 11, stricter reading fixed on 22 Dec, 17:36 UTC, before its result was read: a gain near zero means the probe is left out. If it is adopted, its
  overrule of the most visited move at the end is removed and the version without it is tested again.
- Question 15 was added on 22 Dec, 18:18 UTC, before its games. Question 13 runs on 2315e2b's engine code (= 6897e05, reviewed), the probe off.
- Question 16 was added on 22 Dec, 18:22 UTC, before its games. `MCTS_VREF` was set by measurement, not by games: with its default 0.15 the switch raises the
  exploration constant 1.5-1.6 times on average (60 searches of 16k simulations from 30 games of question 12), which would test the constant, not the spread. At 0.25
  the average factor is about 1.0 for both strengths; it is about 0.87 in nodes under 30 visits and 1.1 to 1.2 in nodes over 1,000. `MCTS_CGROW=0.4` makes the constant 1.81
  at 100 visits, 2.08 at 4,000 and 2.44 at 16,000, hence the control (d). The block was reserved for the dropped question 14 and is unused.
- Question 13: the change since question 4 is positive but not separated from zero in this measurement; the evidence for the two adopted changes is their own matches
  (questions 5 and 8). The caveats of question 4 about the level hold here too. Question 16 was withdrawn while pending (18:23 UTC) to leave the runners to a
  Rustduck SPRT, and is sent again unchanged; no game had been played.

Openings left (22 Dec, 22:40 UTC): `openings-d.txt`, 6,000 new ones (same source and rule, none in the earlier three files), all unused: timed
matches from question 21 on start at 0. In `openings-c.txt` 5350-5899 and 5932-5999 are unused.

**Draw rule (found by a review, 23 Dec).** Until 5b7cb77 the runner ended a game as soon as the side to move *could* repeat for the third time or
reach the hundredth ply, not when it had. All results up to question 20 were played that way. Of the 43,500 stored games 20,120 ended so; in 221
(0.5%: 111 for side A, 110 for B) the side to move was ahead by 1.5 pawns or more (Rustduck, 30,000 nodes). Giving all of those to the side
that was ahead moves no question by more than 2 Elo and no rating by more than 5 (v2-engine; ours by 1), and changes no decision. Not covered: early draws in level
positions that might still have been won. From question 21 on the draw must be on the board, so ratings after it are not strictly comparable.
