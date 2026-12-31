# Joint tune of the search settings (30 December 2026, nothing started)

One thread, today's nets, from today's defaults. Tool: `tune.py`; model: `model.py`; settings: `settings.json`; questions 63 and 64 in `t80-bootstrap/MATCHES.md`.

## The run
1. **Steps**, `requests/steps.json`: 6,400 games at 16,000 simulations. About 8 job-hours, 40 minutes with 16 jobs.
   It proves the workflow and checks the step sizes. It chooses no value.
2. **Tune**, `requests/tune.json`: 20,000 games at 10+0.1 in five batches. About 110 job-hours, 7 to 8 hours with 16 jobs.
3. **Acceptance**: tuned against defaults, 3,636 games at 10+0.1. About 20 job-hours, an hour and a quarter with 16 jobs.

To start 1 or 2: copy the request to `tune-request.json` in this folder and push it over SSH on an `mcts-*` branch. `shards` is the number of jobs at once.

## Method: a quadratic fitted to pairs of games
A pair is one opening with both colours, side A at one point of the settings, side B at another. Points lie 0 or 1 step from a centre in every setting at once:
half of the pairs stand on opposite sides of the centre (most about the slopes), half are drawn alone (where the top is). All pairs go into one fit of
Elo = slopes + squares + products (44 coefficients) with a weak prior. After each batch the centre moves to the best point, at most a step in each setting.

Why not SPSA: in the simulation it is **as good, not worse**. The fit is chosen for the way we run. It needs five rounds and not thousands, so 16 jobs work side by side;
a lost job is only missing data; it says how much each setting matters and how large its error is; there is no gain to guess.

### Simulation (`simulate.py`)
160 made-up surfaces (80 for 80,000 games) with 8 settings: lopsided losses, settings that partly replace each other. The noise of a pair is 0.20:
stored matches gave 0.149 (10+0.1) and 0.176 (16,000), but 0.20 to 0.21 in the dry run, where the two sides differ more. Elo at 10+0.1 over the defaults; "worse" is the chance to end below them.

| what there is to win | games | fit, 10+0.1: mean, worst tenth, worse | SPSA, the middle one of three gains | fit at 16,000, best points 0.2 of a step off | the same, 0.4 off |
|---|---|---|---|---|---|
| **+13.8** (best points 0.5 of a step away, a step costs 6) | 10,000 | +12.5, +3.6, 0% | +12.8, 0% | +10.6, 5% | +3.7, 35% |
| | 20,000 | **+12.9, +3.8, 0%** | +12.9, 0% | +10.9, 4% | +4.5, 32% |
| | 40,000 | +13.0, +4.3, 0% | +13.0, 0% | +11.0, 1% | +4.3, 34% |
| +12.8 | 80,000 | +12.1, +4.3, 0% | +11.8, 0% | +10.2, 1% | +3.1, 30% |
| **+3.8** (0.3 of a step away, a step costs 4) | 10,000 | +2.6, -0.1, 12% | +3.0, 6% | +1.6, 27% | -2.9, 78% |
| | 20,000 | **+3.0, +0.7, 4%** | +3.0, 4% | +1.7, 31% | -2.7, 71% |
| | 40,000 | +3.2, +0.6, 1% | +3.1, 2% | +2.0, 20% | -2.8, 80% |
| +3.6 | 80,000 | +2.9, +0.8, 4% | +2.9, 1% | +1.6, 24% | -2.0, 70% |

The means are good to +-0.7 (upper half) and +-0.3 (lower half). The prior was chosen among four on surfaces of the same kind, so the fit is shown at its best, like SPSA with its middle gain.

- After 20,000 games more games bring next to nothing. 10,000 would nearly do if the surface were as smooth as here; the other half is for what it does not model.
- **What is there to win decides, not the number of games.** +10 to +20 needs best points half a step or more from the defaults. Our single tests hint at less:
  growth +11 [+2, +21], mix 0.2 +6 [-8, +21], temperature flat between 1.0 and 1.4, all at 16,000 simulations. My guess, not a measurement: **+7, somewhere from 0 to +15**.

## Clock or fixed simulations
A game takes about 7 s at 16,000 simulations and 35 s at 10+0.1 on GitHub. Effects are about 1.6 times as large at 16,000 (questions 8, 16, 22, 26, 47), so it is some
nine times cheaper for the same precision. But the table shows the price: if the best points differ by 0.4 of a step between the two, most of the gain is lost, and more games do not help. Nobody has measured how far they differ; the first run's best point against the tune's will show it.
- Likely to shift: exploration constant, growth (it follows the visit count by definition), first-play reduction, both temperatures, check bonus (deeper searches find checks themselves).
- Less likely: mix weight, value spread.
- Fixed simulations do not see time: in a dry pair one side evaluated 33,800 positions a move and the other 48,000 on the same clock.

GitHub time is free, so the tune runs **at 10+0.1**, two games on two cores, as the timed matches. The 16,000 run only sets steps.

## Settings
| setting | default | step | limits | why this step |
|---|---|---|---|---|
| `MCTS_CPUCT` | 1.8 | x1.25 | 1.0 to 3.6 | 2.2 scored +3 and +5; 1.2 lost 38 with older nets |
| `MCTS_CGROW` | 0 | 0.3 | -0.3 to 1.2 | 0.4 scored +11 on top of the spread; lower, the exploration term could turn negative in large trees |
| `MCTS_FPU` | 0.3 | 0.1 | 0 to 0.7 | 0.2: -10, 0.6: -29, older nets |
| `MCTS_VSPREAD` | 1.0 | 0.3 | 0.1 to 1.7 | 0.5 more lost 54, 0.5 less about 12 |
| `MCTS_PTEMP` | 1.2 | x1.17 | 0.8 to 2.0 | 0.2 either way lost 17 and 10 |
| `MCTS_RPTEMP`, new: root temperature as a multiple of the tree's | 1 | x1.3 | 0.5 to 2.5 | never tried |
| `MCTS_VMIX` | 0.35 | 0.14 | 0.05 to 0.8 | 0.2: +6, 0.5: -20 |
| `MCTS_CHECKBONUS` | 1.0 | 0.7 | -0.5 to 3.5 | 2 against 1 scored -39 +- 34 with an old net |

Left out: `MCTS_VREF` (at spread 1 it does the same as the exploration constant); `MCTS_CBASE` (hardly told apart from the growth); `MCTS_QUICK` (on against off is +6, a change of
its threshold too small to see); the final-move rule (`MCTS_LCB` lost 7, question 40, and the compact tree does not have it); `MCTS_TMDIV` (question 7: flat, and it belongs to one time control);
`MCTS_NNUE_SCALE`, `MCTS_XCLIP` (they belong to the nets).

**Rule for the steps**, after the first run: a setting whose loss a step away is above 25 Elo (16,000 simulations), **by the data alone**, gets 0.7 of its step, once; on a log scale the factor to the power
0.7 (x1.25 becomes x1.169). The table prints that loss with its error, and the step for the tune; put it into `settings.json`. The fit with the prior cannot be used for this: it pulls 45 down to 17.5
(review). The data alone, 3,200 pairs, 12 made-up runs (`test_steps`): a true 45 is told as 44 +- 10 and was cut in 12 of 12; a true 6 as 7 +- 10, cut in 0 of 84. There is no rule for steps that are too
small: with +-10 a loss of 3 cannot be told from 6. Records hold values, not steps, so changed steps do not spoil old games. The first run gives no candidate; the tune starts from the defaults.

## Engine changes (default play identical)
- The compact tree follows `MCTS_CGROW` and `MCTS_CBASE` (one thread and several), with the plain tree's formula.
- `MCTS_RPTEMP`: the root's priors at another temperature, in a block of its own, also when the tree is kept. One thread only: **if a value other than the tree's is adopted,
  the search with several threads has to learn it first**, or be run without it.
- Shown by: `gate.py` (576 lines), 1,287 searches of 10 whole games against the build before (16,000 and 40,000 simulations), 783 searches with growth 0.3 against the plain tree of the
  build before, unit tests.

## State, failures, restart
The games are the only state. Each pair has a number and one line in a file that the job uploads even when it fails. Every batch reads all files of the run, fits, and plays the numbers that are
missing up to its end, so it also makes up for lost jobs; a sixth step does so for the last batch, and a last job only fits: **its table names the one candidate**, or says that pairs are missing.
The workflow listens to `mcts-tune-*` branches only, so a merge does not start it. Each record holds the commit and a sum over the engine, nets, build, runner, played settings and time control;
games with different sums are refused (not different commits: a request that goes on is a commit of its own). After a stopped run: push the request with `"resume": [run ids]`; nothing is played twice. A run without games in `resume` stops the job with its number.
Jobs stop starting games after `minutes`. Pairs with a time loss, crash or illegal move are left out and counted; above 1% (and 5) the run stops. Each job first runs the gate and checks that
all settings reach the engine and that the starting values are its defaults. Files stay 90 days.

## Acceptance (question 64), fixed before any game
- The candidate, the best point that the last job of the tune prints, against the defaults, same build, one thread, 10+0.1, two games at a time: `tune.py fit` prints the request.
- Openings: `accept-openings.txt`, 1,818, both colours, **3,636 games**: 818 of our own sets and the 1,000 of `openings-h.txt`, new, drawn from the public
  UHO_Lichess_4852_v1 book (less balanced; stored matches on that book have the same noise a pair, 0.149). The register's list of free ones was too long: 290 of the 332 in `openings-f.txt` 5768-6099 and all of
  7500-7699 are in stored games. Taken: b 1850-1999, 2200-2249; c 5850-5899, 5932-5999; d 5800-5999; f 8700-8999. The tune never draws them, nor those of the ratings and of Jackal and Monty.
- **Adopted only if the lower end of the 95% interval (by pairs) is above 0.500.** One match, one candidate, no second try on these openings. A time loss rate above 1% is looked into first.
- It needs about +4.8 to pass. Chance to pass if the truth is +3 / +5 / +8 / +10: 23 / 53 / 90 / 98%.

## Dry run (laptop, four games at once)
80 games at 16,000 simulations in 124 s (2,300 an hour); 24 games at 10+0.1 in 209 s (410 an hour); then four lines deleted and one cut off, and the next batch played
exactly those and its own (32 games, 275 s). No time loss, no fault.

## Doubts
- The workflow has not run on GitHub; the first run is its test.
- The surfaces, their size and the shift between simulations and clock are assumptions. A gain against ourselves is usually smaller against other engines: rate the result.
- The fit's own interval for its best point is rough: it held the truth in 58% of ordinary simulated cases (review), not 95%. The figure is optimistic when little is to be won (+4.5 told, +3.0 true).

## After the tune (31 December)
Adopted (question 64). The played settings are now in `experiments/t80-bootstrap/played-settings.txt`. `settings.json`, `tune.py` and `mcts-tune-batch.yml` still start
from the old ones: before another tune, take the new values as starts there and in the base of `tune.py` and of the workflow.
