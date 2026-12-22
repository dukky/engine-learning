# Match register (from 22 Dec 2026)

Every question gets openings no earlier match has used, and its rule is written here before the
run. Openings: `openings-b.txt`, in the order `tc_match.py --seed 1` shuffles them; "block" is
the range of that order. 4,000 openings, none in `openings-t80.txt`.
Scores are per opening pair (`match/pairs.py`), 95% intervals.
`openings-t80.txt` is retired: its first 200 (shuffled) openings served all ~31 configurations before this date.

| # | Question | Block | Setup | Rule, fixed beforehand | Result |
|---|---|---|---|---|---|
| 1 | Is p1 + v1 (build with the merged mcts-simd speed work) stronger than v2-engine? | 0-599 | 10+0.1, 1,200 games | yes if the lower bound is above 0.500; no if the upper bound is below 0.500; else "not separated" | |
| 2 | What are twice the simulations worth? p1 + v1 against itself: 32k vs 16k, 64k vs 32k, 128k vs 64k | 600-1099 | fixed simulations, 1,000 games each (same block for the three) | none, a measurement: Elo per doubling, prices all speed work | |
| 3 | Policy or value first? Policies r5, p1b x values NNUE only, our net only, mix 0.35; each against p1 + v1 mix | 1100-1599 | 16k simulations, 1,000 games each, then the same timed | the factor with the larger spread between its levels gets the GPU; "no decision" if the intervals of the two spreads overlap | |
| 4 | Rating at 10+0.1 | 1600-1649 per anchor | 7 anchors 2932..3273, normal draw rules, 100 games each, for p1 + v1 and v2-engine | none, a measurement | |
| G1 | What does collecting many leaves at once cost at equal simulations? p1 + v1 with `MCTS_BATCH` 8, 32, 128, 512 (visits counted only, `MCTS_VLOSS=0`) and 512 with `MCTS_VLOSS=0.3`, each against the sequential search | 2000-2199 | 16k simulations, 400 games each, same block (agent servers, not CI) | none, a measurement: the price of a batch for the GPU question | Elo against the sequential search: 8 in flight +7 [-18, +32] (200 games); 32: -5 [-30, +20] (200); 128: -61 [-83, -39] (300, stopped short of 400); 512: -126 [-165, -89] (150, stopped short); 512 with vloss 0.3: -92 [-126, -61] (200, stopped at half). Stopped early to free the servers, not because of the scores |
| G2 | Equal time with today's nets on the M3 GPU: batched search with the simulations measured there against the sequential search at 40k. (a) 128 leaves x 2 batches at 50.8k (1.27x); (b) 256 x 2 at 54.8k (1.37x) | 1650-1849 | 400 games, (a) first; CPU evaluator, fixed simulations | GPU helps with today's nets if the lower bound is above 0.500, does not if the upper bound is below; else "not separated". Predicted on 22 Dec before play: (a) 0.457 (-30: +40 for the simulations, -70 for batching), (b) 0.443 (-40) | (a) 400 games, +48 =273 -79, **0.461 [0.435, 0.487], -27 [-45, -9]: a GPU does not help today's nets on the M3**. (b) not played (dropped to free the servers) |

Notes
- Requested together on 22 Dec, ~09:05 UTC, before any of these games was played. The timed half of question 3
  follows in the next batch, with the same rule.
- From here on every game record holds the time of each move (`ms`).
- r5 is an old-format net: with more than 32 active inputs (mostly the first moves) it uses f32 instead of int8,
  which changes its searches slightly since the speed merge. p1, p1b, v1 and v2 are not affected.
