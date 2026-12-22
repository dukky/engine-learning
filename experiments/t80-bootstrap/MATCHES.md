# Match register (from 22 Dec 2026)

Every question gets openings no earlier match has used, and its rule is written here before the
run. Openings: `openings-b.txt`, in the order `tc_match.py --seed 1` shuffles them; "block" is
the range of that order. Scores are per opening pair (`match/pairs.py`), 95% intervals.
`openings-t80.txt` is retired: its first 200 (shuffled) openings served all ~31 configurations before this date.

| # | Question | Block | Setup | Rule, fixed beforehand | Result |
|---|---|---|---|---|---|
| 1 | Is p1 + v1 (AVX-512 build) stronger than v2-engine? | 0-599 | 10+0.1, 1,200 games | yes if the lower bound is above 0.500; no if the upper bound is below 0.500; else "not separated" | |
| 2 | What are twice the simulations worth? p1 + v1 against itself: 32k vs 16k, 64k vs 32k, 128k vs 64k | 600-1099 | fixed simulations, 1,000 games each (same block for the three) | none, a measurement: Elo per doubling, prices all speed work | |
| 3 | Policy or value first? Policies r5, p1b x values NNUE only, our net only, mix 0.35; each against p1 + v1 mix | 1100-1599 | 16k simulations, 1,000 games each, then the same timed | the factor with the larger spread between its levels gets the GPU; "no decision" if the intervals of the two spreads overlap | |
| 4 | Rating at 10+0.1 | 1600-1649 per anchor | 7 anchors 2932..3273, normal draw rules, 100 games each, for p1 + v1 and v2-engine | none, a measurement | |
