# Known-answer test 3: does a tune on the card win back a small loss? (28 December 2026)

Written before any run. Test 2 (`KNOWN2.md`) passed with a loss of 36 Elo (+27.9 won back). Real tunes look for 5 to 10. An outside review (rustduck
`docs/gpu-search-review-2026-12-27.md`) asked for this test: a modest loss set independently, several seeds, unchanged settings as control, timed CPU games on fresh openings.

**Program:** `bin/wt` of 27 December (release 1.1's search and net), 25,000 nodes for every move, 444 KB a player, GTX 1080 Ti at 150 W.

**Known loss.** The six constants of test 1, each moved by 1.7 of its end step in the same direction, from today's values: NmpBase1024 4704 to 5894, ReverseFutilityMarginD2 94 to 131,
ReverseFutilityMarginD3 235 to 312, FutilityMarginD1 74 to 100, SeeQuietMargin 16 to 23, LmrTableBase -250 to -386. The same move from the values before the last tune lost
7.7 (3.8 to 11.7) in 8,002 timed games.

**Tunes,** 24,000 games each, 8 pairs a step, rate 2, all 16 constants free, the tuner is not told which are wrong; end values rounded and taken as they are.
- W1, W2, W3: from the worse set, seeds 3001 to 3003, openings 0, 12,000 and 24,000 (12,000 each) of the first file.
- C1, C2: from today's values, seeds 3004 and 3005, openings 0 and 12,000 of the second file.

**Judged by timed games only** (OpenBench, 10+0.1, one thread, Hash 256, UHO_Lichess_4852_v1, no early stopping):
- L: worse set against today's, 8,000 games. *Gate:* if its interval does not lie wholly below 0, there is no verdict.
- R: each of W1 to W3 against the worse set, 4,000 games each, pooled (about +-3.3 without the spread between tunes; that spread is reported).
- C: C1 and C2 against today's, 4,000 games each, pooled.

**Pass:** R at least half of L, R's interval above 0, and C not below -3. **Fail:** R's interval includes 0, or R below a quarter of L. Anything else: no clear answer.
In the simulation used for test 2 (which foretold 77% won back; 78% came) a tune of this kind wins back 6.3 of 8 (+-0.8 a run) and costs about 1 from values that are already good.

**What follows.** Pass: the tune of the next net may run on the card with these settings, its result still needs a timed match. Fail: real tunes stay on the CPU servers; the card's tuner is for large errors only.

**Loss match:** OpenBench 206, rustduck branch `known-small-1228` 03552c30 (bench 171669) against main 50488d36 (146525). Submitted before the first tune.
