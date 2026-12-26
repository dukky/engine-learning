# Known-answer test of the tuner on the card

Written on 25 December, before the first card run. `cuda/known.sh` carries it out with the values in `cuda/known.conf`.

**Question.** If a set of constants is known to be worse than today's, does a tune on the card win the strength back? The last tune there moved little and
its match said +1.2 (-2.5 to +4.9), which a working tuner at a good starting point and a broken one would both give.

**The known loss.** Six constants, each moved by 1.7 of its end step (`c_end` in `port/tune_sets.h`); the other eleven stay.

| constant | today | start of the test |
|---|---|---|
| FutilityMarginD1 | 75 | 101 |
| ReverseFutilityMarginD2 | 90 | 127 |
| ReverseFutilityMarginD3 | 249 | 326 |
| SeeQuietMargin | 17 | 24 |
| NmpBase1024 | 4608 | 5798 |
| LmrTableBase | -260 | -396 |

How it was chosen, on the CPU at 25,000 nodes a move: the same six moved by 2 steps towards narrower margins, more reduction and a shallower null move lost nothing measurable
(-1.4 +-13, 500 pairs), moved the other way they lost 19.1 +-13 (500 pairs) and, on fresh openings, 17.2 +-9.2 (1,000 pairs). 4 steps lost 25.4 and 23.0. Pooled 17.8 at 2
steps; scaled down to 1.7 steps for a loss of about 13 if it grows with the square, inside the 10 to 15 asked for. The set itself is measured on the CPU
as well, 1,500 pairs; that figure is only reported, the card's own match counts.

**Procedure,** for each mode by itself: `hard` (25,000 nodes for every move) first, then `clock` (bank of 1,000,000 nodes and 10,000 a move).

0. `check`: 2,600 searches equal the engine's, 300 of them on node clocks; 256 whole games in each mode, replayed by the engine. Any difference: no test.
1. `loss`: start values against today's, 5,000 pairs, openings 0 to 4,999.
2. `tune`: from the start values, 24,000 games, 8 pairs a step, rate 2 (twice OpenBench's 0.002), 5,504 games at once, openings 10,000 to 21,999. All constants may
   move, the tuner is not told which are wrong. The end values are taken as they are, rounded; none is looked at or left out.
3. `back`: end values against the start values, 5,000 pairs, openings 5,000 to 9,999, which neither the tune nor `loss` used.

Same nodes: every match prints both sides' average nodes a move. If they differ by more than 1%, the result is given with that remark and does not
count as a pass until it is repeated with equal ones. Matches are not stopped early; an aborted one is played again from its beginning.

**Verdict.** L: the loss measured in 1. R: the gain measured in 3.

- **No verdict** if the 95% interval of L reaches down to 5 or less: then the loss was too small to test with.
- **Pass** if R is at least half of L and the interval of R lies above 0.
- **Fail** otherwise.

On a simulated tuner with the noise of our games and a loss of 10 to 15 (`cuda/known_power.py`), a working one passes 89 to 100% of the time and
one that does nothing useful 1 to 4%. The model assumes a loss that grows with the square and constants that do not depend on each other.

**What follows.**

- `hard` passes: the card may be used for the next real tune in that mode with exactly these settings (`cuda/tune-next.sh`).
- `hard` fails: no more tuning on this card with a hard limit. `clock` is tested only if it was not yet, and decides about itself.
- Both fail: we stop tuning on this card.
- Both pass: `hard` stays the default unless `clock` wins back more by more than the two errors together.
- A pass says that the tuner finds its way at 25,000 nodes. That such values help in timed games is a separate question:

**Timed games** (OpenBench, not part of the verdict): rustduck branch `known-answer-1225`, f5ff74bc, bench 146210, against main a625faf0, bench 137136. Fixed 8,000 games at
10+0.1, one thread, Hash 256 and the book UHO_Lichess_4852_v1.epd for both, no early stopping. Never to be merged. Reading, fixed now: if its interval lies below 0, what the card calls worse is worse on
the clock too. If the interval includes 0 while the card's loss is clear, then values tuned at 25,000 nodes must each pass a timed match before they are believed, even
after a pass here. If the set is better on the clock, tuning at 25,000 nodes points the wrong way for these constants, and we do not tune them on the card.

**Card time,** calculated from 9.93 M nodes/s less 7% for whole games and 3.1 M nodes a game; the last games of each run take up to half an hour more:

| | hard | clock |
|---|---|---|
| check | 0.2 h | (in the same run) |
| loss | 0.9 to 1.4 h | 0.9 to 1.4 h |
| tune | 2.2 to 2.7 h | 2.2 to 2.7 h |
| back | 0.9 to 1.4 h | 0.9 to 1.4 h |
| all | 4.3 to 5.7 h | 4.1 to 5.5 h |

The clock's speed on the card is not measured; `check` measures it.

---

## Results, added as they come (the text above is unchanged since 25 December, b027408)

- **CPU, the exact set at 25,000 nodes a move,** hard limit, 1,500 pairs, fresh openings: -13.9 (-21.6 to -6.3), 24,808 against 24,810 nodes a move.
- **Timed games,** OpenBench 165, 8,002 games at 10+0.1, no time losses: **-7.7 (-11.7 to -3.8)**. The interval lies below 0, so by the rule above: what the card
  calls worse is worse on the clock too. The loss is about half of that at 25,000 nodes.
- Seen on the way: two steps off in the same direction lose 13.7 (5.0 to 22.5) on the node clock, 1,000 pairs.
- **Card, `check` (26 December, b027408): all equal.** 2,600 searches, 300 of them on node clocks, and 256 of 256 whole games in each mode replayed by the engine. 10.29 M nodes/s in
  the hard mode, 24,994 nodes a finished search.
- **Card, `loss`, hard: -4.0 (-8.0 to +0.1),** 5,000 pairs, 24,814 against 24,818 nodes a move.
- **Verdict for `hard`: none; the test loss was too small.** The interval of L reaches down below 5. This says nothing for or against the tuner. The tune, 7 minutes old, was
  stopped and nothing is read from it. The clock half would have started from the same set and was cancelled before its first game; its searches and games are exact, its tuning is untested.
- The error was in choosing the set: from matches of 500 to 1,500 pairs, whose errors were as large as the loss asked for. A new test, with a larger loss, is in `cuda/KNOWN2.md`.
