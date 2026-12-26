# Known-answer test, second version: a large loss

Written on 26 December, after the first version (`KNOWN.md`) ended without a verdict because its loss, 4.0 Elo on the card, was too small to test with. A new test, not a repeat.
**Not started; it waits for a slot on the card.** The values of the start set are filled in below before the card is used, nothing else changes.

**Question.** If a set is known to be about 30 Elo worse than today's, does a tune on the card win the strength back?

**Changed before any run, 26 December 10:00 UTC:** the node clock goes first (hard limit another day); the set is sized on the card, not the CPU; the tune's rate is 4 instead of 2, for
the reason under "Rate".

**Start set.** The same six constants as in version one, moved the same way, further: K times `c_end` for each, one K for all six, cut off at the tuner's ranges. In the card turn before the test, today's set
plays K = 5 over 1,000 pairs on the node clock (openings 38,000 to 38,999 of the first file, used by nothing else here). Loss of 25 to 45: K = 5 stays. Otherwise K is scaled once by the square root of 33 / loss, between 3 and 6 (loss not above 0:
K = 6), and not measured again. That figure only chooses the set; the test's own loss match counts.

**Procedure,** node clock with a bank of 1,000,000 and 10,000 a move, openings from the second file: `loss` 5,000 pairs (0 to 4,999); then the gate; `tune` 24,000 games, 8 pairs a step, **rate 4**,
5,504 games at once, openings 10,000 to 21,999, all constants free, end values taken as they are; `back` 5,000 pairs (5,000 to 9,999). The short exactness check comes first. Average nodes within 1%, else no pass until repeated.

**Rate.** A loss of 30 spread over 5 steps is a flatter slope than 13 over 1.7. On the simulated tuner (`cuda/known_power2.py`, a loss that grows with the square) rate 2 wins back only 16.5 of 30 there and
passes 70% of the time; rate 4 wins back 23 and passes 99%, and 100% at 4 and 3 steps. At 13 over 1.7 steps rate 4 passes 92%, rate 2 99%. A real tune near good values is a different case again.

**Gate.** L is the loss measured on the card in `loss`. The tune starts only if the 95% interval of L lies wholly above 15. If not: no tune, *no verdict*, and no third set without a new decision.

**Verdict.** R is the gain measured in `back`. *Pass* if R is at least half of L and its interval lies above 0. *Fail* otherwise.

**What a pass means: the tuner can repair large errors.** It finds the way back when several constants are far off and the slope is steep. It says little about finding 2 to 5 Elo near a good
setting, which is what our real tunes look for: there the slope is flatter and the noise the same. A pass therefore allows the next real tune on the card in that mode; it does not make its result
believable without a match, and a small gain found there still needs a timed match.

**What a fail means.** With a slope this steep a working tuner should not miss it: no more tuning on this card until the reason is found.

**Card time:** loss about 1.1 h (measured: 5,000 pairs took 62 minutes), tune 2.2 to 2.7 h, back 1.1 h: 4.5 to 5 h, in turns if need be. A gate that fails costs 1.1 h.
The hard limit is tested the same way another day, with a loss match of its own.

**The start set, chosen on 26 December by the rule above.** K = 5 lost 43.3 (34.3 to 52.3) over 1,000 pairs on the node clock, 24,900 against 24,825 nodes a move: inside 25 to 45, so K = 5 stays. Two of its values stand at the
edge of the tuner's ranges (null move 7000, second reverse futility margin 450), a third exactly on it (200).

| constant | today | start of test 2 |
|---|---|---|
| NmpBase1024 | 4608 | 7000 |
| ReverseFutilityMarginD2 | 90 | 200 |
| ReverseFutilityMarginD3 | 249 | 450 |
| FutilityMarginD1 | 75 | 150 |
| SeeQuietMargin | 17 | 37 |
| LmrTableBase | -260 | -660 |

**Is the node clock still the right limit, now that it plays 28 Elo weaker than *settled* at 5,000 nodes and about 7 at 25,000? Yes, looked at before the first game (26 December, 14:30 UTC).** Both sides of a tune have the same limit, so how strongly
that limit plays does not decide. What decides is whether a constant can win without being better. Under *finish* and *settled* it can, by spending more: a greedy setting gained 69 Elo with 22% more nodes, and on the clock the same setting lost 60 at equal nodes
(`LIMITS.md`, README). Only *hard* and the clock are proof against that. Of those two the clock is the one that resembles a real game, plays about 64 Elo better than *hard* at 5,000 nodes and about 74 at 25,000 (sums of the matches in `LIMITS.md`), and the start set was sized on it. *Hard* follows another day.
