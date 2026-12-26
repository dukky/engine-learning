# Known-answer test, second version: a large loss

Written on 26 December, after the first version (`KNOWN.md`) ended without a verdict because its loss, 4.0 Elo on the card, was too small to test with. A new test, not a repeat.
**Not started; it waits for a slot on the card.** The values of the start set are filled in below before the card is used, nothing else changes.

**Question.** If a set is known to be about 30 Elo worse than today's, does a tune on the card win the strength back?

**Start set.** The same six constants, moved the same way (the direction in which a loss was seen), further: K times `c_end` for each, one K for all six, within the tuner's ranges. K is chosen on
the CPU at 25,000 nodes a move: 1,000 pairs at K = 5 (4 steps lost 25.4 and 23.0 there, 1.7 steps 13.9; the card gave 4.0 for 1.7). Loss of 25 to 45: K = 5 stays. Otherwise K is
scaled once by the square root of 33 / loss, at most to 6. That figure only chooses the set; the card's own match counts.

**Procedure,** hard limit of 25,000 nodes, `cuda/known.sh` with another set and other openings: `loss` 5,000 pairs; then the gate; `tune` as in version one (24,000 games, 8 pairs a step, rate 2, 5,504 games
at once, all constants free, end values taken as they are); `back` 5,000 pairs. The short exactness check comes first. Average nodes within 1%, else no pass until repeated.

**Gate.** L is the loss measured on the card. The tune starts only if the 95% interval of L lies wholly above 15. If not: no tune, *no verdict*, and no third set without a new decision.

**Verdict.** R is the gain measured in `back`. *Pass* if R is at least half of L and its interval lies above 0. *Fail* otherwise.

**What a pass means: the tuner can repair large errors.** It finds the way back when several constants are far off and the slope is steep. It says little about finding 2 to 5 Elo near a good
setting, which is what our real tunes look for: there the slope is flatter and the noise the same. A pass therefore allows the next real tune on the card; it does not make its result
believable without a match, and a small gain found there still needs a timed match.

**What a fail means.** With a slope this steep a working tuner should not miss it: no more tuning on this card with a hard limit until the reason is found.

**Card time:** loss about 1.1 h (measured: 5,000 pairs took 62 minutes), tune 2.2 to 2.7 h, back 1.1 h: 4.5 to 5 h, in turns if need be. A gate that fails costs 1.1 h.
The node clock follows only if this passes, or if the study of search limits (`LIMITS.md`) gives a reason for it.
