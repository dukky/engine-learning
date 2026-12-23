# Step 1: our value net on positions from our own search (written 23 December 2026, 17:30 UTC, before any data)

Approved by the owner after step 0 (question 34: the label itself in place of own-B, +156 Elo [+126, +187] at 800 simulations). Step 2 (60 M) is not approved.

- **Positions**: a random share of the leaves today's head evaluates in self-play (policy-18-more, own-B, 1,600 against 2,400 simulations), from openings of T80
  training hours, never from the match openings. Repeats within a batch are dropped. **Label**: Rustduck's score after 1,000 nodes, commit e9f66702 for all of them.
- **Held out**: whole batches of games from openings of their own, `val`; never trained on, only for the numbers below.
- **Pilot, 1 M positions, trained on the CPU** (own-B fine-tuned, labels only, no game results). Error = the trainer's loss against the label on `val`, each net at its
  own best scale. **Go on to 20 M only if** the net trained on 1 M has at least 10% less error than own-B, **and** the step from 500,000 to 1 M still brings at
  least 2%. Else stop and report.
- **20 M**: own-B fine-tuned on the desktop GPU, once the card is free (after about 00:15 UTC). To games if engine and trainer agree and its loss on T80
  (val200k.f) is not more than 15% above own-B's; a larger loss means that it has forgotten too much, then T80 positions are mixed in once.
- **Games**: 1,000 at 16,000 simulations against the head. **Pass: +10 Elo or more.** What follows (a timed match) is the usual rule and needs the owner's word only for step 2.

## Pilot result (23 December, 18:22 UTC): stopped by the rule

127,482 held-out leaves of 120 games; 945,765 training leaves of 900 games; 788 labels a second on each of canada's four CPUs, so 20 M would take about 5.6 hours.
Error against the label (squared error of the expected score, each net at its own best scale; four epochs, batch 2048, the better of two learning rates):

| trained on | error | against own-B | against half the data |
|---|---|---|---|
| nothing (own-B) | 0.03974 | | |
| 250,000 | 0.03149 | -20.7% | |
| 500,000 | 0.03147 | -20.8% | -0.1% |
| 945,765 | 0.03100 | **-22.0%** | **-1.5%** |

The first condition (10% less error) is met twice over, the second (2% from the last doubling) is not: 20 M positions are not made. A net of this size learns most of what
it can from a quarter of a million positions, and 78% of own-B's error stays. Four epochs learn the training positions by heart (training error 0.017 to 0.026); with
one epoch the three sizes give 0.0312, 0.0310 and 0.0309 (no best scale), so the conclusion is the same.

**Is the rest a matter of net size?** Little of it (`wide.sh`, asked by the coordinator, CPU, 28 minutes). own-A, twice as wide and trained as own-B, on the same 945,765
positions with the same settings: 0.03853 before, 0.02985 after (-22.5%), against 0.03100 for own-B: twice the width takes 3.7% off, the last doubling of the data took
1.5%. Rustduck's NNUE without any search, a much larger net: 0.03485 at its best scale. So most of what stays (about 0.030) looks like what a net without search
does not see in these positions, many of them with captures pending; only an experiment with captures resolved first, or other inputs, could show more.
Not separated: noise of the label itself (1,000 nodes).

## Games (question 36): the pilot net loses, -37 Elo [-48, -25] at 16,000 simulations

22% less error on the leaves, and clearly weaker. So the error against a 1,000-node search does not say how good a net is inside the mix. Not separated, possible reasons:
(1) it forgot what T80 games taught it (27% more loss there; the rule for step 1 asked for T80 positions to be mixed in above 15%, and this net was played without);
(2) its errors became those of Rustduck's NNUE, whose search wrote the labels, and the mix lives from two different opinions; (3) step 0 was played at 800 simulations,
where a better single value counts more than at 16,000, where averages do. Step 1 is closed with this; nothing more is planned without a new decision.

