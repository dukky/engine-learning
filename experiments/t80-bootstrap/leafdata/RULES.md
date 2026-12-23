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
