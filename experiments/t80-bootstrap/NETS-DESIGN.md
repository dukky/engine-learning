# The next net: a policy that is told where a move lands (design, 30 December 2026, before any training)

## What the record says

| tried | offline | games | what it teaches |
|---|---|---|---|
| value nets with more steps, more T80 data, other result weights (questions 27, 31) | 0.5 to 1.5% less loss | +6, +4, +2, none separated from 0 | at this shape T80 has nothing more to give the value net, and its loss does not predict games |
| value net on leaves of our own search, Rustduck's 1,000-node labels (36) | 22% less error against the label | **-37** | a net is 35% of a mix; one that comes to agree with the other 65% takes away the second opinion |
| correction nets on what the NNUE gets wrong (44, 46, 48) | | +23, +14, +11, adopted at +10 | training for the role in the mix works |
| the same, fitted again to today's NNUE (K186n) | 0.4% less error on T80, more on our trees | not played | that source is nearly used up |
| value net alone, without the NNUE (3, 6c) | | -264 to -354 | no net of ours can carry the value by itself at this cost |
| policy trained longer, wider, with threat states (22, 28, 30, 32) | loss 2.249, 2.219, 2.214, 2.176 | +13, +29, +18, +15 | the policy is where nets have paid; its loss points the right way, roughly |
| policy-2048-xl: twice the steps again | 2.1759 to 2.1699 | -3 [-24, +17] | training and held-out loss are equal (2.17): the net is short of capacity, not data |
| policy on positions of our own trees (Net 3a) | KL distance the same as on T80 positions | not played | a different data source is not the gap |
| check bonus: a hand-set +1 on the logit of checking moves | | +38 | **facts about a move that the net cannot work out are worth a lot** |

The losses fit the same picture (`match/misses-RULES.md`): of the moves that lost games, the opponent's reply had hardly any prior in most of the
policy cases, and a static judge repairs almost none of them.

## Why earlier tries failed, in short

1. **More of the same against a full net.** Steps and data past the point where training and held-out loss meet.
2. **The wrong target for the role** (value): a better judge on its own is not a better 35% of a mix.
3. **Expected gains too small to see.** 1,200 games resolve about 10 Elo. A plan that hopes for 4 to 10 ends in "not separated".
4. **No ceiling test first**, where one was possible.

## The design

Today a move's logit is `row[from, to] . h`, with `h` the net's 256 outputs. The inputs say which **pieces** are attacked and by what, but
nothing says whether the square a piece would **go to** is attacked, defended or safe, when it is empty. The net would have to work out exchanges
in one hidden layer. It is also not told whether a move gives check (hence the hand-set bonus).

**Move rows by class.** `row[from, to, c] . h`, where `c` is one of four: (gives check: no / yes) x (static exchange: does not lose material /
loses material). Trunk, inputs, width and head arithmetic are unchanged.

- Cost at play: one exchange test per legal move (our own `see_ge`, threshold 0; checking flags are computed already). Estimate: about 1.5 us a
  policy call of about 17 us, so 2 to 4% of the search, 3 to 6 Elo. To be measured before training, not believed.
- Size: the head grows from about 4 MB to 17 MB; only the rows of legal moves are read. Rare classes (checking and losing) see little data: each
  row is the sum of a shared `[from, to]` row and a class correction, folded into one table at export, as our other factorised tables are.
- The hand-set check bonus goes; the rows can learn it.
- Trainer: the data pipeline has to give each legal move's class (computed by the same Rust code as the engine's, so there is one definition),
  and the logit index becomes `4 * index + class`. Parity test: engine against trainer on 2,000 positions, as before.

Kept for a later, separate try, so that one question is asked at a time: the mirrored net (files reversed when the own king stands on a to d),
built and waiting in the trainer and on branch `mcts-mirror-1229`. It adds capacity at no arithmetic. Its screen has no recorded result yet.

## How we will know, decided now

0. **Ceiling test, no training, CPU only.** On held-out T80 positions, take policy-2048-xl's logits and fit three numbers: one offset for each of
   the three classes other than (quiet of check, safe). Report the fall in policy loss. **Go on only if it is 0.010 or more.** This is a floor
   for what the rows can learn (they can condition on the position, a single offset cannot). If the net already knows about exchanges, the offsets
   come out near 0 and the idea is closed for a few minutes' work. It can also be played as is: a setting that adds the offsets, 1,000 games.
1. **Speed** of the class computation in the engine, with random extra rows: at most 4% fewer simulations a second on AVX2, AVX-512 and NEON.
2. **Screen** on the card: 100,000 steps from nothing, the same data and seed, once plain and once with classes (about 17 minutes each).
   Bar: held-out loss lower by **0.030 or more** (about 20 Elo by the rough rate 0.01 = 7 Elo), else closed.
3. **Full run**, 400,000 steps as policy-2048-long, only after 2. Bar: 2.14 or less (policy-2048-long 2.1759).
4. **Games**: 1,000 at 16,000 simulations against the head, +20 Elo or more; then 1,200 at 10+0.1, adopted only if the lower end is above 0.

Expected: a screen gain of 0.02 to 0.06 and +15 to +35 Elo on the clock. My estimate of success is one in two. It rests on the check bonus
(+38) and on the input list; neither is a measurement of this design, which is why step 0 comes first.

## Result of step 0: no go (30 December 2026)

**Fall in policy loss 0.0037 [0.0033, 0.0042]; the bar was 0.010.** `val200k.f`: 200,000 records, 1,826 whole games of the held-out July hour, loss
2.1699 as the trainer gave it. Offsets fitted on half of the games (100,392 positions), reported on the other half (99,608); intervals from
resampling games. `convert classes`, `class_logits.py`, `class_offsets.py`; the classes agree with python-chess (checks) and a plain
exchange search on all 139,207 moves of 5,000 positions.

| on the reporting half | loss | fall from no bonus | fall from the bonus of +1 | most visited move under 5% prior |
|---|---|---|---|---|
| net alone | 2.1780 | | 0.0167 | 13.95% |
| with the hand-set check bonus of +1, as played | 2.1947 | -0.0167 | | 15.44% |
| check offset alone, +0.11 | 2.1778 | 0.0002 | 0.0169 | 14.00% |
| **three offsets: check, safe +0.17; quiet, losing -0.36; check, losing -0.44** | **2.1743** | **0.0037** | 0.0204 | 13.74% |
| +1 kept, one offset for losing moves, -0.48 | 2.1895 | -0.0115 | 0.0052 | 15.06% |
| +1 kept, two offsets for losing moves, -0.31 and -1.34 | 2.1869 | -0.0089 | 0.0077 | 14.98% |

- **The two readings differ.** Against the played setting the fall is 0.0204, over the bar, but 0.0167 of it is only the bonus taken away again. With the
  bonus kept, what exchanges add is 0.005 to 0.008, under the bar as well. The rule is about the net's own logits: 0.0037.
- At the played temperature of 1.2 the fall is 0.0106 from no bonus, 0.0187 from the bonus and 0.0116 to 0.0133 with the bonus kept. Part of that is the
  offsets sharpening what the temperature flattened: the net alone at temperature 1 (2.1780) is still better than the three offsets at 1.2 (2.1851).
- **The bonus of +1 is not a fact the net lacks.** The data ask for +0.11, and +1 makes the loss worse. Its Elo came from searching checks more than the
  target does, so it was no evidence for this design.
- The net knows exchanges mostly: losing moves are 28% of the legal moves, get 6.9% of its prior and 5.1% of the target.
- More classes add little: by moving piece 0.0050, by size of the loss 0.0050, by piece and phase (54 offsets) 0.0052, by to-square (192) 0.0040.
  By men on the board: over 24 0.0010, 13 to 24 0.0073, 12 or fewer 0.0026. Controls without classes give 0.0000.

Not answered: rows can depend on the position and offsets cannot, so this is a floor, as said above. Float logits were used, not the engine's int8.
Loss is not Elo: question 59 plays an offset for losing moves.

## What is not proposed, and why

- **A new value net.** No source of labels or positions with shown headroom is left (above). The small search at busy nodes (`MCTS_SUB`,
  question 58) is the other way at the same weakness.
- **A wider policy.** 2048 already costs more than a third of the search's time.
- **Fewer active units** (Net 2): measured, pays nothing.

## Correction, 31 December 2026

The mirrored net's screen had been run on 29 December and its result never written down: 2.2040 against 2.2107 for the plain net, 0.0067 less where 0.020 was asked, so closed by its rule.

**The closure of the move-class net (step 0 above) was wrong.** Its test added fixed offsets to a finished net's output and never trained a row. An offset is one number for every position; a row is multiplied with the net's view of the position, so it can say
when a losing capture or an attacked square matters. The offsets gave 0.0037 and were called a floor, but the bar treated them as the ceiling. Trained, the same facts and a few more lower the loss by 0.10 to 0.13 in short runs from nothing and by 0.021 within 8,000 steps from today's net,
and that last net scores +22 [+13, +30] against it at equal simulations. Lesson: a ceiling test must be able to reach the ceiling; a short training from nothing, all arms on the same positions, costs an hour on a processor (`lab/`). Details: `POLICY-PLAN-2026-12-31.md`.
