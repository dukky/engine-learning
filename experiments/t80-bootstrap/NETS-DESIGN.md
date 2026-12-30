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

## What is not proposed, and why

- **A new value net.** No source of labels or positions with shown headroom is left (above). The small search at busy nodes (`MCTS_SUB`,
  question 58) is the other way at the same weakness.
- **A wider policy.** 2048 already costs more than a third of the search's time.
- **Fewer active units** (Net 2): measured, pays nothing.
