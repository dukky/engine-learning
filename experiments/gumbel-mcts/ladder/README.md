# Gumbel-MCTS tiny ladder (16 Dec 2026)

Strength check of the handcrafted-eval, uniform-policy Gumbel-MCTS harness
(`gumbel_uci`, no policy net, no value head) against the weak CCRL Blitz 1CPU
anchors from the eval-only session.

## Method

- `gumbel_uci` at fixed `Sims` per move (ignores the clock), 16 games per
  anchor per budget (`-rounds 8 -repeat`, colours swapped, 10-ply random
  openings), concurrency 2.
- Anchors: Pasteque 0.0.0 (CCRL 350), Monchester 1.0 (565), Algae 1.1 (743),
  Megalodon 1.1.0 (935), Quokka 2.1 (1277), Minnow (1449; version uncertain,
  excluded from the primary fit as in the eval-only ladder).
- Time control 2+0.1 for all anchors except the Monchester CECP proxy, which
  needs 3+1 (its per-move latency is ~0.5-0.9 s and it forfeited every game at
  short TC).
- Adjudication as in the eval-only ladder: resign movecount=3 score=600,
  draw movenumber=40 movecount=8 score=10.
- Logistic MLE with fixed anchor ratings; 95% CI from the likelihood-ratio
  contour (2*dNLL = 3.841). Time-forfeit games are excluded (they were all
  opponent forfeits: Megalodon 4/4/5 at 64/256/1024 sims).

## Results (GumbelMcts score; forfeits excluded from the clean counts)

| sims | Pasteque 350 | Monchester 565 | Algae 743 | Megalodon 935 | Quokka 1277 | Minnow 1449* |
|---|---|---|---|---|---|---|
| 64   | 5-5-6 = 46.9% | 0-0-16 = 0% | 0-0-16 = 0% | 0-0-12 = 0% (4 ff) | 0-0-16 = 0% | 6-0-10 = 37.5% |
| 256  | 6-7-3 = 59.4% | 0-0-16 = 0% | 0-0-16 = 0% | 0-0-12 = 0% (4 ff) | 0-0-16 = 0% | 8-0-8 = 50% |
| 1024 | 9-6-1 = 75.0% | 0-0-16 = 0% | 0-0-16 = 0% | 0-0-11 = 0% (5 ff) | 0-0-16 = 0% | 7-0-9 = 43.8% |

(*Minnow not used in the primary fit.)

| sims | MLE Elo (no Minnow, no forfeits) | 95% CI | clean games | incl Minnow | 95% CI |
|---|---|---|---|---|---|
| 64   | 228 | 94-346 | 76 | 348 | 236-453 |
| 256  | 276 | 156-386 | 76 | 412 | 309-511 |
| 1024 | 322 | 208-429 | 75 | 437 | 334-536 |

Bootstrap (500 resamples of games within the clean primary set): 64 sims
[119, 314], 256 [204, 335], 1024 [238, 384] — similar to the LR interval.

## Reading it

- The bottom of the CCRL list is not internally consistent (as the eval-only
  session also found): the harness beats Pasteque 0.0.0 (350) 75% at 1024 sims
  but scores 0/16 vs Monchester 1.0 (565), 0/16 vs Algae (743) and 0/16 vs
  Quokka (1277). The fit is therefore a band, not a point; quote ~230-330
  (95% CI +-110-130) on the CCRL-Blitz-1CPU anchor scale, or ~350-440 if the
  doubtful Minnow row is included.
- 16x more simulations (64 -> 1024) bought only ~+90 Elo (~+23 per doubling).
- Not equal time: measured average move time was 1 ms (64 sims), 5-6 ms (256)
  and 30-32 ms (1024, max 79 ms), while the anchors averaged ~200-225 ms/move
  at 2+0.1. At equal time the number would be higher; extrapolating the sims
  scaling puts a ~200 ms budget (~6-8k sims) around +60-80 Elo over the 1024
  row, i.e. ~400-450.
- Context: raw 1-ply NNUE eval-only (main H1536 net) ~400 Elo; depth-1 +
  qsearch 2204; full engine ~3677. This harness uses the much weaker
  handcrafted v0 evaluation and a uniform policy, so ~320 at 1024 sims is
  expected — it is a correctness/plumbing harness, not a strength play yet.

## Files

- `run_ladder.sh` — fastchess driver (one PGN + log per sims/anchor).
- `analyze.py` — parses `ladder-s<sims>-<anchor>.pgn`, prints W/D/L, MLE and CI.
- `parse.py` — quick per-file score/termination summary.
