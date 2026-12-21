# gumbel-search

Gumbel MCTS on the chess core, with a batched policy net, a UCI front end
(`gumbel_uci`) and a node-matched match runner (`match/match.py`).

- Position and evaluation: `../chesscore-nnue` (the NNUE value); moves and
  hashing: `../chesscore`.
- Policy: `../policy-net` (`.rdpol` file, passed as `GUMBEL_NET` or `EvalFile`).

## Status (17 Dec 2026, laptop)

- Works: finds mate-in-one and the Scholar's mate, takes a free queen, plays
  legal games, runs about 95k root simulations per second in lockstep with the
  net (2.2x one tree at a time).
- Strength: not competitive yet. Node-matched, 800 nodes: 1-5-42 vs v0, 0-48
  vs v1. 5000 nodes: 0-1-19 vs v0, 0-20 vs v1. Random mover: 17-3-0.
  Logs: `match/` runs in `/private/tmp` scratch (not kept); rerun with the
  commands below.
- Value: NNUE from Rustduck (trained for alpha-beta, not for search). Predicts
  game results well after the opening (AUC 0.91 overall, 0.70 in plies 0-20).
- Policy: trained on 579k Rustduck labels at 1000 nodes (17.2% top-1 on held-out
  positions; 5.9% for capture-first ordering, 4.7% uniform).

## Advice received (17 Dec, Opus subagent) and first ablation

Advice: the 0-48 result against v1 is a structural flaw, not under-training.
Likely causes: (1) no quiescence at the leaves, so a sim scores a possibly hanging
position with a static eval; (2) the value scale in sigma(q) may be wrong. Order:
ablations at fixed sims (uniform vs policy prior; NNUE leaves vs capture-only
quiescence; a q-scale sweep), match by wall time or total evals rather than nodes,
an alpha-beta control with the same NNUE, a root-sanity check against Rustduck-
labelled positions, and a tactics suite. Kill: after the leaf and scale fixes,
under 35% vs v0 over 100 games at equal wall time means stop the question. Do not:
more self-play at 800 sims, more heads or bigger nets before the search is sound,
or CI gates before the ablations.

Ablation 1 (done): uniform prior vs trained prior, 800 sims, 40 games each vs v0.
Uniform: 0W 1D 39L. Trained prior: 1W 5D 34L. The prior helps a little; it is not
the main problem.

Timing note: at equal nodes the search costs far more per node than v0 (policy and
NNUE per leaf), so node-matched is not time-matched. Measure with in-process timing
(process start-up dominates the command-line timings).

Ablations 2-3 (17 Dec, 40 games each vs v0 at 800 nodes; `GUMBEL_QDEPTH`, `GUMBEL_VSCALE`):
- static NNUE leaves, value scale 0.1 (baseline): 1-5-34 (score 0.087)
- quiescence leaves (capture-only, 8 plies), scale 0.1: 3-4-33 (0.125)
- quiescence, scale 0.02: 0-0-40 (0.000)
- quiescence, scale 0.5: 4-6-30 (0.175), the best of the sweep
- quiescence, scale 1.0 and 2.0: 1-1-38 (0.037) both
- best setting at 5000 nodes vs v0 at 5000 nodes, 20 games: 0-0-20

Reading: quiescence and the value scale each move the score a little, but nothing
gets near the 35% kill threshold. Per the advice, the question "can this search beat
alpha-beta on CPU with these nets" is answered no for now. Not tested: equal wall time,
the alpha-beta control with the same NNUE, a tactics suite, and check evasion in
quiescence. Those would not change the answer unless one of them is dramatically
different from what we have seen.

## Status: parked (17 Dec)

Decision: stop the "MCTS beats alpha-beta on CPU" question for now. Evidence against
the current nets is in the ablations above. Komodo Dragon is not counter-evidence: its
default search is alpha-beta with NNUE, and its MCTS mode is an option (ChessBase
reports it did well against grandmasters in handicap games, but not against engines).
Revisit when a policy and value trained for search are available at a size and
inference cost closer to Lc0-style networks, or if the owner wants a CPU MCTS
engine as a research exhibit. The salvage path (policy as a move-ordering or root
prior in Rustduck) is not started.

## Next steps, in order (paused)

1. **Is the value any good for this search?** DONE (17 Dec). `match/value_check.py`
   on 6,798 logged positions (800 and 5000 nodes, v0 and v1): AUC 0.91 overall;
   0.70 for plies 0-20, 0.94 for 20-40, 0.995 for 40-80. The value is informative,
   so it is not chance-level. Caveat: outcome labels are hindsight, so late-game
   AUC is flattered; the opening number (0.70) is the one that matters for choices.
   Policy diagnosis (done, `match/policy_check.py`): the policy's top move is the
   winner's move 21% of the time in plies 0-20 (chance 3%), but only 8% in 20-40 and
   6% in 40-80 (mean rank 14-16 of about 30). The policy is weak in the middlegame,
   where most decisions are made, so steps 3-4 move up.
2. **Search-generated targets.** DONE (17 Dec, laptop CPU). `src/bin/selfplay_targets.rs`:
   2,100 self-play games at 800 simulations per move (6 processes, 6 random opening
   plies), 368,719 positions with root visit counts, root value and result, in
   `data/` (gitignored, 136 MB). Results: 86k wins, 85k losses, 197k draws. Draws
   dominate: 81k positions end at the 300-ply cap, 69k in insufficient material,
   46k by the 50-move rule. Search root value AUC vs result: 0.854.
   Consequence: the targets are weighted towards dead draws; before training, either
   filter positions (drop the fully drawn endgames) or raise the ply cap and add
   adjudication. Step 3 starts with that decision.
3. **Value head** on the shared trunk or on its own, trained on those targets.
   Gate: beats the NNUE value on held-out search positions (AUC or log loss),
   before any match.
4. **Policy trained on visit counts** (not single moves), then re-test priors.
   NEXT. The policy is the weak part (middlegame top-1 6-8%). Train on the root visit
   distributions from `data/` (soft targets), with the same features and net shape, and
   check the top-1 and mean rank again on held-out positions before any match.
   RESULT (17 Dec, `match/policy_visits.py`; held-out ~190 games, 27,654 positions):
   - visit-trained policy: top-1 21.9% (agreement with the search's most visited move),
     mean rank 6.66, cross-entropy to the visit distribution 2.639.
   - current policy: top-1 21.8%, mean rank 6.02, cross-entropy 2.678.
   A tie on top-1 and mean rank (the current one ranks slightly better), a small
   cross-entropy gain. NOT a clear pass. The policy was trained on too little search
   data to move the middlegame numbers; more self-play (and a bigger net or features
   for the middlegame) is the next lever, and any new priors need a match before they count.
5. **Strength gate**, only after 3: node-matched matches vs v0 at 5000 nodes,
   at least 200 games, on CI. Pass = score above 50% against v0. Kill if the
   gap to v0 does not shrink after steps 3-4.

Not on the list: more simulations alone (5000 vs 800 barely changed the result),
and CI runs of more games at the current strength (the gap is already clear).

## Commands

```bash
GUMBEL_NET=../policy-net/out/p579k-e6.rdpol \
  ../policy-net/.venv/bin/python match/match.py \
  --a "./target/release/gumbel_uci" --b "../../v0-engine/target/release/v0-engine" \
  --nodes-a 5000 --nodes-b 5000 --pairs 10 --openings ../../tools/openings.txt
```

## 21 Dec 2026: restarted with a net trained on Lc0 test80 games

See `../t80-bootstrap/README.md`: policy top-1 vs the T80 move 33-34% in the middlegame
(old policy 15% on the same data), new `mcts_uci` (net value or net + NNUE-q value, PUCT
interior option, repetition draws, clock budget). Node-matched it now beats v0 at 800 nodes
(+115 +-73 at 800 sims with PUCT) and scales with sims; at 10+0.1 it still loses 0-15-85.
