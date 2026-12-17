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
- Value: NNUE from Rustduck (trained for alpha-beta, not for search).
- Policy: trained on 579k Rustduck labels at 1000 nodes (17.2% top-1 on held-out
  positions; 5.9% for capture-first ordering, 4.7% uniform).

## Next steps, in order

1. **Is the value any good for this search?** Measure how well the NNUE value
   predicts the result of the games played, by ply (AUC and calibration, from
   the match logs). If it is near chance, the value is the bottleneck. Owner:
   this step is laptop-cheap. Done criterion: a number per game phase.
2. **Search-generated targets.** Record, for each position in self-play at a
   fixed node budget, the root visit distribution and the game result. This is
   the data a value head and a policy trained on search targets need. Compute:
   desktop CPU after its jobs, or CI for a small run (no bulk generation on CI).
3. **Value head** on the shared trunk or on its own, trained on those targets.
   Gate: beats the NNUE value on held-out search positions (AUC or log loss),
   before any match.
4. **Policy trained on visit counts** (not single moves), then re-test priors.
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
