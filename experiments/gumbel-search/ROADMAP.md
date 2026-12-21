# gumbel-search roadmap: a CPU-only MCTS engine, and the kill gate

Status 17 Dec 2026. The code is on branch `chesscore-perft` (25 commits ahead
of main: chesscore, chesscore-nnue, gumbel-search, perft CI); the state of
record is `experiments/gumbel-search/README.md` there. This file is on `main`
so it is found without reading the branch.

## Goal

A cool, playable alternative engine, not a Rustduck rival: a fully CPU-only,
non-alpha-beta chess engine (Gumbel MCTS + small policy net + NNUE value,
AVX2/AVX-512, no GPU), with an honest account of what CPU-only MCTS can do.

- It does not need to approach Rustduck's 3692. The CPU-only single-CPU
  reference points (CCRL lists read 21 Dec 2026) are Jackal 2.0.0 64-bit, an
  MCTS engine: 3462 +-15 CCRL Blitz (rank 137; Jackal 1.0.0 was 2949) and
  3361 +-12 at 40/15; and Lc0 on 1 CPU: ~3008 Blitz, up to ~3385 at 40/15,
  with nets trained at GPU scale. So ~3400+ on one CPU is shown to be
  possible for MCTS; the older "~3008 ceiling" in this file was out of date.
  (Published results only; no engine code read.)
- "Real" = a UCI binary + docs: build/run, the Elo-vs-sims curve, what failed,
  sample games. Success is roughly **2400-2800 and playable**; ~3000 would be
  excellent. Beating v0 (~1820) is the entry gate, not the finish line.

## Where it stands (numbers, 17 Dec)

- 95k root sims/s in lockstep with the net (2.2x one tree at a time).
- Node-matched: vs v0 (~1820) 1-5-42 at 800 nodes and 0-1-19 at 5000; vs v1
  (2810) 0-48 and 0-20; vs a random mover 17-3-0 (three draws is a smell).
- **More sims barely change the result** (5000 vs 800) - it is not a
  throughput problem. The bottleneck is prior/value quality and bugs below.
- Policy top-1: 21% (plies 0-20), 8% (20-40), 6% (40-80), chance 3%; mean
  rank 14-16 of ~30. NNUE value AUC 0.91 overall but 0.70 in plies 0-20.
- Gates failed, not passed: value head ties the NNUE value (standalone
  worse); policy trained on visit distributions ties (top-1 21.9 vs 21.8).
- 2,100 self-play games at 800 sims = 368,719 positions (86k W / 197k D /
  85k L; 136 MB, gitignored).

## Where the strength leaks (read first)

1. **Leaf evaluation is bare static eval.** `HandcraftedEvaluator` is
   `tanh(cp/400)`; the NNUE path calls `board.evaluate()` with no quiescence
   and no shallow search. Leaves are tactically blind (horizon effect) -
   this alone can explain much of the weakness, including draws vs random.
2. **Repetition is not tracked in the tree** (only mate/stalemate, 50-move
   clock, insufficient material): cannot convert wins, shuffles into draws.
   Also no tree reuse between moves; promotions share a from/to policy logit.
3. **The prior is near-uniform** (top-1 6-21%). Gumbel MCTS needs a prior to
   focus; with a near-uniform one extra sims just spread visits. The data/net
   loop is the lever - but only after 1 and 2.

## Next steps, in order

### 0. Fix the basics (days; no training)

- Leaf: capture-only quiescence (or depth-2 alpha-beta) at the leaf, reusing
  chesscore/Rustduck's qsearch - "alpha-beta as an extension of the MCTS
  leaf". Measure it.
- Repetition (2-fold) in search and root; promotion logits (4 promotion
  outputs, or separate promotion moves in the policy); tree reuse (optional).
- Sanity gates: random mover 20-0 at 800 nodes; mate-in-N; v0 at 4k / 16k /
  64k nodes must show Elo rising with sims (+>=100 from 800 -> 16k nodes over
  >=100 games). **If Elo does not rise with sims after these fixes, stop and
  debug the search (selection/Q/backup) - do not train.**
- Baseline equal-time match: 200 games at 10+0.1 vs v0 (the node-matched
  numbers are stacked against MCTS; we need its real level).

### 1. Data + policy net round (the big lever, ~2 weeks hobby time)

- Self-play targets: 20-50k games at 1,600 sims; drop the dead draws (300-ply
  caps, insufficient material, 50-move) per the README; policy target = root
  visit distribution; value target = result / root value.
- Policy net: wider (e.g. 768 -> 512 -> ...), with promotion outputs; train on
  the 1080 Ti.
- Gate on held-out positions **before any match**: middlegame top-1 >= 30%
  (now 6-8%), mean rank <= 4-5 (now 14-16). No match otherwise.
- Value: keep NNUE (AUC 0.91 is fine). Add a Syzygy 3-4-5 probe at leaves -
  cheap, fixes endgames and the draw-vs-random class. A new value head already
  tied NNUE; optional, later, on search root values.

### 2. Search / CPU work

- Batched leaf evaluation inside one tree (virtual loss / several leaves per
  batch; fills SIMD lanes on CPU). The lockstep-across-trees 2.2x is a start.
- Tree reuse; Gumbel top-k / sequential-halving tuning; re-measure scaling.

### 3. Match and publish

- 1,000-game anchor match vs v0 / v1; write-up: design, Elo-vs-sims curve,
  what failed (value head, visit-trained policy), sample games; release UCI
  binary and build/docs.

## Kill gate

After step 0 plus one data/net round (~2 weeks of hobby time), **all three**
must hold:

1. beats v0 (~1820) by **>=55%** in a 200-game 10+0.1 match;
2. **Elo rises with sims**: +>=100 Elo from 800 -> 16k nodes (>=100 games);
3. **middlegame policy top-1 >= 30%** on held-out positions.

If not: park it and publish the negative result (that is interesting too);
stop spending compute. If yes: continue toward v1 (2810).

## Hybrids, and where each search is better (separate track)

No evidence yet that our MCTS is better than alpha-beta anywhere. Before
building a hybrid, run the diagnostic: the Rustduck audit position suites
(639 blunders + 411 controls, the 31 Clover-miss positions) - Rustduck at
fixed nodes vs MCTS at matched time/sims, both moves judged by Stockfish at
2M nodes, sliced by tactical/positional, phase, branching, root visit
entropy, alpha-beta instability. Only if a category shows an MCTS edge:

- MCTS root "second opinion" in Rustduck (short root search when alpha-beta's
  root eval is unstable; re-order or extend time);
- MCTS visit distribution as root/PV move ordering (ordering was ruled out
  on 17 Dec; expect ~0 - at most one cheap bench-identical-off test);
- uncertainty-driven time allocation;
- policy distillation into Rustduck's ordering (same weak-policy problem);
- ship MCTS as an optional search mode in the same core/NNUE (`Search=MCTS`).

Never call MCTS inside an alpha-beta leaf: 800 sims ~ 8 ms vs ~1 µs/node.
Alpha-beta wins on tactics/forcing, sample efficiency and raw nodes; MCTS
could win on averaging over many leaves (eval-noise robustness), selective
effort across similar moves, an explicit distribution/uncertainty, anytime
behaviour and thread scaling.

## Pointers

- Re-verify every number against `experiments/gumbel-search/README.md` on the
  branch before acting; they move.
- `chesscore-perft` is not merged to main yet (as of 17 Dec); main does not
  contain `gumbel-search` or `chesscore` code.
- Variants of this plan (more data first, equal-time baseline, a hybrid) are
  open questions for the owner; the kill gate is the one fixed point.
