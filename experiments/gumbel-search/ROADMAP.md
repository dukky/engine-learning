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

## Staged roadmap to 3400+ on one CPU (21 Dec 2026)

Measured so far (CI, 200 games each at 10+0.1, branch `mcts-bootstrap-t80`): the T80-trained
512/256 net with PUCT, mixed value (net + NNUE after a material capture search), endgame
conversion and int8 SIMD beats v0 (~1820) at 0.802 (+244) and scores 0.343-0.362 vs v1
(~2705 CI-matched, ~2810 anchors), i.e. roughly **2600 on v1's scale**; on v0's scale the same engine is ~2060 (v0 and v1 were
rated at 50 ms/move and are not transitive at 10+0.1), so only a CI ladder against
CCRL-rated anchors would pin it. Everything below that is not marked "measured" is an estimate.

**Where the Elo came from (measured):** conversion search for won endgames (draws -> wins,
the single largest step), PUCT root (0.74 -> 0.90 node-matched), net quality from more data
(r1 24M -> r3 54M positions: +40 vs v1), check-move prior (+38, noisy), speed (int8 layers,
+30-40 combined). Not helping: Gumbel interior at our sim counts, a time-management
extension, a heavier net weight in the value (0.7: -100).

**Stage 1: current (~2600) -> ~3000.** Mostly the policy, which is the search's move ordering
and pruning in one.
- Separate the nets. A *policy net* runs once per expanded node (~1 in 1 sims; it can be
  large: 5-10x the r3 trunk still costs only ~20-40 us per expansion); a *value net* runs at
  every leaf and must stay NNUE-cheap (incrementally updated accumulator, ~1 us). Today one
  512/256 trunk serves both and the NNUE value is half the leaf cost.
- Data: r3 used 54M positions (6 partial + 18 July 2024 hours, ~17 GB in our 320-byte
  record). The policy gains per doubling so far: +1.6 points middlegame top-1 for 2.2x data
  (measured, r1 -> r3) and +1.4 points for 2x width (r4). Estimate: 300-500M positions for a
  large policy net, i.e. 100-160 GB at 320 B; a packed format (move list as 1-byte indices into
  the legal-move list, probabilities as u8, board as 24-byte bitboard+piece codes) is ~100 B,
  so 30-50 GB. Training at GPU scale (1080 Ti estimate ~2-3x Metal) is hours per net.
- Games: few. Net screening is offline (held-out top-1, value logloss; confirm on a second
  unused hour); one 200-game CI match per accepted net.

**Stage 2: ~3000 -> ~3300.** The value and the tree.
- A value net trained on what the tree actually evaluates: positions sampled from our own
  search's leaves, labelled by game result and by the root value after a deeper search.
  This is our own visit data becoming training data (self-play with search, Lc0-style in
  principle; published idea, our implementation). Needs our engine to generate tens of
  millions of positions: CI runners or idle machines, many hours, no matches.
- Tree: transpositions (shared nodes for repeated positions), smarter time use on unstable
  roots (one try failed; needs a better criterion), and tactical safety at leaves (the
  capture search now; checks next).
- Games: moderate: each search change needs its own 200-400 game CI test; value nets are
  screened offline first.

**Stage 3: ~3300 -> 3400+.** Iterated self-improvement and speed.
- Repeat: play with the current best search, train policy on visit distributions and value
  on outcomes, gate, repeat. Each loop needs millions of self-play positions (compute-heavy,
  CPU-only possible but slow; the 1080 Ti for training) and one gate match.
- Inference speed: AVX-512 VNNI kernels on x86, batching leaf evaluations across a few
  parallel descents (virtual loss) to amortise the policy net, multi-threaded search.
- Games: many: each loop's gate, plus tuning of search constants, which only games can do.

What is a guess here: the stage boundaries, the data volumes per stage and the speed-up from
the 1080 Ti. What is measured: the current scores, the data-vs-top-1 and size-vs-top-1
points, and the inference costs.
