# gumbel-mcts

A Rust experiment implementing **Gumbel AlphaZero / Full Gumbel MuZero** tree
search on top of `v0-engine` (board, legal moves, handcrafted eval), following
"Policy improvement by planning with Gumbel" (Danihelka, Guez, Schrittwieser,
Silver, ICLR 2022) and its reference implementation `mctx`
(`gumbel_muzero_policy` / `qtransform_completed_by_mix_value` /
`seq_halving.get_sequence_of_considered_visits`).

## What the search does

- **Root — Sequential Halving with Gumbel.**
  Sample Gumbel(0,1) noise `g(a)` once per legal action (`--gumbel-scale`
  multiplies it; 0 = no noise). The simulation schedule partitions the budget
  into phases; each phase visits a set of `m` considered actions (initially the
  top `m ≤ 16` by `g + logit`, then halving `max(2, k/2)` after each phase)
  equally often in rounds. In each round the action chosen is

      argmax_{N(a) == considered_visit}  g(a) + logit(a) + sigma(qhat(a))

- **Interior nodes — deterministic regularised-policy selection** (Eq. 14 of
  the paper, "Full Gumbel MuZero"):

      argmax_a  softmax(logit + sigma(qhat))(a) - N(a) / (1 + sum_b N(b))

  `--puct-interior` switches this to plain PUCT as an ablation.

- **`sigma(qhat)`** (`qtransform_completed_by_mix_value`):
  unvisited actions are completed with the mixed value estimator
  (`v_mix = (raw_value + sumN * weighted_q) / (sumN + 1)`), values are rescaled
  to [0, 1], then scaled by `(maxvisit_init + max_visit) * value_scale`
  (defaults 50.0 and 0.1, as in mctx).

- **Played action** (mctx's `score_considered(considered_visit = max visit)`):
  best by `g + logit + sigma(qhat)` among the most-visited actions. The report
  also prints the argmax of the improved policy `softmax(logit + sigma(qhat))`.

Search hyperparameters in `Config`: `simulations=128`, `max_considered=16`,
`maxvisit_init=50`, `value_scale=0.1`, `use_mixed_value=true`,
`rescale_values=true`, `gumbel_scale=1.0`.

## Evaluators

`Evaluator::evaluate(board, legal_moves) -> EvalOut { logits, value }`:
`logits` = one policy logit per legal move (before softmax), `value` in
`[-1, 1]` from the side to move's point of view.

- `HandcraftedEvaluator`: uniform logits (all 0) and
  `value = tanh(cp / 400)` from v0-engine's static eval.
- `NetEvaluator` (in `policy.rs`): logits from a `.rdpol` tiny policy net
  (`from_logit[from] + to_logit[to]`), value still handcrafted. Inference is
  pure scalar `i8`/`f32` for now (no SIMD/incremental accumulation).

## Usage

```bash
cargo test                      # 8 tests (sequence, mate-in-1, signs, determinism, ...)
cargo run --release -- --fen "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1" --sims 64
cargo run --release -- --moves "e2e4 e7e5" --sims 256 --top 8
cargo run --release -- --selfplay 12 --sims 64
cargo run --release -- --net ../policy-net/out/smoke-policy.rdpol --sims 256
cargo run --release --bin gumbel_uci -- --sims 128   # UCI on stdin/stdout
```

`gumbel_uci` is a minimal UCI wrapper for fastchess (`Sims`,
`MaxConsidered`, `GumbelScale`, `ValueScaleCp`, `PolicyNet` options; fixed
sims per move, ignores the clock).

Options: `--sims`, `--m`, `--gumbel-scale`, `--seed`, `--net`, `--value-scale`,
`--selfplay`, `--top`, `--puct-interior`, `--cpuct`.

A run prints evaluator/config, time/nodes/speed, root value, the chosen move,
and the top root edges (`visits`, `visit%`, `q`, `prior`, `improved`).

## Observed on the gateway (single core)

- Mate in one (`6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1`, 64 sims, handcrafted
  eval): finds `a1a8` (`q = +1.000`, improved weight 0.924); with `--m 64` both
  the visit-count and improved-policy choices are `a1a8`.
- Startpos, 256 sims: ~2.7 ms (≈94k sims/s) with the handcrafted evaluator,
  ~30 ms (≈8.5k sims/s) with the smoke policy net.
- Self-play at 64 sims: ~0.2–0.5 ms/move handcrafted, ~4–10 ms/move with the
  smoke net; legal games.
- `considered_visit_sequence(16, 64)` checked against the paper/mctx schedule:
  phase 0 = 16 sims at considered_visit 0 (Gumbel-top-16 sampling without
  replacement), phase 1 = 8 actions × 2 rounds, etc.

Note: with a uniform prior and only a static value, the search's move quality
is weak by design (it is a Gumbel MCTS harness, not a strong engine).

## Rough strength (16 Dec 2026)

A tiny ladder (16 games per anchor per budget, `ladder/`) against the weak
CCRL Blitz 1CPU anchors from the eval-only session — Pasteque 0.0.0 (350),
Monchester 1.0 (565), Algae 1.1 (743), Megalodon 1.1.0 (935), Quokka 2.1
(1277), fixed sims per move, handcrafted value + uniform policy, no net:
logistic MLE gives **~230 / 280 / 320 Elo at 64 / 256 / 1024 sims** (95% CI
about +-110-130 over 75-76 clean games per budget, excluding the doubtful
Minnow anchor; ~350-440 if included). The bottom anchors are mutually
inconsistent (75% vs Pasteque 350, but 0/16 vs Monchester/Algae/Quokka); treat
it as a band. 16x sims bought only ~+90 Elo, and 1024 sims is only ~30 ms/move
against the anchors' ~200 ms/move at 2+0.1, so this is not equal time.
See `ladder/README.md` for the table and method.

## Files

- `src/mcts.rs` — tree, root/interior selection, qtransform, `Config`, tests.
- `src/policy.rs` — `.rdpol` loader + factorised policy forward pass,
  `features()`.
- `src/main.rs` — CLI demo (`--fen`, `--moves`, `--selfplay`, `--net`).
- `src/bin/policy_check.rs` — prints logits for parity tests
  (`tests/rust_parity.py` in `../policy-net`).
- `src/bin/gumbel_uci.rs` — minimal UCI wrapper for match ladders.
- `ladder/` — fastchess driver, analysis script and the strength table.

## Limits / next steps

- No learned value head yet; value is the handcrafted eval.
- No repetition detection inside the tree (terminal: no legal moves, 50-move
  clock ≥ 100, insufficient material). Transpositions are not merged; no tree
  reuse between moves.
- Policy inference is scalar; batching/SIMD leaves would be the next speed step.
- Natural next experiments: train the policy net on real Rustduck labels (see
  `../policy-net/README.md`), then evaluate policy-only vs depth-1+qsearch
  (2204 Elo reference) and Gumbel MCTS at fixed sims/move.
