# engine-learning

A collection of simplified chess engines built for learning, starting from the
ideas in `../stockfish-challenge`.

- [`v0-engine/`](v0-engine/README.md) — a small, readable UCI chess engine in
  Rust with no dependencies: array board, clear move generation, handcrafted
  evaluation, alpha-beta search and transposition table.
- [`v1-engine/`](v1-engine/README.md) — the next step up: bitboards for fast
  move generation and a small NNUE neural-network evaluator with incremental
  accumulators, while keeping the clear v0-style search and UCI layer.
- [`v2-engine/`](v2-engine/README.md) — performance-focused step over v1:
  magic bitboards and SIMD NNUE inference (NEON, AVX2, AVX-512/VNNI with
  runtime dispatch and scalar fallback), with the same search and net scores.
- [`BENCHMARKS.md`](BENCHMARKS.md) — rough Elo estimates for v0, v1 and v2,
  and the v2-vs-v1 match run on GitHub Actions.
- [`experiments/`](experiments/README.md) — research experiments built on the
  engine: Gumbel AlphaZero/MuZero tree search (`gumbel-mcts/`) and a tiny
  policy-net pipeline with label generation, trainers and Rust inference
  (`policy-net/`).
