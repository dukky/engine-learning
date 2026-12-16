# engine-learning

A collection of simplified chess engines built for learning, starting from the
ideas in `../stockfish-challenge`.

- [`v0-engine/`](v0-engine/README.md) — a small, readable UCI chess engine in
  Rust with no dependencies: array board, clear move generation, handcrafted
  evaluation, alpha-beta search and transposition table.
- [`experiments/`](experiments/README.md) — research experiments built on the
  engine: Gumbel AlphaZero/MuZero tree search (`gumbel-mcts/`) and a tiny
  policy-net pipeline with label generation, trainers and Rust inference
  (`policy-net/`).
