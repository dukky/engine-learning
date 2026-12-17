# cousin

Batched Gumbel-MCTS cousin engine. Started as a copy of `v2-engine` (its
source and net are vendored here and may be changed freely; it is not a
library dependency). Board, movegen, NNUE evaluator and UCI loop come from v2;
`mcts.rs` (Gumbel search) and `policy.rs` (policy-net inference, including
`logits_batch`) come from `experiments/gumbel-mcts`, rewired to these types.

Status (17 Dec 2026, laptop M3):
- v2 base: `perft 4` from the start position = 197281 (correct); 27 v2 tests pass.
- Ported MCTS + policy: builds; 36 tests pass (including the batch-vs-scalar bit test).
- Value is now v2's NNUE evaluation (`Board::evaluate`), not v0's handcrafted eval.
  Results from this crate are not comparable with the gumbel-mcts numbers.

Next: lockstep driver (16 trees sharing one `logits_batch` call per step), then
sims/s measurements (NEON here, AVX-512 on the desktop), then the strength gate.
