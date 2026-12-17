# experiments

Research experiments built on `v0-engine`. Nothing here is part of the v0
engine's UCI build; the engine crate is reused as a library.

| directory | what |
|---|---|
| [`gumbel-mcts/`](gumbel-mcts/README.md) | Rust crate: Gumbel AlphaZero / Full Gumbel MuZero tree search (Danihelka et al. 2021, as in `mctx`), pluggable evaluator, policy-net inference |
| [`mtdf-engine/`](mtdf-engine/README.md) | UCI engine using MTD(f) / null-window probes over v0's board, eval and TT (Plaat et al. 1995) |
| [`policy-net/`](policy-net/README.md) | Python + Rust foundations for the tiny 768→256→(64+64) factorised policy net: label shards, label generator (any UCI engine), PyTorch + numpy trainers, int8 `.rdpol` export, Rust parity test |

## Status

- `experiments/gumbel-mcts`: builds and passes 8 unit tests; finds mate in one
  (Ra8#) and plays legal self-play plies. Handcrafted-eval (uniform policy)
  search runs at roughly 90–180k simulations/s single core; with the smoke
  policy net ~9k sims/s (pure scalar inference for now).
- `experiments/mtdf-engine`: builds and passes 3 unit tests (legal startpos
  move, mate in one `Ra8#`, MTD score matches a full-window search on the mate
  position); plays UCI moves with depth/movetime limits.
- `experiments/policy-net`: end-to-end smoke pipeline verified on the gateway:
  696 random-playout positions labelled by `v0-engine go nodes 250`, trained
  with `train_numpy.py` (val top-1 ~20–25%, i.e. weak labels/overfit — pipeline
  check only), exported to `.rdpol` (232,468 bytes), Rust vs Python logits agree
  to 1.7e-6 on two positions, and `gumbel-mcts --net` loads and uses the net.
- Real training is meant for the desktop (1080 Ti, Rustduck datagen text + the
  real position pool); the gateway has no torch/GPU.

## Quick run

```bash
# Gumbel MCTS with the handcrafted evaluator
cd experiments/gumbel-mcts
cargo test
cargo run --release -- --fen "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1" --sims 64
cargo run --release -- --selfplay 12 --sims 64

# Policy-net smoke pipeline (see policy-net/README.md for the full commands)
cd ../policy-net
python -m venv .venv && ./.venv/bin/pip install -r requirements.txt
./.venv/bin/python tests/test_pipeline.py
./.venv/bin/python tools/sample_positions.py --games 700 --out out/smoke_pos.txt
./.venv/bin/python gen_labels.py --engine ../../v0-engine/target/release/v0-engine \
    --nodes 250 --input out/smoke_pos.txt --out out/smoke.rdpol --workers 2
./.venv/bin/python train_numpy.py --data out/smoke.rdpol --out out/smoke-policy.rdpol --epochs 8
./.venv/bin/python tests/rust_parity.py --net out/smoke-policy.rdpol \
    --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
```

## Design notes / current limits

- Value function is still `v0-engine`'s handcrafted static evaluation
  (`tanh(cp / 400)`); there is no learned value head yet.
- Repetition inside the search tree is not tracked (only checkmate/stalemate,
  50-move clock and insufficient material terminate a node).
- The policy head is factorised (`from` logit + `to` logit); it does not pick
  a promotion piece (promotion variants share the from/to score).
- Single-threaded, no tree reuse between moves.
