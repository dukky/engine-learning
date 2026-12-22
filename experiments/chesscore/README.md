# chesscore

The chess core under the MCTS engine and the experiments: position, legal
moves, making moves, Zobrist key, exchange evaluation, threat states, FEN and
UCI move text. No evaluation and no search (`../chesscore-nnue` attaches the
NNUE).

**Origin.** Our own code. It was split off from our engine Rustduck on 17
December 2026 (board, move generator, keys), and the board was rebuilt for tree
search on 22 December. Nothing comes from another engine or library.

**Design.** A tree keeps one position per node, copies it to make a child, and
needs the list of legal moves only once per node that gets a policy. So:

- A `Position` is 80 bytes of bitboards and `Copy`: six piece kinds, two
  colours, the key and the state. There is no square array (`piece_on` reads
  the bitboards), and undoing a move is putting the old copy back.
- `has_legal_move` answers "mate or stalemate?" for a new leaf without making
  the list. `legal_list` and `capture_list` write the moves on the stack.
- The order of the generated moves is part of the contract: equal priors, equal
  captures and the root noise fall back on it.
- With AVX-512, a whole side's slider attacks are filled in one register
  (`fill.rs`; king danger, threat states), and the net's input codes come from
  bit planes (`piece_codes`). Every vector path has a scalar twin and a test that
  compares them. The choice is made at compile time: build with
  `-C target-cpu=native`.

**Checks.**

```bash
cargo test --release
cargo run --release --bin perft_bench deep      # standard suite, 762 million leaves
cargo run --release --bin crosscheck 700 1 > a  # everything the core says about random games:
                                                # diff it against another version of the core
cargo run --release --bin crosscheck 400 77 | python3 crosscheck.py path/to/rustduck
```

Measurements: `PERF.md`.
