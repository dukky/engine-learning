# chesscore

The shared chess core for our engines and search experiments: board,
hyper-optimised move generation, NNUE and handcrafted evaluation, and the
transposition table. No search and no UCI loop live here; engines and
experiments are built on top of it.

Origin: the board, movegen, NNUE, eval and TT code of Rustduck at
`33ebdaa`, moved into a library crate (`src/lib.rs` is the old `main.rs` board half).
Rustduck's search, UCI and tuning code are not included.

Public surface: `position::Position` (immutable: `startpos`, `from_fen`,
`legal_moves`, `play`, `evaluate` side-to-move, `insufficient_material`,
`pieces`, `uci`, `parse_uci`). Tests: perft 3 from the start (8902) and
kiwipete depth 2 (2039), insufficient-material cases, and the inherited
Rustduck unit tests.

Setup: the NNUE net is not in git. Copy it before building:
`cp ../../stockfish-challenge/net/nnue.bin net/nnue.bin` (`net/nnue.bin`
is gitignored; it is embedded at compile time).
