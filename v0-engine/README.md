# v0-engine

A small, readable chess engine written in Rust with **no external dependencies**.
It is meant to be studied: each file covers one classic chess-engine idea, and
the code favours clarity over cleverness.

It is based on the ideas (and reuses the tuned piece-square tables) of
[`stockfish-challenge`](../../stockfish-challenge) (Rustduck), but strips away
almost all of its complexity. The goal is to keep a useful amount of playing
strength while making every part easy for a programmer who is new to chess
programming to follow.

## Quick start

```bash
cargo build --release
printf 'uci\nisready\nposition startpos\ngo depth 5\nquit\n' | ./target/release/v0-engine
```

Run the tests (perft move-generation checks, hash checks, evaluation checks):

```bash
cargo test
```

Play it in a UCI chess GUI (Cute Chess, Arena, En Croissant, Banksia, ...) by
pointing the GUI at `target/release/v0-engine`.

The crate also builds as a library (`src/lib.rs`), so the `experiments/`
crates can reuse the board, move generation, evaluation and search directly.
`Board::to_fen()` is the inverse of `Board::from_fen()`.

## What to read, in order

| File | What it teaches |
|---|---|
| `src/types.rs` | Squares (`a1 = 0` ... `h8 = 63`), colours, pieces, moves, castling rights |
| `src/board.rs` | Position state, FEN parsing, `make_move`, attack detection, legal moves, perft |
| `src/movegen.rs` | Pseudo-legal move generation for every piece, en passant, castling, promotions |
| `src/zobrist.rs` | Zobrist hashing: a 64-bit fingerprint of a position |
| `src/eval.rs` | Static evaluation: material + piece-square tables, pawn structure, rook files, king shield, mobility |
| `src/psqt.rs` | Tuned middlegame/endgame piece-square tables (reused from Rustduck) |
| `src/tt.rs` | Transposition table: cache of searched positions |
| `src/search.rs` | Iterative deepening, negamax/alpha-beta, quiescence, move ordering, pruning |
| `src/main.rs` | UCI protocol loop and command handling |

### The big ideas in one page

1. **Board representation.** A plain `[Option<Piece>; 64]` array. No bitboards,
   no incremental evaluation accumulators. Squares are numbered so that
   `sq / 8` is the rank and `sq % 8` is the file.
2. **Copy-make.** `Board::make_move` returns a new `Board` instead of mutating
   one and building an `Undo` record. Copying ~100 bytes per node is a little
   slower than make/unmake, but it is dramatically easier to trust.
3. **Move generation.** First generate *pseudo-legal* moves (ignoring whether
   our own king is left in check), then play each one on a copy and discard it
   if our king is attacked. Simple and correct.
4. **Hashing.** Every piece/square, castling right, en passant file and the side
   to move have a random 64-bit Zobrist key. Hashing is updated with a few XORs
   in `make_move`; `compute_hash` recomputes it from scratch and is used as a
   test oracle.
5. **Evaluation.** Piece-square tables (folded with material) are tapered
   between middlegame and endgame values using the amount of material left.
   On top of that: bishop pair, doubled/isolated/passed pawns, rooks on open
   files and the seventh rank, a simple pawn shield, mobility, and basic
   endgame mop-up.
6. **Search.** Negamax alpha-beta with iterative deepening. At depth zero,
   quiescence search keeps looking at captures and promotions so the engine
   does not stop in the middle of a tactical sequence.
7. **Search helpers.** Transposition table, principal variation search, MVV-LVA
   capture ordering, killer moves, history heuristic, null-move pruning,
   reverse futility pruning, late-move reductions and check extensions.
8. **UCI.** The engine reads `position`, `go`, `setoption`, etc. from stdin and
   prints `info` lines and `bestmove` on stdout.

## UCI options and extra commands

Options:

- `Hash` (spin, default 32 MB, 1..1024)
- `Clear Hash` (button)

Besides standard UCI commands, these are handy while learning:

```text
position startpos
d                     # print the board
eval                  # static evaluation from the side to move
perft 4               # count leaf nodes at depth 4
divide 3              # perft split by root move
```

## What was kept from the base engine

- Tuned middlegame/endgame piece-square tables (`src/psqt.rs`)
- Several evaluation weights and ideas from Rustduck's handcrafted evaluation
  (bishop pair, pawn structure, passed pawns, rook files, king shield, mop-up)
- The core search feature set: alpha-beta, iterative deepening, transposition
  table, quiescence, PVS, LMR, null-move pruning, killers, history
- Basic UCI behaviour

## What was removed to make it easy to learn

- NNUE neural-network evaluation and all SIMD kernels
- Bitboard board representation and incremental evaluation accumulators
- Make/unmake with undo records (replaced by copy-make)
- Syzygy tablebases
- Opening book and book styles
- Multi-threading / Lazy SMP
- Evaluation cache, correction history, continuation history, SEE, ProbCut,
  singular extensions, aspiration windows, cycle detection
- Datagen, tuning tools, SPSA tunables, NNUE trainers
- Benchmark/freeze/CI scripts and engine-specific workflow tooling

## Rough strength

Roughly **1820 Elo** (95% CI 1770–1864) from 400 games at 50 ms per move
against real CCRL-rated engines: 288 games vs Stash 14 (CCRL 2059, scored
20.1%), 48 vs Stash 15.3 (2173, 14.6%), 16 vs Rusty Rival 1.0.23 (2218, 0%),
16 vs Stash 17.0 (2297, 15.6%), 16 vs Tantabus 1.0.2 (2331, 0%), and 16 vs
Reckless 0.2.0 (2352, 0%). The rating comes from fitting a logistic model to
those results, with a bootstrap confidence interval.

The anchors are CCRL Blitz ratings, but these games were played at 50 ms per
move without time-control normalisation, so this is an estimate of strength
on a CCRL-like scale rather than an official CCRL rating. Small matches against
Stockfish's `UCI_LimitStrength` were not a reliable absolute scale (that scale
is not linear and the samples were noisy).

## How the stages compare

| Engine | Main change | Anchored Elo (50 ms/move) | Gain vs previous stage |
|---|---|---:|---:|
| v0 | array board, handcrafted eval | ~1820 (95% CI 1770–1864) | — |
| v1 | bitboards + NNUE, same search | ~2811 (95% CI 2766–2858) | +~990 (95% CI +931 to +1057) |
| v2 | magic bitboards + SIMD NNUE, same search and net scores | ~2970 (95% CI 2927–3019) | +~158 (95% CI +97 to +220) |

The anchored estimates come from local 50 ms/move games against CCRL Blitz-rated
anchors: 400 games for v0 and 192 games each for v1 and v2. The difference
intervals are approximate bootstrap 95% CIs from those game results, with anchor
ratings held fixed.

The v0 → v1 jump is roughly +990 Elo and is mainly the NNUE evaluation; v1
actually searches fewer nodes per second than v0 because the scalar network
costs time at every leaf. The v1 → v2 jump is the value of optimization at a
fixed time control: magic bitboards and SIMD let the same search and the same
network scores search more nodes.

On Linux x86-64, GitHub Actions' `ubuntu-latest` runner selected the
`avx512vnni` kernel. A direct 64-game v2-vs-v1 match there at 50 ms/move scored
85.9% for v2 (47 wins, 16 draws, 1 loss), about **+314 Elo** (95% CI +240 to
+422). That is a larger speed payoff than the Apple Silicon anchored estimate
above; it is one 64-game CI sample, not a new absolute rating.

For context, full Rustduck 1.0 reports **3690** (95% interval 3676–3704) at
120+1 against 11 anchors. That is roughly **720 Elo** above v2, but the time
control, anchor pool and setup differ, so it is the size of the remaining gap
rather than a clean measurement of Rustduck's extra search features alone.

## Ideas for v1

- Static exchange evaluation (SEE) to prune losing captures and improve ordering
- Better king safety (attackers near the king, open files)
- More pawn-structure terms (connected, backward, candidate passers)
- Aspiration windows around the previous iteration's score
- More thorough repetition / fifty-move handling in the transposition table
- Optional small opening book or probe for analysis tools
- A simple fixed-position benchmark command

## License

Apache License 2.0 (see `LICENSE`). Piece-square tables and evaluation ideas
come from Rustduck (`stockfish-challenge`), which is also Apache-2.0.
