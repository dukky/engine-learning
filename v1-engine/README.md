# v1-engine

A small, readable chess engine written in Rust with **no external
dependencies**. It is the second step in the learning progression after
[`v0-engine`](../v0-engine/README.md): the same clear UCI/search structure,
but with a **bitboard** board representation and a small **NNUE** neural
network evaluator.

The NNUE network (`net/nnue.bin`, 37 MB) is the trained network from
`stockfish-challenge` (Rustduck). The goal is to show how a real NNUE engine
works without the complexity of SIMD kernels, multi-threading or a trainer.

## Quick start

```bash
cargo build --release
printf 'uci\nisready\nposition startpos\ngo depth 8\nquit\n' | ./target/release/v1-engine
```

Run the tests (perft, Zobrist hashing, bitboard attacks, NNUE load/feature
tests, incremental accumulator checks over scripted and random games):

```bash
cargo test --release
```

Play it in a UCI chess GUI (Cute Chess, Arena, En Croissant, Banksia, ...) by
pointing the GUI at `target/release/v1-engine`.

## What to read, in order

| File | What it teaches |
|---|---|
| `src/types.rs` | Squares (`a1 = 0` ... `h8 = 63`), colours, pieces, moves, castling rights |
| `src/bitboard.rs` | 64-bit boards, attack tables for knights/kings/pawns, sliding attacks |
| `src/board.rs` | `BoardCore` (bitboards + state + hash) and `Board` (core + NNUE accumulators), FEN, `make_move`, legal moves, perft |
| `src/movegen.rs` | Bitboard pseudo-legal move generation: pawns, pieces, castling, promotions |
| `src/zobrist.rs` | Zobrist hashing: a 64-bit fingerprint of a position |
| `src/nnue.rs` | NNUE feature encoding, incremental accumulator updates, output head, scalar evaluation |
| `src/eval.rs` | Thin wrapper around NNUE evaluation, with the centipawn scale factor |
| `src/tt.rs` | Transposition table: cache of searched positions |
| `src/search.rs` | Iterative deepening, negamax/alpha-beta, quiescence, move ordering, pruning |
| `src/main.rs` | UCI protocol loop and command handling |

### The big ideas in one page

1. **Bitboards.** A position stores one 64-bit integer per colour and piece
   kind (`bb[colour][kind]`), plus occupancy bitboards. Moves are generated
   with bit operations and precomputed attack tables instead of scanning a
   64-square array.
2. **Attack tables and sliding rays.** Knight, king and pawn attacks are tiny
   lookup tables. Rook and bishop attacks walk along rays until blocked. That
   is fast enough to learn from and easy to verify with perft.
3. **Copy-make with two layouts.** `BoardCore` is the complete position
   without the network state and is cheap to copy. `Board` adds the two NNUE
   accumulators. Move generation and legality checks can use `BoardCore`
   directly; `Board` keeps the network evaluator up to date incrementally.
4. **NNUE features.** For each side's perspective, every piece on the board
   contributes one "feature" (a piece kind, piece square and the king's
   bucket/square). Each feature maps to a row of 1536 small integer weights.
   Adding or removing a piece adds or subtracts its row from the accumulator.
5. **Incremental updates.** `Board::make_move` updates both accumulators by
   adding/removing only the pieces that moved, were captured, or changed kind
   (promotions/castling/en passant). If a king moves to a different king
   bucket, that perspective is rebuilt from scratch with `refresh_perspective`.
   Tests compare the incremental result against a full rebuild after every move.
6. **The network head.** After the piece features, the two accumulators are
   clipped/activated and passed through a small 32 -> 32 -> 1 head. The result
   is a score from the side-to-move's point of view, later divided by 2 to map
   network units to centipawns.
7. **Search.** The search layer is intentionally the same style as v0:
   iterative deepening alpha-beta, quiescence, transposition table, PVS, LMR,
   null-move pruning, killers and history. The main difference at the leaves
   is that `eval::evaluate` calls the NNUE evaluator.
8. **Net file layout.** The file is a flat sequence of little-endian `i16`
   weights. `nnue.rs` reads it directly in the layout produced by the trainer.
   v1 deliberately skips the main engine's extra output-layout permutation and
   uses a scalar (portable) forward pass; this is much easier to read and
   gives the same scores (verified against the trainer's reference forward
   pass on random positions).

## UCI options and extra commands

Options:

- `Hash` (spin, default 32 MB, 1..1024)
- `Clear Hash` (button)

Besides standard UCI commands, these are handy while learning:

```text
position startpos
d                     # print the board and FEN
fen                   # print the current FEN
incheck               # print whether the side to move is in check
eval                  # static NNUE evaluation from the side to move
perft 4               # count leaf nodes at depth 4
divide 3              # perft split by root move
```

## What was kept from the base engine

- The NNUE network architecture and trained weights (`net/nnue.bin`)
- The v0 search feature set: alpha-beta, iterative deepening, transposition
  table, quiescence, PVS, LMR, null-move pruning, killers, history
- Basic UCI behaviour, `Hash` option and helpful debug commands

## What is new compared with v0

- Bitboard position representation and attack lookups
- NNUE evaluation with two incremental accumulators
- Separate `BoardCore` (cheap copy) and `Board` (network state) layouts
- `fen` and `incheck` debug commands

## What is still kept simple

- No SIMD/NEON kernels; NNUE inference is scalar Rust
- No make/unmake undo records; the engine still uses copy-make
- No multi-threading / Lazy SMP, Syzygy tablebases, opening book or history
  heuristics beyond the v0 search
- No trainer or tuning code; the net is embedded as a static asset

## Rough strength

Roughly **2810 Elo** (95% CI 2766–2858) from 192 games at 50 ms per move
against real CCRL-rated engines: 32 games each against Velvet 1.1.0 (CCRL
2654, scored 67.2%), Stash 21.0 (2714, 60.9%), Velvet 1.2.0 (2765, 59.4%),
Reckless 0.4.0 (2932, 29.7%), Inanis 1.4.0 (2956, 35.9%), and Viridithas 4.0.0
(3024, 25.0%). The rating comes from fitting a logistic model to those
results, with a bootstrap confidence interval. Inanis returned an illegal move
in 3 of its 32 games; those games were scored as losses for Inanis.

This is about **990 Elo above v0** (95% CI +931 to +1057). The main limiter is
speed: the scalar NNUE head costs time at every leaf, so v1 searches fewer nodes
per second than v0. The anchor ratings are CCRL Blitz ratings; these games were
played at 50 ms per move without time-control normalisation, so this is an
estimate on a CCRL-like scale rather than an official CCRL rating.

Matched CI run (`.github/workflows/anchored-elo.yml`, `ubuntu-latest`, the same
six anchors and 50 ms per move as v2, 32 games each, 192 games total): v1 scored
**2705 Elo** (95% CI 2650–2760). The same setup gives v2 2954 (2900–3009), so
v2 is about +249 Elo above v1 on that runner. Use the CI figures for the
v1-to-v2 comparison. The local 2810 above was measured on a machine that isn't
recorded, and it is about 100 Elo higher than the CI result. Velvet 1.1.0 and
Stash 21.0 scored 51.6% each in CI, and Inanis scored 26.6% (the local run had
35.9%); the cause of that gap is not known yet.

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
+422). That gap is larger than the anchored estimate
above; it is one 64-game CI sample, not a new absolute rating.

For context, full Rustduck 1.0 reports **3690** (95% interval 3676–3704) at
120+1 against 11 anchors. That is roughly **720 Elo** above v2, but the time
control, anchor pool and setup differ, so it is the size of the remaining gap
rather than a clean measurement of Rustduck's extra search features alone.

## Ideas for v2

- SIMD/NEON (or packed integer) kernels for the NNUE accumulator and head
- Faster sliding attacks (magic bitboards or hyperbola quintessence)
- Tune search parameters for the NNUE evaluation scale
- Static exchange evaluation (SEE) and better move ordering
- Aspiration windows and better time management
- Multi-threading / Lazy SMP

## License

Apache License 2.0 (see `LICENSE`). The NNUE network and architecture come
from Rustduck (`stockfish-challenge`), which is also Apache-2.0.
