# v2-engine

A small, readable chess engine written in Rust with **no external
dependencies**. It is the performance-focused step after
[`v1-engine`](../v1-engine/README.md): the same search, board logic and NNUE
network, with **magic bitboards** and **SIMD NNUE inference**.

The points of v2 are speed and portability, not new search features:

- one source tree compiles for arm64 (NEON) and x86-64
- x86-64 selects AVX-512/VNNI, AVX2 or scalar as the CPU allows
- the NNUE weight layout uses the main engine's head input permutation
- evaluation is bit-for-bit identical to v1 on the embedded net

## Quick start

```bash
cargo build --release
printf 'uci\nisready\nposition startpos\ngo depth 8\nquit\n' | ./target/release/v2-engine
```

Run the tests (perft, magic-slider checks, Zobrist hashing, NNUE load/feature
tests, SIMD-vs-scalar kernel checks, incremental accumulator checks over
scripted and random games):

```bash
cargo test --release
```

Show which NNUE kernel set the current CPU selected:

```bash
printf 'simd\nquit\n' | ./target/release/v2-engine
# neon+dotprod on Apple Silicon, avx2/avxvnni/avx512vnni on x86-64, or scalar
```

Play it in a UCI chess GUI (Cute Chess, Arena, En Croissant, Banksia, ...) by
pointing the GUI at `target/release/v2-engine`.

## What to read, in order

| File | What it teaches |
|---|---|
| `src/types.rs` | Squares (`a1 = 0` ... `h8 = 63`), colours, pieces, moves, castling rights |
| `src/bitboard.rs` | Bitboards, precomputed attack tables, and compile-time magic bitboards for sliders |
| `src/board.rs` | `BoardCore` (bitboards + state + hash) and `Board` (core + NNUE accumulators), FEN, `make_move`, legal moves, perft |
| `src/movegen.rs` | Bitboard pseudo-legal move generation: pawns, pieces, castling, promotions |
| `src/zobrist.rs` | Zobrist hashing: a 64-bit fingerprint of a position |
| `src/nnue.rs` | NNUE features, incremental accumulators, runtime SIMD dispatch, sparse head |
| `src/eval.rs` | Thin wrapper around NNUE evaluation, with the centipawn scale factor |
| `src/tt.rs` | Transposition table: cache of searched positions |
| `src/search.rs` | Iterative deepening, negamax/alpha-beta, quiescence, move ordering, pruning |
| `src/main.rs` | UCI protocol loop and command handling |

### The big ideas in one page

1. **Bitboards.** A position stores one 64-bit integer per colour and piece
   kind (`bb[colour][kind]`), plus occupancy bitboards. Moves are generated
   with bit operations and precomputed attack tables instead of scanning a
   64-square array.
2. **Magic bitboards.** Knight, king and pawn attacks are tiny lookup tables.
   Rook and bishop attacks use a relevant-occupancy mask, a magic multiply and
   a shift to index a precomputed table of exact attacks. The tables are built
   at compile time, so there is no runtime setup or lazy check.
3. **Copy-make with two layouts.** `BoardCore` is the complete position
   without the network state and is cheap to copy. `Board` adds the two NNUE
   accumulators. Move generation and legality checks can use `BoardCore`
   directly; `Board` keeps the network evaluator up to date incrementally.
4. **NNUE features.** For each side's perspective, every piece on the board
   contributes one "feature" (a piece kind, piece square and the king's
   bucket/square). Each feature maps to a row of 1536 small integer weights.
   Adding or removing a piece adds or subtracts its row from the accumulator.
5. **Incremental updates with SIMD.** `Board::make_move` updates both
   accumulators by adding/removing only the pieces that moved, were captured,
   or changed kind (promotions/castling/en passant). Those row updates are
   vectorised with NEON, AVX2 or AVX-512. If a king moves to a different king
   bucket, that perspective is rebuilt from scratch with `refresh_perspective`.
   Tests compare the incremental result against a full rebuild after every
   move.
6. **The network head.** After the piece features, the two accumulators are
   clipped/activated and passed through a small 32 -> 32 -> 1 head. The linear
   SCReLU dot product and pairwise head input use SIMD; the sparse 32-neuron
   first layer skips zero chunks and uses NEON DotProd, AVX2, AVX-VNNI or
   AVX-512-VNNI.
7. **Head permutation.** The 768 pairwise inputs are reordered, and the first
   head layer's columns are reordered the same way. The dot products do not
   change, but inputs that tend to be active together land in the same 4-byte
   chunk, so the sparse first layer skips more work.
8. **Runtime dispatch.** On x86-64 the same binary chooses AVX-512/VNNI,
   AVX2 or scalar by CPU feature detection; on aarch64 NEON is always present
   and DotProd is detected for the head. Every SIMD path has a scalar
   reference, and tests compare them.
9. **Search.** The search layer is unchanged from v1: iterative deepening
   alpha-beta, quiescence, transposition table, PVS, LMR, null-move pruning,
   killers and history. The only difference at the leaves is how fast the same
   NNUE evaluation is computed.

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
simd                  # print the selected SIMD kernel set
perft 4               # count leaf nodes at depth 4
divide 3              # perft split by root move
```

## What was kept from v1

- The NNUE network architecture and trained weights (`net/nnue.bin`)
- The v0/v1 search feature set: alpha-beta, iterative deepening, transposition
  table, quiescence, PVS, LMR, null-move pruning, killers, history
- Basic UCI behaviour, `Hash` option and helpful debug commands
- Exact integer NNUE arithmetic and the same `NNUE_EVAL_DIV` scaling

## What is new compared with v1

- Magic bitboards for rook, bishop and queen attacks (replacing ray walks)
- SIMD accumulator updates and refreshes (NEON, AVX2, AVX-512)
- SIMD SCReLU output dot product and pairwise head inputs
- Sparse SIMD head first layer (NEON DotProd, AVX2, AVX-VNNI, AVX-512-VNNI)
- Runtime CPU dispatch on x86-64 with a portable scalar fallback
- Main-engine head input permutation (`ORDER`) for better chunk sparsity
- SIMD-vs-scalar parity tests and a `simd` diagnostic command
- CI matrix covering Linux x86-64, Intel macOS and Apple Silicon

## What is still kept simple

- No make/unmake undo records; the engine still uses copy-make
- No lazy NNUE accumulator updates or finny tables; updates are eager
- No multi-threading / Lazy SMP, Syzygy tablebases, opening book or search
  features beyond v1
- No trainer or tuning code; the net is embedded as a static asset

## Correctness and speed

The tests cover:

- perft on startpos, Kiwipete and positions 3–5
- exhaustive magic-slider checks over relevant occupancies, plus random
  positions against a simple ray walker
- NNUE feature/king-bucket layout
- SIMD kernels (accumulator update, SCReLU dot, pairwise inputs, sparse head)
  against scalar references
- incremental accumulator updates against full refreshes over scripted and
  random games
- the head `ORDER` permutation against the raw layout

The full static evaluation was also compared with v1 on 400 random positions
from the development games: **0 mismatches**.

On the Apple Silicon development machine, median search speed over three
1.5-second runs from the starting position improved from about **306k NPS**
(v1) to about **759k NPS** (v2), roughly **2.5x**. The search code and feature
set are unchanged, but at a fixed time control the faster evaluator lets v2
search more nodes and therefore play stronger.

On x86-64, the GitHub Actions `ubuntu-latest` runner (same method: median of
three 1.5-second runs from the starting position, via `tools/nps_bench.py`,
job `nps` in `.github/workflows/v2.yml`) gave **136k NPS** for v1 and
**457k NPS** for v2, a **3.36x** speedup. The x86 speedup is larger than the
Apple Silicon one. The x86 runner's selected kernel set is not captured in the
job's log, but the `games` job on the same runner image selected
`avx512vnni`.

## Rough strength

Against the same six CCRL-rated anchors and opening book as v1, at 50 ms per
move (32 games per anchor, 192 games total), v2 scored **65.6%**:

| Anchor | Rating | v2 W/D/L | Score |
|---|---:|---:|---:|
| Velvet 1.1.0 | 2654 | 24/6/2 | 84.4% |
| Stash 21.0 | 2714 | 27/4/1 | 90.6% |
| Velvet 1.2.0 | 2765 | 18/10/4 | 71.9% |
| Reckless 0.4.0 | 2932 | 9/13/10 | 48.4% |
| Inanis 1.4.0 | 2956 | 17/5/10 | 60.9% |
| Viridithas 4.0.0 | 3024 | 6/12/14 | 37.5% |

A logistic fit gives roughly **2970 Elo** (bootstrap 95% CI **2927–3019**),
about **+158 Elo** over v1's 2811 in local runs (95% CI for the difference
+97 to +220). That local comparison is superseded by the matched CI result below:
v2 2954 vs v1 2705 on the same runner, about **+249 Elo**. Inanis
returned the illegal move `h1h1` in 5 of its 32 games; those games were scored
as losses for Inanis. As with v1, anchor ratings are CCRL Blitz ratings and
these games were played at 50 ms per move without time-control normalisation,
so this is a CCRL-like estimate rather than an official rating.

Re-run in CI on `ubuntu-latest` with the AVX-512/VNNI kernel (`avx512vnni`), the
same six anchors at a fixed 50 ms per move (32 games each, 192 games total,
`.github/workflows/anchored-elo.yml`, `tools/fit_anchored_elo.py`): v2 scored
**2954 Elo** (95% CI 2900–3009). This agrees with the local estimate above. The
fit uses fixed CCRL Blitz anchor ratings and a binomial Fisher interval, so the
interval is approximate.

## Strength progression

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

Matched CI runs (same runner, same six anchors, 50 ms per move): v1 2705
(2650–2760) and v2 2954 (2900–3009), about +249 Elo. These replace the local
+158 Elo gain in the table above for comparisons between v1 and v2.

On Linux x86-64, GitHub Actions' `ubuntu-latest` runner selected the
`avx512vnni` kernel. A direct 64-game v2-vs-v1 match there at 50 ms/move scored
85.9% for v2 (47 wins, 16 draws, 1 loss), about **+314 Elo** (95% CI +240 to
+422). That gap is larger than the anchored estimate
above; it is one 64-game CI sample, not a new absolute rating.

For context, full Rustduck 1.0 reports **3690** (95% interval 3676–3704) at
120+1 against 11 anchors. That is roughly **720 Elo** above v2, but the time
control, anchor pool and setup differ, so it is the size of the remaining gap
rather than a clean measurement of Rustduck's extra search features alone.

## License

Apache License 2.0 (see `LICENSE`). The NNUE network and architecture come
from Rustduck (`stockfish-challenge`), which is also Apache-2.0.
