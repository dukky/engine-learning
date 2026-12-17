# chesscore performance notes (17 Dec 2026)

What we picked up, what was measured, and what is left. Numbers are from the
sources named; the laptop is noisy (about ±5%), so only the CI same-job ratios
are trusted for x86.

## Picked up and verified

| Change | Where | Measured | Status |
|---|---|---|---|
| Castling rights as a mask table | core `make_move`, Rustduck `make_move` | Rustduck bench 148168 nodes and evalhash unchanged; laptop bench NPS 1.53M -> 1.63M (one run, indicative) | merged to Rustduck main (`28fe83a`) |
| Handcrafted accumulator skipped while NNUE attached | core (hce_live) and Rustduck (`493f423`) | core NNUE make+unmake 15.4 -> 13.5 ns (laptop, Kiwipete). Rustduck interleaved bench NPS -2.0% (noise ±5%), estimate 0.1-0.2% at most | reverted in Rustduck (`19a3a7a`), kept in core |
| Incremental Zobrist key in make/unmake | core | about 0.4 ns cost; checked against a full recompute at every node of two walks | core only |
| Core split from NNUE | `chesscore` (no eval) and `chesscore-nnue` | core make+unmake 9.1 ns (laptop, Kiwipete, with key); evaluations match the pre-split engine on four positions | core only |
| Bulk perft vs Stockfish 19, same runner | CI `chesscore-perft` | latest run: start 1.01x, Kiwipete 1.25x, pos3 1.30x, pos4 1.37x (earlier runs 0.97-1.35x) | measured; bulk counting is not search |

## What the numbers mean

- In Rustduck, make/unmake is a small share of search time. A 1-2 ns saving per
  move is about 0.1-0.2% NPS. Make work matters for the chess core and the
  experiments, not as an NPS lever for Rustduck.
- Bulk perft is a move-generation microbenchmark. It is not the engine's speed.
- The NNUE accumulator (incremental, SIMD in Rustduck) is the eval-side cost that
  is real; the handcrafted pawn-structure code is scalar.

## Left to work on (in rough order of expected value)

1. **Set-wise pawn move generation** in the core. Pawns are still generated one at
   a time (`trailing_zeros` loops in `movegen.rs`). Scalar bit operations on whole
   pawn sets. Verify by perft counts and bulk/full benches. Same idea applies to
   Rustduck's pawn structure in `eval.rs` (per-file byte masks today).
2. **SIMD move writing.** AVX-512 compress for destination sets (x86, behind a
   runtime check with a scalar fallback). NEON has no compress; a table-driven
   equivalent or staying scalar. Subagent work in progress on branch
   `chesscore-simd` (NEON on the laptop, AVX on CI).
3. **pext attack lookup** on x86 with BMI2 (we use plain magics). Measure against
   the current magic tables on the CI runners.
4. **Make path, lean version.** Remaining cost is spread across square writes, the
   bitboard toggles and the undo record. Cozy-chess reports about 7 ns copy-make
   including its hash on the M3 (subagent report, not measured here); we are
   about 9 ns. Worth a few percent, not a multiple.
5. **Rustduck NPS levers** (larger than make): search body, eval cache, NNUE
   forward pass (apply_delta, head kernels). Needs line-level profiles on x86.
6. **Reference points not yet measured on x86:** cozy-chess and shakmaty on the
   same CI runner. Needed before claiming parity with the best Rust library.

## Measurement rules we are using

- Laptop: min (and median) of 15 rounds, variants interleaved; never a single
  before/after pair.
- CI x86: same job, same runner, interleaved with the reference (Stockfish 19 or
  the baseline build). Runner speed differs between jobs.
- Rustduck speedups: bench node count and both evalhashes must match main, then
  measured NPS (the speedup lane merges only measured gains; see the revert above).
