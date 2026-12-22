# chesscore performance

## 22 December 2026: the core rebuilt for MCTS

Measured on the desktop (Ryzen 5 9600X, one pinned core, other jobs on the
machine) on real searches: 25 searches of 20,000 simulations in five games, the
tree reused from move to move, nets p1 + v1, `MCTS_QMODE=1 MCTS_ROOTPUCT=1`.
User cycles per evaluated leaf, start-up subtracted, runs interleaved with a
second copy of the baseline as the control, 95% intervals. Output (moves,
scores, leaf counts) was identical in every comparison.

| Step | Build | Cycles per leaf | Control |
|---|---|---|---|
| Rustduck's December movegen work ported to the old board | AVX-512 | -1.8% [-4.7, +1.1] | +0.6% [-2.2, +3.6] |
| The rebuilt core: board, moves only for nodes that get a policy, capture search on the stack, net inputs from bit planes (against dea5ae4) | AVX-512 | -16.0% [-18.0, -13.9] | +1.2% [-1.2, +3.7] |
| the same | AVX2 | -11.0% [-14.1, -7.7] | +0.9% [-1.9, +3.8] |

The larger input table of an 18-state policy net (28 MB instead of 9) costs
nothing we can measure: net p1b with its 6 threat states copied onto the 18,
same searches, against p1b itself: -2.2% [-5.2, +1.0] on AVX-512 (control -4.3%
[-6.6, -1.9]), +1.0% [-1.8, +3.9] on AVX2 (control -1.3% [-4.6, +2.2]). With
controls that far off, only a cost above about 5% is ruled out.

- About half of the leaves are never visited again: their moves were generated
  for nothing, into a 512-byte allocation each.
- The core and the capture search took about 17% of all cycles before (movegen
  6, threat states 4, SEE 3, making moves 2, the rest 2) and take about 13%
  now, of a smaller total. That is the most that further work here can win.
- Slider attacks by ray arithmetic against a PEXT table: -2.1% [-4.4, +0.3],
  not a measured gain; kept because it removes 860 KB of tables.
- Set-wise pawn moves and the AVX-512 / NEON move writers: no difference in the
  search, so they were removed. They also changed the order of the moves, which
  the Gumbel root's noise and ties between equal moves depend on.

Tried in December and still true: bulk perft speed says little about the
engine, and Rustduck itself gains almost nothing from faster make/unmake.

**Note (22 Dec, independent review):** the AVX2 figures of the mcts-core work are unproven. Building for AVX2 does not switch AVX-512 off (the nets and
the NNUE choose their kernels at run time), and the timing script neither set nor recorded the switches that do (`MCTS_SIMD=avx2`,
`RUSTDUCK_NO_AVX512=1`, `RUSTDUCK_NO_VNNI=1`, `RUSTDUCK_NO_NNZ_COMPRESS=1`). Do not quote them until they are timed again.
