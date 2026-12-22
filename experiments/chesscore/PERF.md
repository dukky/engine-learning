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
