# chesscore performance

## 22 December 2026: the core rebuilt for MCTS

Measured on the desktop (Ryzen 5 9600X, one pinned core, other jobs on the
machine) on real searches: 25 searches of 20,000 simulations in five games, the
tree reused from move to move, nets p1 + v1, `MCTS_QMODE=1 MCTS_ROOTPUCT=1`.
User cycles per evaluated leaf, start-up subtracted, runs interleaved with a
second copy of the baseline as the control, 95% intervals. Output (moves,
scores, leaf counts) was identical in every comparison.

| Step | Cycles per leaf | Control |
|---|---|---|
| Rustduck's December movegen work ported to the old board | -1.8% [-4.7, +1.1] | +0.6% [-2.2, +3.6] |
| Rebuilt board, callers unchanged | -9.1% [-16.0, -1.7] | +1.9% [-5.2, +9.5] |
| plus moves only for nodes that get a policy, capture search on the stack | -21.3% [-25.5, -16.9] | as above |
| the last step again, after the nets became faster (41a4b17, 29570c7) | -14.4% [-16.7, -12.0] | +0.4% [-2.9, +3.7] |
| the same on AVX2 (x86-64-v3 build, with ray attacks) | -12.8% [-15.9, -9.6] | -0.9% [-5.5, +4.0] |

- About 47% of the leaves are never visited again: their moves were generated
  for nothing, into a 512-byte allocation each.
- The core and the capture search took about 17% of all cycles before (movegen
  6, threat states 4, SEE 3, making moves 2, the rest 2) and take about 13%
  now, of a smaller total. That is the most that further work here can win.
- Slider attacks by ray arithmetic against a PEXT table: -2.1% [-4.4, +0.3],
  not a measured gain; kept because it removes 860 KB of tables.
- Vector writers for pawn moves only instead of all pieces: no difference.

Tried in December and still true: bulk perft speed says little about the
engine, and Rustduck itself gains almost nothing from faster make/unmake.
