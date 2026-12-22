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
| the same, AVX-512 really off (timed again, below) | AVX2 | -8.3% [-9.5, -7.1] | -0.4% [-1.5, +0.7] |

The larger input table of an 18-state policy net (28 MB instead of 9): net p1b
with its 6 threat states copied onto the 18, same searches, against p1b itself:
-2.2% [-5.2, +1.0] on AVX-512 (control -4.3% [-6.6, -1.9]: only a cost above
about 5% is ruled out), +1.4% [+0.3, +2.5] on AVX2 (control -0.4% [-1.5, +0.7]).

**The AVX2 figures, timed again in the evening.** A review found that the first
ones were not AVX2: a build for AVX2 does not switch AVX-512 off, because the
nets, the NNUE and the C library's memcpy choose their code at run time. Now all
of them are switched off (`MCTS_SIMD=avx2 RUSTDUCK_NO_AVX512=1 RUSTDUCK_NO_VNNI=1
RUSTDUCK_NO_NNZ_COMPRESS=1` and `GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX512F,..`)
and the processor's counter of 512-bit operations confirms it: 3 per leaf,
against about 5,300 with AVX-512. Without the C library's switch it is still 200 to 290.
Four blocks of 40 interleaved rounds (`gumbel-search/match/ab_cycles.py`), a
copy of the baseline as the control in each; the withdrawn figure was -11.0%.
The merged engine (6897e05) against dea5ae4: -8.7% [-9.9, -7.5]. The same
engine with AVX-512 against without: -16.2% [-18.0, -14.4] cycles per leaf, so
a runner with AVX-512 searches about 1.19 times as fast as the same one without.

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
