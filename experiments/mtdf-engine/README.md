# mtdf-engine

A small UCI chess engine that replaces the root alpha-beta loop with
**MTD(f)**: a sequence of **null-window** probes that use transposition-table
bounds to home in on the score (Plaat, Schaeffer, Pijls and de Bruin, 1995).
It is built on [`v0-engine`](../../v0-engine/README.md) as a library and
reuses its board, move generation, evaluation and transposition table. The
idea comes from the anti-PV experiments listed in
`stockfish-challenge/docs/research-2026-12-16-cpu-options.md` (section D,
"MTD(f) driver").

## What it does differently

A normal search runs each iterative-deepening iteration with an open window
`(alpha, beta)` and widens the window when the score falls outside it. MTD(f)
runs null-window searches instead: every probe has window `(beta - 1, beta)`,
so it can only answer "is the score at least `beta`?". A fail-high raises the
lower bound; a fail-low lowers the upper bound. The transposition table makes
each probe cheaper by remembering the bounds earlier probes proved. The loop
stops when the lower and upper bounds meet.

- No aspiration windows and no wide root window: every depth is searched
  through MTD(f) with the previous score (or the static eval for depth 1) as
  the initial guess.
- No PV array in the search. The PV is recovered after each depth by walking
  the transposition table's best moves from the root.
- The root best move is recorded on the fail-high probe that raised the lower
  bound, since a zero-window search does not order moves by exact score.
- Features kept from v0: transposition table, iterative deepening,
  quiescence, MVV-LVA / killers / history ordering, null-move pruning,
  reverse futility pruning, late-move reductions, check extensions and
  repetition / fifty-move / material draws.
- A safety fallback closes the interval with one ordinary search if the probe
  budget is hit without convergence.

## Quick start

```bash
cd experiments/mtdf-engine
cargo test --release
cargo build --release

printf 'uci\nisready\nposition startpos\ngo depth 6\nquit\n' \
  | ./target/release/mtdf-engine
```

Each depth prints the usual `info depth ... score ... nodes ... nps ... time ...
pv ...` line plus `info string mtd probes N` showing how many null-window
probes that depth needed.

Options and commands: `Hash` (default 32 MB), `Clear Hash`, `d`, `eval`,
`perft N`.

## First quick test

40 games against `v0-engine` at 50 ms/move with the same openings, Hash 32,
board, evaluation and transposition table: **16 wins, 12 draws, 12 losses**
(55.0%, about +35 Elo, 95% CI −56..+131). That is within noise on 40 games,
and the gauntlet run did not use a referee, so any stalemate would have been
scored for the opponent. Treat it as a smoke test, not a rating claim.

Startpos probe counts in a depth-6 smoke run were 4, 16, 2, 26, 15 and 12
probes for depths 1–6, so the driver can burn many probes when fail-soft
bounds come back loose.

## Notes / limits

- Single-threaded, copy-make board, no time-management tuning beyond v0.
- v0's search heuristics are window-dependent; with narrow windows pruning
  triggers differently than in the wide-window engine, so node counts and
  even the exact move choice can differ from `v0-engine`. This is an
  experiment comparing search drivers, not a strength claim.
- The results of this experiment would only be worth keeping if it beats a
  wide-window baseline by >1% in fixed-node and STC matches (see the
  `stockfish-challenge` notes).
