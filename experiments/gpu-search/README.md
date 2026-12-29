# gpu-search

**Where it stands (23 December, evening):** Rustduck's whole search with its shipped net runs on a GTX 1080 Ti
with the same moves, scores, depths and node counts as Rustduck itself, at about 259,000 self-play games an hour
of 1,000 nodes a move (0.87 of the desktop CPU's 12 threads, whose speed was not measured here). See "Rustduck's whole search on the
card" at the end. The verdicts further up are about the earlier, simpler search and are kept as history.

Experiment: can an alpha-beta search running on the Apple GPU, with thousands of
independent games at once, make low-node self-play games faster than 2 CPU cores
at equal strength per game? A negative result is a possible and useful outcome.

Everything is written from scratch for this experiment (board, move generation,
hashing, kernels). No third-party crates or libraries; Objective-C++ host
(`clang++ -ObjC++`, Metal framework) and Metal Shading Language kernels compiled
at run time (the command-line `metal` compiler is not installed). Nothing in the
repo is taken from other engines. The sibling `experiments/chesscore` (in
another checkout) was read but not used: this board is a different, table-free
design made for the GPU.

## Design (step 1)

- `chess.h` is one source file compiled both by clang++ (CPU) and by the Metal
  compiler (GPU), so the CPU and GPU logic cannot drift apart. Macros map
  `thread`/`device` address spaces and bit intrinsics.
- 80-byte `Pos`: six piece-type bitboards, two colour bitboards, an incremental
  key, side, castling, en-passant square, halfmove clock. Copy-make.
- No lookup tables: sliding attacks by hyperbola quintessence (bit reversal),
  knight/king/pawn by shifts, so there is nothing to fetch from memory.
- Pseudo-legal generation, legality by testing the mover's king after the move.
- `perft_run`: iterative perft with an explicit stack, one lane per work item.
  The host splits the root to depth S on the CPU, and each lane runs the rest.

## Run

```
./build.sh                 # builds bin/perft
./perft_check.sh           # exactness on 6 standard positions, CPU and GPU
./bin/perft --fen "<fen>" --depth 5 --split 3 --cpu 1 --cpu 2 --gpu [--chunk N] [--tg N]
```

## Results

### Step 1: move generation (perft)

Exactness: `perft_check.sh` matches the published counts on the initial
position (d5 4865609), Kiwipete (d4 4085603), positions 3 (d5 674624), 4
(d4 422333), 5 (d4 2103487) and a middlegame position (d4 3894594), on the CPU
build and the GPU build.

Speed, Kiwipete depth 5 (193,690,690 nodes), split at depth 3 (97,862 work items), M3 MacBook Air,
two repeats, each run only a few seconds long. CONDITIONS: the laptop was in use
(load average about 2.8 from another job), so these are **preliminary**; not yet
A/B/A/B interleaved, and sustained (throttled) speed is not yet measured.

| | Mnodes/s (run 1, run 2) |
|---|---|
| CPU, 1 thread | 64.2, 61.8 |
| CPU, 2 threads | 116.6, 112.9 |
| GPU (chunk 32768 items, 64 lanes per threadgroup) | 508.8, 518.4 |

Nodes are leaf positions of the perft tree, no bulk counting, no
transposition table, same code on both sides. The GPU run used command buffers
up to 140 ms long. The host now sizes chunks adaptively to keep buffers near 15-30 ms (perft only). Smaller chunks cost speed: Kiwipete d5 split 3 fell from ~510 to ~200 Mnodes/s (too few lanes to fill the GPU); split 4 (4M items of depth 1, enumerated on the CPU, enumeration time NOT counted) gave 1317 Mnodes/s. Perft is the best case for a GPU (no divergence in tree shape beyond
subtree size); search will be worse.


### Initial search checkpoint (before resumable lanes)

- Eval: material + a table-free piece-square formula (integers; same source on CPU and GPU). No net yet.
- Search: iterative deepening to a fixed node budget, explicit-stack alpha-beta (state machine, no recursion),
  check extension, MVV-LVA + one killer, quiescence on captures, repetition inside the search path, no
  transposition table (lanes share nothing). Deliberately plain, and weak: with 1000 nodes it completes depth
  about 1.8, with 5000 nodes about 2.8 (random positions, no pruning beyond alpha-beta).
- `search` program: random positions (random playouts of 6-75 plies, fixed seed), runs the same function on
  1..N CPU threads and on the GPU (one lane per position) and compares.

Parity (CPU 1 thread vs GPU, identical best move, score, nodes and depth): 1000 of 1000 positions at 5000
nodes, 2048 of 2048 at 1000 nodes, 4096 of 4096 and 512 of 512 on earlier versions.

Speed so far (random middlegame positions, node budget per position, laptop in use, NOT interleaved,
first-minute only, single runs):

| nodes/position | CPU 1 thread | CPU 2 threads | GPU, 8192 lanes in one dispatch |
|---|---|---|---|
| 1000 | 7.6 M nodes/s | 15.1 M | 30.9 M (dispatch 264 ms) |

GPU nodes/s against lanes at 300 nodes each: 8192 lanes 33.7 M, 16384 32.5 M, 32768 32.5 M, 65536 29.4 M, i.e.
saturated from about 8k lanes at roughly 2x two CPU cores, 4x one core.

What was learned on the way (each a measurement, not a guess):
- A first GPU run was 100x too slow (about 1 M nodes/s) and took about 1 s whatever the lane count. Cause:
  depth 1 ignored the node budget, so a few lanes ran enormous quiescence searches and the whole dispatch waited
  for the slowest lane. Fix: the budget applies from the first node (a first-legal-move fallback if depth 1 does not
  finish). Lesson: for a GPU, per-lane work must be bounded; mean nodes hid the tail.
- Putting the per-ply scalars into one struct per ply instead of separate arrays made no difference.
- With identical positions in every lane the same kernel runs at 330 M nodes/s, so lane divergence is
  expensive (the random-position kernel is about 10x slower per node); this is the main thing to attack.
- A single lane takes about 11 microseconds a node. With 1000 nodes a lane, a dispatch lasts at least ~100 ms
  however few lanes it has. This led to resumable lanes, built in the next checkpoint.

### Resumable search and fixed-node self-play (23 December)

Metal keeps search state on the device between short dispatches and refills
finished lanes with new positions. The cost probe can add an incrementally
updated NNUE-shaped evaluator. Its weights are pseudo-random and its scores are
for measuring evaluation cost. The CPU build uses NEON, and Metal can share a
weight-row update across a SIMD group.

The CPU and Metal backends now play the same positions from seeded random openings to a
fixed node budget and compare complete game traces, including moves, scores,
depths, node counts and outcomes. The CPU finishes independent games per worker.
Metal keeps one pipeline and buffer set across rounds and searches the unfinished
games in batches. Both paths include host game handling in their elapsed time.
The driver claims threefold repetition and the fifty-move draw when available,
checks checkmate and stalemate first, and handles common dead-material cases.
Games that reach the ply cap remain unfinished. Search still considers
repetitions within its current line. The self-play driver owns the actual game history.

```sh
./build.sh
./bin/search_w0 --check --cpu 1 --gpu
./bin/search_w128 --selfplay --n 24 --nodes 400 --plies 200 --seed 23 --cpu 1 --gpu
```

On the loaded M3 the smoke run finished 24 games on each path with identical
traces over 1,027 plies, 13 decisive games, 11 threefold draws and zero illegal
moves. The two backends also matched on all 128 random width-512 searches at a
500-node budget with 64 refillable lanes, and all 96 width-1024 searches at a
300-node budget with 32 lanes. Width 0 and 128 passed the mate, stalemate,
quiet-evasion and budget fixtures. These were correctness runs with too few
lanes for a throughput conclusion. CPU and GPU compete for memory bandwidth
and thermal headroom on this machine.

These early figures are replaced by the measurements below.

### Trained Rustduck evaluator and complete CPU search

The CPU benchmark can use the embedded, trained Rustduck NNUE in the original
alpha-beta search, or delegate the whole search to a pinned Rustduck build.
The adapter builds a local library from the selected Git revision's engine
sources and net. It leaves the Rustduck checkout untouched and records the
revision in `bin/rustduck_bridge.ref`.

- `--rustduck-eval` replaces the prototype static score with Rustduck's NNUE.
  The Rustduck board receives each legal make and undo, so accumulator updates
  run through Rustduck as well. The prototype still owns depth, move ordering,
  quiescence and search limits. `--verify-eval` compares the live board and
  incremental score with a fresh Rustduck evaluation at every make and undo.
- `--rustduck-full` calls Rustduck's normal `go nodes ... depth ...` search
  entry point with one engine thread, book off and no tablebase files. The
  default hash is 16 MB per worker, adjustable with `--hash`. Each worker has
  private search state. Games keep the TT and actual position history as they
  advance. The independent-position benchmark starts each search cold.
- `--selfplay --paired` swaps colours for each opening. The baseline is the
  material and piece-square prototype. With `--rustduck-full --against-eval`,
  both sides use the same NNUE and the comparison tests the search change.
  The score uses colour pairs in which both games finish. The number of
  unfinished pairs is printed beside the result.

```sh
./build.sh
./build_rustduck.sh /path/to/rustduck 2a8d1013
./bin/search_w0 --check --rustduck-eval --verify-eval --rustduck-full
./bin/search_w0 --n 48 --nodes 2000 --seed 23 --plain --rustduck-eval --rustduck-full
./bin/search_w0 --selfplay --paired --n 12 --seed 23 --nodes 2000 --plies 160 --rustduck-eval
./bin/search_w0 --selfplay --paired --against-eval --n 12 --seed 23 --nodes 2000 --plies 160 --rustduck-full
python3 check_rustduck.py /path/to/standalone/rustduck
```

In the short fixed-node pilot, Rustduck NNUE in the prototype scored 14 wins,
2 draws and 8 losses against the material/PST evaluator. Full Rustduck search
scored 13 wins, 7 draws and 4 losses against the prototype with the same NNUE.
Both runs used 12 random starts with colours reversed, 2,000 nodes per move,
one CPU worker, and all games in both runs finished. Across 48 separate starts
at 2,000 nodes, reported mean depth was 1.83 in the plain prototype, 2.06
with Rustduck NNUE, and 6.42 with full Rustduck search. Each search applies
its own reductions and extensions, so the reported depths have different
coverage. The pilots show that the comparison runs end to end. The sample
and random starts give a weak estimate of match strength.

The full adapter matched a standalone binary built from the same revision
on best move, score, completed depth and nodes on three test positions at
4,000 nodes. Incremental evaluation matched fresh Rustduck evaluation on
special-move fixtures and the search paths of 48 random positions.
Metal still runs the prototype with its own evaluator. These CPU modes
establish the reference for a later Metal port.

## Measurements (23 December)

M3 MacBook Air (fanless, 24 GB, desktop session in use). CPU = 2 threads, never
running while the GPU is measured. Each figure is the mean of two runs taken
alternately (A B A B; the two agreed within 2%). Some runs overlapped a stray
single-core process or Spotlight; `bench.sh` marks them `OTHER-LOAD` in its log
and they did not differ from their unmarked twins. 65536 positions at 1,000
nodes, 16384 at 5,000, seed 21, weights random (cost only). Evaluation is the
prototype's material and piece-square score plus the net. Reproduce with
`./bench.sh matrix|lanes|sustain|ceiling|full`.

M nodes/s (width = net neurons per perspective, 0 = no net):

| width | nodes/search | CPU x2 | GPU (cooperative) | GPU (batched) | best GPU / CPU |
|---|---|---|---|---|---|
| 0 | 1000 | 11.55 | 27.8 | - | 2.4 |
| 128 | 1000 | 9.94 | 16.9 | 19.3 | 1.9 |
| 512 | 1000 | 7.10 | 9.01 | 9.15 | 1.3 |
| 1024 | 1000 | 4.99 | 4.98 | 4.70 | 1.0 |
| 0 | 5000 | 12.2 | 28.2 | - | 2.3 |
| 128 | 5000 | 10.35 | 17.3 | 18.1 | 1.7 |
| 512 | 5000 | 7.40 | 9.77 | 9.68 | 1.3 |
| 1024 | 5000 | 5.17 | 5.94 | 6.16 | 1.2 |

Both sides search the same trees, so these ratios are also the ratios of
finished games per hour, apart from host overhead and the thinning tail of a
self-play round (measured under "Whole games").

**Lanes** (width 512, 1,000 nodes): cooperative 3.1 / 5.5 / 9.0 / 7.3 / 6.8 at
1024 / 2048 / 4096 / 8192 / 16384 lanes; batched 1.3 / 2.35 / 3.9 / 5.8 / 7.7 /
9.1 at 1024 to 32768. With no net, cooperative keeps rising: 7.2 / 13.8 / 23.5 /
24.7 / 28.0.

**Batched mode** (`--split`) is the one round of remedies for the net: the
search kernel stops each lane at its net request and a second kernel
(`eval_k`) serves the gathered requests, so no SIMD lane waits. It matches the
CPU on every position. It gains 15% at width 128 and nothing at 512 or 1024,
because the net arithmetic and its memory traffic are the limit, not divergence.

**Net-only ceiling** (`netbench`, update plus output, M per second):

| width | CPU x2 | GPU kernel alone | requests in flight |
|---|---|---|---|
| 128 | 57.6 | 29.7 | 16384 |
| 512 | 18.7 | 11.2 | 32768 |
| 1024 | 9.2 | 6.1 | 16384 |
| 1536 | 5.9 | 3.6 | 4096 only |

The GPU never beat 2 CPU cores on the net alone; its search is ahead only
because the search logic costs the CPU more per node than the net does the GPU.
That the GPU's limit is memory bandwidth is an inference from the bytes moved
per update, not measured.

**Is the CPU net code fair?** At 1536 wide, ours does 3.01 M update+output/s on
one thread (5.9 on two) against 2.63 (4.99) for Rustduck's make + evaluate +
undo, on the same moves (its make + undo alone is 24 ns of those 380 ns). The
nets differ (Rustduck has king buckets, output buckets and squared clipping),
so this shows the CPU side is not handicapped, no more.

**Command buffers** were under 30 ms except: cooperative at width 1024 (up to
41 ms, at most 16 per run), cooperative at 8192+ lanes (up to 68 ms), batched
at 32768 lanes (up to 125 ms, when many lanes refill at once).

The kernels are now compiled from a copy `build.sh` takes (`bin/kernels`):
editing a source while an old binary ran once hung a run.

**Sustained** (width 512, 1,000 nodes, back to back for 5.5 minutes each): CPU
7.1 M nodes/s flat; GPU cooperative 8.2 to 8.4 throughout, against 9.0 in short
runs.

**Rustduck's full search, 2 threads** (its own net and hash, `./bench.sh
full`): 1.15 M nodes/s and mean depth 4.1 at 1,000 nodes a move; 2.92 M and
depth 7.4 at 5,000 (the node rate includes per-search set-up). The plain
prototype reaches depth 1.5 and 2.5.

### Whole games

Self-play at 1,000 nodes, seed 31, games identical on the two sides for the
prototype. The GPU driver searches one ply of every unfinished game per round,
so it loses time when fewer games than lanes remain. Single runs.

| width | games | CPU x2 games/hour | GPU games/hour | GPU / CPU |
|---|---|---|---|---|
| 0 | 4096 | 936k | 697k | 0.75 |
| 0 | 65536 | 944k | 1665k | 1.76 |
| 128 | 4096 | 722k | 475k | 0.66 |
| 512 | 4096 | 527k | 324k | 0.61 |
| 512 | 16384 | 527k | 472k | 0.90 |
| 1024 | 4096 | 357k | 210k | 0.59 |

No game hit the 250-ply cap. **So the GPU is only ahead in real game making when
the pool is many times the lane count**; the steady-state ratios above need a
driver that refills lanes with other games' next moves instead of waiting for
the ply. Rustduck's full search made 267k games/hour at 1,000 nodes (512
starts, 7 capped) and 51k at 5,000 (256 starts, 5 capped), games of a quality
the prototype does not approach.

(This was the position after the first round of measurements. The verdict at
the end of this file replaces it.)

## Search features

`--features` takes a list of `tt` (private 4096-entry table per lane, 64 KB),
`order` (two killers, piece-to history, losing captures last), `null`, `lmr`
(with principal variation search), `rfp`, `qsee`, `asp`, `lmp`, `fut`
(frontier futility), `seep` (exchange pruning in the main search), or `all`.
With none the search is the plain one above (same node counts and depths). All
are private to a lane, so CPU and GPU still agree exactly: checked with none
and all (1,023) at widths 0 and 128.

**Strength at 2,000 nodes a move**, Rustduck's net on both sides, 600 colour
pairs from 8-ply openings the net calls within 80 cp, seed 41, adjudicated at
+-1200 cp for 8 plies, 95% intervals about +-16 to +-25 Elo (`./strength.sh`,
`./ablate.sh`). GPU speed: M nodes/s on 32768 positions, random nets.

| features (cumulative) | vs plain | full search ahead by | GPU, no net | GPU, 512 |
|---|---|---|---|---|
| none | 0 | 429 | 25.4 | 8.29 |
| + tt | +3 | 442 | 24.0 | 7.92 |
| + order | +38 | 398 | 19.4 | 7.38 |
| + null | +38 | 398 | 19.6 | 7.30 |
| + lmr | +95 | 368 | 18.3 | 7.18 |
| + rfp | +134 | 323 | 19.4 | 7.28 |
| + qsee | +156 | 292 | 17.8 | 6.81 |
| + asp | +189 | 273 | 17.8 | 6.79 |
| + lmp, fut, seep | +222 | 201 | 12.6 | 5.60 |

`null` and table cutoffs act only at zero-window nodes, which exist only once
`lmr` brings in principal variation search. So each feature's worth is better
read from removing it from the full set (Elo the full search gains on us):
lmr 214, tt 93, rfp 81, order 58, qsee 54, seep 48, asp 19, fut 16, lmp 8,
null 7. `seep` is also the costly one on the GPU (most of the last row's drop).

Not ported: singular extensions; Rustduck's continuation and correction
histories in their full form; any systematic margin tuning.

### Closing the gap

Each row is one match against Rustduck's full search, 600 pairs (400 at 5,000
nodes), starting from all ten features (201 Elo behind at 2,000 nodes).

| change | behind by | |
|---|---|---|
| `hist`: the game's earlier positions count as repetitions | 181 | kept |
| `imp`, `iir`, `delta`, `hlmr`, `hp`, `corr` | 181 to 233 | no gain |
| `part`: keep a better root move from an unfinished iteration | 182 | kept, no gain |
| `seel`: "a cheaper piece attacks the square" instead of exchange pruning | 245 | worth nothing (249 without any) |
| exchange pruning to depth 2 only | 115 (from 104) | no speed gain |
| margins (RFP, reductions, futility, late-move count, aspiration) | 170 to 204 | noise |
| **`keep`: table and histories carry over to the game's next move** | **103** | kept |

Keeping history alone gave 145, the table alone 160. With Rustduck made to
forget its own state before each move (`RD_COLD=1`), it led by only 58 before
`keep` (2,000 nodes): most of what was left was memory, not search.

Final set `all,hist,keep,part` against Rustduck's normal search:

| nodes a move | Rustduck ahead by | against Rustduck forgetting each move |
|---|---|---|
| 1,000 | 60 (44 to 76) | 9 (-7 to 25) |
| 2,000 | 104 (89 to 120) | |
| 5,000 | 159 (140 to 178) | 88 (71 to 106) |

So the target of 100 Elo is met at 1,000 nodes, just missed at 2,000 and missed
at 5,000. A four times larger table and a history keyed on the previous move did
not move the 5,000 figure beyond noise (141 to 162).

On the GPU the kept state belongs to the game, not the lane: a table per game
(64 KB) plus histories copied in and out around each search. Games are identical
to the CPU's, also in batched mode. Exchange pruning costs 6% of GPU speed at
width 256 (7.23 against 7.66 M nodes/s; the much larger drop in the table above
was with no net) for about 45 Elo, so it stays in full. Final set at width 256:
7.23 M nodes/s on the M3 GPU, against 12.4 for the plain search.

## With the prototype's own net

The matches above give both sides Rustduck's net, which isolates the search.
The GPU cannot run that net. With the width-256 net trained here, the final set
against Rustduck with its own net (`bin/quality.sh`):

| Rustduck nodes | ours, at the same nodes | 4x | 8x | 16x |
|---|---|---|---|---|
| 1,000: Rustduck ahead by | 609 | 411 | 313 | 250 |
| 5,000: Rustduck ahead by | 636 | 713 | 541 (100 pairs) | - |

(At 5,000 the scores are near 100%, so those figures are poorly resolved.)
This is not an evaluation bug: all 988,188 evaluations used in 400 searches
equal a from-scratch recompute, and the integer net reproduces the trainer's
loss (0.03017 against 0.03016 on 20,000 validation positions). The net is what
is weak: a plain 256-wide net trained for minutes on 75 M older self-play
records, against a 1,536-wide net with king buckets and far more data.
**Matching Rustduck's game quality needs a much better small net first; more
nodes will not buy it.**

Match options: `--paired --against-eval` with `--rustduck-eval` or
`--rustduck-full`, `--opp-features`, `--opp-nodes`, `--open-plies N` (random
openings Rustduck's net calls within 80 cp of level), `--adjudicate`; scores
come with 95% intervals from colour pairs.

## Net width (trained nets)

Plain `(768 -> W) x 2 -> 8` nets (squared clipped ReLU, no king buckets), one
per width, same data, recipe and seed, trained on this Mac with Rustduck's
Metal trainer (`./train.sh`: 16 x 25M positions drawn from 75M self-play
records, lambda 0.5, mirrored; 3 to 11 M positions/s up to width 256). The
integer evaluation here agrees with the trainer's own to 0.6 cp mean on 20,000
validation positions (`netcheck`). CPU and GPU agree exactly with these nets,
in positions and in whole games.

Round robin at equal time per move: 15 matches of 300 colour pairs, all ten
search features, each width's node budget proportional to its measured speed,
width 256 at 3,000 nodes (`./goal2.py speed`, `./goal2.py robin gpu|cpu`).
The matches run on the CPU: at the same node budget the GPU plays the same
games. Ratings are relative to the mean, about +-20 Elo.

| width | val loss | GPU M nodes/s | CPU x2 M nodes/s | GPU-time rating | CPU-time rating |
|---|---|---|---|---|---|
| 64 | 0.03019 | 9.53 | 7.94 | +11 | -27 |
| 128 | 0.02907 | 9.28 | 7.58 | +53 | +17 |
| 256 | 0.02855 | 8.12 | 7.01 | +62 | +34 |
| 512 | 0.02810 | 6.31 | 5.86 | +30 | +21 |
| 768 | 0.02774 | 4.32 | 5.02 | -43 | -8 |
| 1024 | 0.02763 | 3.15 | 4.27 | -113 | -38 |

**Width 256** is the best for both (128 is level within error on the GPU).
With these nets and the full feature set the GPU searches only 1.2 times as
fast as 2 CPU cores at widths 64 to 256, 1.07 at 512, and slower above (seed
21, 32768 positions, 2,000 nodes). The nets are briefly trained on one data
slice; longer training would likely favour the wider ones somewhat.

### How useful the games are

1,000 self-play games a row from 8-ply openings the net calls level (seed 77),
adjudicated; the first 200 games judged by Rustduck's search at 50,000 nodes a
position. A blunder loses 0.2 or more in expected score, a mistake 0.1 or more.
The judge is Rustduck, so it favours players that see positions its way.

| player | decisive | plies | duplicate games | distinct positions | blunders a game (per 100 moves) | mistakes a game | score lost a move |
|---|---|---|---|---|---|---|---|
| ours (256 net), 1,000 nodes | 69% | 106 | 0 | 98.6% | 4.85 (4.56) | 12.3 | 0.039 |
| Rustduck, 1,000 nodes | 66% | 133 | 0 | 98.8% | 2.67 (2.02) | 8.5 | 0.024 |
| ours (256 net), 5,000 nodes | 62% | 116 | 0 | 98.5% | 3.19 (2.65) | 10.5 | 0.030 |
| Rustduck, 5,000 nodes | 51% | 151 | 0 | 98.8% | 1.15 (0.80) | 4.9 | 0.016 |

No game pair was identical, or even shared its position after 16 plies. The
prototype's games are more often decisive because it blunders about twice (at
1,000 nodes) to three times (at 5,000) as often: at 5,000 nodes it is still
worse than Rustduck at 1,000.

## CUDA build

`cuda/search.cu` compiles the same `chess.h`, `search.h` and `net.h` for an
NVIDIA card: batched mode (a search kernel and a net kernel), per-game kept
state, a self-play loop. Built with nvcc 12.8 for Pascal (`cuda/build.sh cuda
W`). On a GTX 1080 Ti it returns the CPU's results (256 positions at widths
256 and 1024, 128 whole games with no net). `cuda/build.sh emu W` runs the same
source on a CPU, launches rounded up to 256 threads as a card rounds them.

Two faults found on the card, both fixed:

- A one-thread kernel is launched as 256 threads; the other 255 cleared the net
  request count. The stand-in ran one thread and missed it.
- **The net kernel was 10 to 20 times too slow**: one thread a request with
  16-bit loads, so each warp touched 32 unrelated places and Pascal moved a
  32-byte unit for every 2 bytes used
  ([tuning guide](https://docs.nvidia.com/cuda/pascal-tuning-guide/index.html)).
  Same reads, `cuda/memtest.cu`, M requests/s at width 256 / 1024: a thread a
  request 2.15 / 0.53; a warp a request, 16-bit 8.94 / 2.75; a warp a request,
  16-byte loads 21.8 / 10.95. The root accumulator is rebuilt the same way now.

## Measured on a GTX 1080 Ti, and the earlier forecast

150 W limit, final prototype search (`all,hist,keep,part`), 1,000 nodes, games
running, M nodes/s (`cuda/card_run2.sh`, 30 s each, one run):

| width | 4,096 lanes | 8,192 | 16,384 | watts |
|---|---|---|---|---|
| 256 | 4.13 | 5.91 | 7.62 | 131 |
| 1024 | 3.76 | 5.22 | not run | 136 |

No net: plain 22.4, final 12.2 (first build). Speed still rises with lanes, and
1,024 wide costs about 12% against 256 at equal lanes.

The forecast made before measuring said 13 to 25 M nodes/s at width 256. The
card does 7.6 at 16,384 lanes and was still rising: **the forecast was too
high**, by 1.7 times at least. An RTX 5090 is unmeasured; scaling the measured
figure by memory bandwidth (3.7x) gives 28 M, by nominal compute (9x) 70 M,
both rough.

Against a desktop CPU (12 threads, about 11 M Rustduck nodes/s, a figure not
measured here): at 1,000 nodes a move the card's 7.6 M is about 0.7 of it in
nodes, and a node of the prototype's is worth less than one of Rustduck's.

### Memory

Per lane: search state 99.5 KB (64 KB of it the table) plus the accumulator
stack, 51 KB at width 256 or 205 KB at 1024. Per game, when state is kept
between moves: 80 KB (table 64 KB, histories 14 KB, game keys). With twice as
many games as lanes and 10 GB for the program: about 32,000 lanes at width 256
and 21,000 at 1024; without kept state 66,000 and 33,000.

### What Rustduck's shipped net would need

1,536 wide, 16 mirrored king buckets times 4 material bands (64 input blocks),
8-bit feature weights (76 MB, shared by all lanes), and a head of pairwise
products into 32, 32 and 1 per output bucket. None of it is implemented here.

- Accumulators are 6 KB a ply, 307 KB a lane at 48 plies: a lane becomes about
  410 KB and 10 GB holds about 22,000 (fewer plies or lazy accumulators help).
- A king move into another block, or a change of material band, needs a rebuild
  of up to 30 rows of 1,536 bytes a side: a warp's job, as the root is now. A
  cache of accumulators per block, as on a CPU, does not fit (about 400 KB a lane).
- 8-bit rows halve the bytes per update against 16-bit at the same width;
  Pascal has no 8-bit dot product, so the head's arithmetic is widened.
- From the 256 and 1,024 figures, width itself should cost little; the lane
  count it allows is what will.

## Final whole games, and the verdict

Final search (`all,hist,keep,part`), width-256 net, 1,000 nodes, 16,384 games
with openings and adjudication (seed 77), 4,096 lanes against 2 CPU threads,
single run. **All 16,384 games identical.** CPU 204 s, 289k games an hour; GPU
262 s, 225k: **the M3 GPU makes the same games at 0.78 times the rate of 2 CPU
cores.** Steady-state search alone is about level; the per-ply driver loses the
rest as the pool drains.

**Is it within a factor of 2 of Rustduck on 2 cores, in games of the same
quality? No.** Rustduck made 267k games an hour at 1,000 nodes; the GPU makes
225k of its own, but they carry twice the blunders, and against Rustduck our
256-net player is still 250 Elo behind with 16 times the nodes. The missing
piece is the net, not the search (with the same net: 60 to 160 Elo at equal
nodes) and not the hardware alone. What would change the answer: a small net of
far better quality, a driver where a lane plays a whole game, and a larger card
(see the forecast, which assumes the first). As things stand the experiment
should not move to a desktop card for data generation.

## Exact port of Rustduck's search

`port/rd_search.h` is Rustduck's one-thread search (engine `e9f66702`) in C++:
all histories (quiet by threat, counter move, continuation, capture, four
correction tables and continuation correction), the 16 MB table, singular
extensions, probcut, the reductions and margins, the move picker, quiescence,
aspiration and the choice of best move. Board, move generation, make/undo, SEE,
check detection, threat maps, repetition-cycle detection and the net are still
Rustduck's own, called through `port/bridge_prim.rs`; so it runs on the CPU
only and serves as the reference for the version below. Not ported: time management, tablebases, threads, UCI, and pawn history
(off in the engine's defaults).

```sh
./build_rustduck.sh /path/to/rustduck e9f66702 && port/build.sh
./bin/oracle --n 2000 --nodes 5000            # --nodes 0 --depth 10, --plies, --history, --fens port/edge.fen
```

`oracle` compares best move, score, completed depth and node count with
Rustduck's own search, every table empty at the start of each search. All
identical: 2,000 positions each at depth 7, depth 10 and 1,000, 2,000 and 5,000
nodes; 1,500 long playouts at depth 8; 1,000 at 20,000 nodes; 100 at depth 14;
3,000 with game histories full of repeated positions; 22 draw, mate and
fifty-move cases. Raising one futility margin by 1 makes 176 of 500 differ.

### What its tables are worth, with a cold start for every move

Each reduction against the full port, 400 colour pairs at 1,000 / 2,000 / 5,000 nodes on the CPU, 95% intervals
from nothing (identical games) to about +-20 Elo (`port/ablate.sh`, `results/table-ablation-cold.txt`). None costs a
measurable amount: 2,048 table entries instead of a million 0 / 0 / -5; no continuation history +6 / -5 / -8; no
correction history -8 / +1 / -12; no threat split in the quiet history -5 / +3 / -4; 8,192 table entries,
4,096 continuation and 1,024 correction entries together -7 / -2 / -7.

## The prototype search with Rustduck's shipped net on the card

First build, 1,000 nodes a move, final prototype search, 150 W limit reached, 30 s each (`cuda/card_run3.sh`):
0.87 / 2.09 / 2.52 / 2.76 M nodes/s at 1,024 / 4,096 / 8,192 / 12,288 lanes; 2.58 at 5,000 nodes and 12,288
lanes. The exact search below replaced it before any further tuning.

## Rustduck's whole search on the card

| file | what it is |
|---|---|
| `port/rd_board.h` | board, legal moves in Rustduck's order, exchange evaluation, check and threat tests, upcoming repetition, without lookup tables; 48 bytes a position |
| `port/rd_lane.h` | the search of `rd_search.h` as a state machine that stops at every net evaluation; one `Lane` holds a search |
| `cuda/rdsearch.cu`, `cuda/rdgames.h` | kernels, self-play, matches between two players, the blunder judge |
| `cuda/net_fast.h` | the net kernel (from branch gpu-search-speed) |
| `port/primcheck.cpp`, `port/lanecheck.cpp`, `port/wide.sh` | the exactness checks |

Every game has its own lane, so what Rustduck keeps between moves (table, histories, corrections, with its
halving at every fourth search) stays in place and costs no extra memory.

### Exactness

- Board functions: 8.5 million comparisons with Rustduck's own on 50,000 positions, none different.
- State machine against the recursive port on the CPU: `port/wide.sh`, 1,060 searches and 24 whole games.
- Card against the CPU: move, score, depth and nodes equal on 2,048 searches at 1,000 nodes, 1,500 at 2,000 from
  long playouts, 512 at 5,000, and 128 at 5,000 with Rustduck's full table sizes. Repeated with the last build.
- 200 whole games played on the card with full tables and kept state, replayed by Rustduck itself: 25,756 of
  25,756 searches equal.
- Whole games of the small player with kept state, replayed by the recursive port: 512 at 500 nodes from the
  ordered-pass build, 64,274 of 64,274 searches equal; 256 at 1,000 nodes from the last build, 33,755 of 33,755.
- One version (0e4878d) was wrong in 2 of 475 searches while passing the 1,000-node set: the root's moves were
  ordered before the root's evaluation had arrived. The long-playout set was added because of it.

### Strength: what the tables and the kept state are worth

Matches on the card between two players of the same search, colour pairs from balanced openings, 1,000 nodes a
move (`cuda/m.sh`). "Full" is a 1 MB table (not Rustduck's 16 MB, for lack of memory) with every history in full
size and state kept between moves; "small" is 2,048 table entries, no continuation history, 1,024 correction
entries (143 KB of tables a game).

| player | against | Elo (95%) | pairs |
|---|---|---|---|
| small, state kept | full | -2 (-11 to +7) | 1,800 |
| small, only the table kept | full | -70 (-80 to -59) | 1,500 |
| small, only histories and corrections kept | full | -55 (-65 to -45) | 1,500 |
| small, nothing kept | full | -126 (-139 to -113) | 1,024 |
| tiny (1,024 entries, plain quiet history, corrections; 51 KB), kept | full | -9 (-19 to +2) | 1,500 |
| the same without corrections (32 KB), kept | full | -30 (-40 to -20) | 1,500 |
| small, 5,000 nodes, kept | full, 5,000 nodes | -10 (-19 to 0) | 1,200 |
| small, 2,000 nodes | small, 1,000 nodes | +258 (+248 to +268) | 2,500 |
| small, 500 nodes | small, 1,000 nodes | -269 (-279 to -258) | 2,500 |

**A longer match, 24 December** (`-DRG_DUEL`: both players of a game share its lane, so none idles; openings never used before,
number of pairs fixed beforehand; small against small gave 500 pairs of exactly 1 to 1): small against full at 1,000 nodes
**+1.2 Elo (-1.4 to +3.8), 20,000 pairs**; at 5,000 nodes **-5.4 (-8.7 to -2.1), 10,000 pairs**.
Against the full player with a 4 MB hash table: **-19.2 (-23.6 to -14.7)** at 10,000 nodes (5,000 pairs), **-36.4 (-43.1 to -29.8)**
at 20,000 (2,000 pairs). So the loss grows with the node count.

So the small tables lose nothing measurable at 1,000 nodes and about 10 Elo at 5,000, provided the state is kept,
and 10% more speed is worth about 35
Elo at this node count (from the last row).

Blunders per 100 moves (0.2 or more of expected score lost), 100 self-play games each, judged by the card's full
search at 50,000 nodes with a 1 MB table:

| nodes a move | small | full |
|---|---|---|
| 500 | 3.02 | - |
| 1,000 | 2.46 (309 blunders) | 2.17 (279) |
| 5,000 | 0.93 (142) | 0.69 (100) |
| 5,000, small: 300 games | 0.78 (357) | not finished |

At 1,000 nodes the gap is within noise. At 5,000 the first 100 games suggested one (2.7 standard errors if blunders
were independent), but 300 games of the small player give 0.78, so it shrinks; the full player's 300 are still to be
judged (`cuda/next.sh`).

### Speed

1,000 nodes a move, small tables, state kept, 150 W, 8 to 12 s from openings. The steps, in M nodes/s:

| version | lanes | M nodes/s |
|---|---|---|
| first tuned net kernel, switch over steps | 28,000 | 7.3 |
| heavy steps held back so a warp does them together | 24,000 | 7.6 |
| open frame in registers | 24,000 | 8.2 to 8.4 |
| frame 176 to 112 bytes, lists packed, root order sorted in registers | 24,000 | 8.35 |
| all steps in one fixed order, options known to the compiler | 24,000 | 9.75 |
| the same | 32,000 | 9.97 |
| the same, tiny tables | 48,000 | 10.3 |
| open frame transposed over a warp's lanes (`rds11`, twice in turn against 10.16 / 10.08) | 32,000 | 10.47 / 10.44 |
| the same, small tables, **5,000 nodes** a move, 25 s | 32,000 | 9.56 |

**Whole games:** those runs are short and start from openings. With 32,000 games going through middlegames and
endings the last build (`rds11`, 1,000 nodes, 9 minutes) did **9.54 M nodes/s, 9,537 moves a second**; the build before
it 9.28 M over 8 minutes. The 512 complete games of this player averaged 132.7 plies, which gives **about 259,000
games an hour**. That is worked out: the run itself finished 25,632 games, a low count because all of them started
together. At 5,000 nodes only short runs exist (9.56 M with the build before the last; 148.9 plies a game): 46,000 an
hour from openings, about 43,000 if whole games cost the same 7%.

Against about 11 M nodes/s for the desktop's 12 threads (a figure from elsewhere, not measured here, and not
known for whole games) that is 0.87 over whole games.

What did not help: register caps (with the
switch, 48 to 96 registers: 2.9 to 6.8 M; with the ordered pass, 128 and 176: 8.4 and 9.0), real function calls,
letting the rarer steps gather over several rounds (10.0, no change), a kernel per group
of steps (0 to -10%, measured on branch gpu-search-speed), skipping the net where the parent's value is far
outside the window, capped captures, a cheaper exchange test, no singular extensions or ProbCut (all within 1%).

**Compile with care:** one form of the ordered pass took the compiler over 9 GB and ran the desktop out of
memory, which cost OpenBench games on time there. `cuda/rds.sh` caps builds at 6 GB and 240 s; the groups in
`lane_step` keep the compiler at about 0.2 GB.

Time is now split about evenly: 45% in the step kernel, 52% in the net (`--profile 1`, 32,000 lanes, one run).
The ordered pass uses 255 registers, the most a card allows, so at most 8 warps fit in a processor at once.

How well a warp works together now, counted on the CPU (200 searches of 1,000 nodes, one pass a launch): 1.42
passes a node; 58% of passes end at a wanted evaluation, 23% at a node that returned at once (table hit, draw).
The common steps have 20 to 23 of 32 lanes active, move generation 6, quiet scoring 1.3.

### Next

`cuda/next.sh` is ready for the next free card time (nothing starts it by itself; how to start and stop it is in its
header). It checks exactness, then firms up whole-game speed, small and tiny tables at 5,000 nodes on new
openings, and the blunder rates on 300 games a player.

## Net against net on the card: can it screen nets? (rule fixed 23 December, 23:40 UTC, before the first game)

**Question.** Does the Elo between two nets at 1,000 or 5,000 nodes a move on the card predict the Elo we already
measured on the CPU at 100,000 or 200,000 nodes? If yes, the card can screen new nets and free OpenBench.

**Players.** The exact search with small tables, state kept between moves, the same for both sides; only the net
differs. `rdnet` (`rdsearch.cu` built with `-DRG_SMALL -DNF_GENERAL`) loads two nets of any of our king layouts
(`cuda/netgen.h`), 16-bit or 8-bit rows. Every opening is played twice with colours swapped.

**Exactness.** For each of 31 nets the engine's own evaluation (built once a layout, `netmatch_bridges.sh`) drove 500
searches on the CPU (300 at 1,000 nodes, 200 long playouts at 2,000); the card gave the same move, score, depth and
node count in all 15,500. With a wrong layout on purpose 159 of 300 and 292 of 300 differed. The armed script
repeats the check and the file hashes, and leaves out any net that fails.

**Pairs** (`cuda/pairs.txt`, 17 and a control): layouts `kb64-a` (two seeds and the full-size net), `q4` (two
seeds), `l5`, `s4` (two seeds); recipes `t80only`, `ownonly`, `mixg15`, `schC`, `schD`, `len15`, `ws0`, `sub102`; one pair of
seeds. Known results from -28 to +31. Eleven are known to differ by more than 2 standard errors. They were chosen by
their known results only: all such pairs of this width, plus near-equal ones.

**Games.** 20,000 a pair at 1,000 nodes (about +-4 Elo, 95%), then 10,000 at 5,000 nodes from other openings (about
+-5), all pairs at 1,000 first; the control 2,000. The first plan was 40,000 at 1,000 nodes; a trial with the control took 667 s
for 24,000 games, so that would leave no time for 5,000 nodes, and the known results (+-4 to +-9) limit the answer
more than the card's noise does. Whatever has not finished by 12:00 UTC is left out, in the order of the list.
Intervals from the pairs of games.

**Rule, for each node count by itself** (`cuda/netfit.py`, fixed with this text). Fit known = slope x card through
the origin, since which net is called A is arbitrary; the scatter is what is left beyond both sides' game noise.

- **Pass:** all clear pairs (known to differ by more than 2 standard errors) have the right sign, and the scatter is at
  most 4 Elo.
- **Fail:** a clear pair has the wrong sign with a card interval that excludes 0, or the 90% interval of the
  scatter lies wholly above 4.
- Otherwise **undecided**: say what more is needed.
- The control, a net against itself, must be exactly level (the two games of an opening are then the same game). If
  not, nothing counts.

Simulated on these pairs (`cuda/netfit.py --power`, 200 runs each, card +-3), the rule passes 97% of the time when there is no scatter, 63% at a true scatter of 4 Elo, 18%
at 6 and 5% at 8; it calls "fail" 30% of the time at 6 and 68% at 8.

**Also read, as description only:** whether gains shrink or grow from 1,000 to 5,000 nodes and to the known results
(the slopes), and whether layouts and recipes behave differently.

**Armed** on 23 December, 23:51 UTC (`cuda/netmatch.sh`; it starts only when a file NETGO appears and stops on NETSTOP).
Before that only the control was played, for timing: 24,000 games in 667 s and 16,000 in 459 s, every opening exactly level.

**Limits known now.** The known results come from older engine versions, those of the study at 200,000 nodes; several pairs
share a net, so their errors are not independent; fixed nodes say nothing about speed; nets of other widths cannot be
played yet.

## Training games on the card

`rdsearch --datagen OUT.rdg --seed S --games N --nodes L --lanes K [--first G] [--seconds T] [--stop FILE]` (built with
`-DRG_SMALL`) plays by the rules of Rustduck's `src/datagen.rs`: 8 or 9 random plies, a probe of 1,000 nodes that rejects
openings beyond 400, the same game ends and adjudication. Game g depends only on (seed, g, nodes) and the player. Every
lane plays its own game; the card searches, the host makes the move and deals the next game.

| file | what it is |
|---|---|
| `port/datagen.h` | the rules without a search, and the file of whole games |
| `cuda/rddatagen.h` | the card's loop: blocks to disk during the run, going on after a crash |
| `port/dgconvert.cpp` | games to the trainer's `.rfp`, with datagen's filters; changing a filter needs no new games |
| `port/datacheck.cpp` | plays the games of a file again with the CPU port |
| `port/dgverify.cpp` | replays them on another board: moves, ends, results, and every record the trainer unpacks |

**The file of games** (`.rdg`): a header (seed, nodes, opening plies, net checksum, table sizes, label scale), then blocks
with a length and a CRC-32 of their own. A game takes 8 bytes, 2 a move, and 2 more for each searched move's score. A run that
is cut short loses the games in play and at most 30 seconds of finished ones; started again with the same settings it leaves
out what is in the file. Games are written as they finish, so their order depends on the number of lanes, their content does
not.

**Checks before the first run.** The rules with the CPU port and Rustduck's own table sizes give the text of `rustduck datagen`
byte for byte: 400 games at 1,000 nodes and 40 at 5,000. The converter's `.rfp` equals the one `nnue-trainer pack` makes from that
text, byte for byte (33,938 positions).

**The first real file**, 24 December, GTX 1080 Ti at 150 W, commit 1aae5bc, seed 1224001, 1,000 nodes, 12,000 games at a time,
the 2,048-entry tables: 111,177 games, 12.40 M searched moves, 9.08 M usable positions in 1,011 s and 41 Wh. While every
lane was busy: 13.0 M nodes/s, 12,865 moves/s, 33.9 M usable positions an hour. Writing took 0.01% of the time. 4.22 bytes a
move in the `.rdg`, 3.43 a position in the `.rfp`. One CPU thread converts 1.0 to 1.2 M positions a second.

- 200 games from all over the file (21,042 searches), played again by the CPU port: every move, score and result the same.
- All 9.08 M records, unpacked by the trainer, equal the games replayed on the other board; no illegal move, no wrong end.
- Against 0.98 M positions of `rustduck datagen` (full tables, same engine, net and nodes): 119.2 plies a game against 120.0,
  usable positions 81.7 against 82.4 a game, mean size of the score 622 against 626, draws 37.1% against 38.2% of positions.

**A second file**: seed 1224005, 5,000 nodes, 6,000 games at a time: 28,037 games, 3.56 M searched moves, 2.67 M usable positions
in 2,126 s and 86 Wh (9.05 M nodes/s while every lane was busy). The same checks passed: 200 replayed games identical (22,863
searches), all records equal on the other board, 134.8 plies and 95.3 usable positions a game. The desktop's CPU (Ryzen 5
9600X, 12 threads, nothing else running) makes 3,246 usable positions a second at 5,000 nodes and about 14,000 at 1,000 with
`rustduck datagen`, more than this card's 1,350 and 9,400 in the two runs.

## Few games with large tables, 25 December

How much of a GTX 1080 Ti (150 W) goes unused when memory limits the games, at 50,000 nodes a move (`cuda/fewgames.sh`,
`results/card-2026-12-25/few-games.txt`; marks fixed beforehand, unfinished searches counted, rounds within 0.2%). Attainable: 10.35 M nodes/s, the
small player with 30,000 games.

| games | player | passes a launch | M nodes/s | share |
|---|---|---|---|---|
| 2,112 | full tables | 2 | 5.62 | 54% |
| 5,600 | 700 KB (`tt8=8192 cont=14 corr=12`) | 6 | 6.90 | 67% |
| 5,600 | the same | 2 | 7.80 | 75% |

- **Kept:** 2 passes instead of 6 at 5,600 games, +13.1%. At 2,112 games 1 / 2 / 4 / 8 passes give 5.26 / 5.62 / 5.28 / 4.50.
- **Games on every n-th thread** (`RG_GAP`), 2,112 games: 5.45 / 5.62 / 5.46 / 4.82 for n = 1 to 4. At 5,600 games n = 2 costs 12%.
- **Not kept:** two halves of the games in two streams (`--halves 1`), -5.7% at 2,112 and +2.8% at 5,600; asking for a child's table lines when its
  move is played (`RG_OPT` 16), -0.5% at both.
- **Evaluations ahead of need** were only counted (`results/laptop-2026-12-25/rounds-a-node.txt`): for 2 and 4 children at once 7 and 9% fewer
  rounds a node at 2 passes, for 19 and 47% more evaluations.
- **Where the time goes** at 2,112 games: the step's slowest thread group takes 36% longer than the mean one, and 132 of 224 places for groups are
  filled. The net takes 209 microseconds a round for 1,271 evaluations, which on a full batch would be 120.

## A tune on the card, 25 December

`cuda/rdtune.h`: SPSA by OpenBench's rules, every game's two players with constants of their own. 16 constants of the CPU tune's list,
24,000 games at 50,000 nodes a move, 1 MB of hash a player, 2,112 games at once, 8.5 hours on a GTX 1080 Ti (4.86 M nodes/s). Search of
1a657d23. Size, rate and stopping rule were written down first (`cuda/tune-1224.sh`); logs in `results/tune-2026-12-25/`.

- **Checks.** A first check of the machinery failed because its far-off value costs nothing at 2,000 nodes (CPU: 1.7 Elo, -7.7 to +11.2). In the
  second, FutilityMarginD1 started at 160 and fell to 109 (at least 115 was asked for, chance is good for about 19).
- **Node count matters.** By the engine on the CPU a futility margin of 20 beats 75 by 28 Elo at 2,000 nodes a move, and loses 13.5 at 25,000
  (-1 to +28) and about 8.5 at 100,000 (0 to 17). Tunes at a few thousand nodes would mislead.
- **Result.** Q, the mean of z squared, is 1.30 (chance gives 1, and this much in 1 of 5 cases). Only LmrChildEval1024 stands out: 1056 to 1212,
  z +2.8. Candidate: rustduck branch `spsa-gpu-1225`. **Match on the card against
  the old values** (`cuda/match-1225.sh`, search of ca0e1d1e, 444 KB of tables, 50,000 nodes, 5,000 pairs): **+1.2 Elo (-2.5 to +4.9)**, no gain shown. 120
  of its games replayed by the engine are identical; these are the games that ended first.

## Which engine this search equals

Since 27 December: **rustduck release 1.1**, engine commit ddd1b1a1 (`port/rd_lane.h`, constants `TP_VALUES`), move, score, depth and nodes, with full and with small tables, on the CPU stand-in and on a card. How it was checked: `cuda/WARP.md`,
"Release 1.1's search". Of the two full-board terms the margins' is on (-8%), the reductions' off, as in 1.1. Older states of the search:

| engine | what to set or check out |
|---|---|
| ca0e1d1e | commit 66188cd of this repository |
| 1a657d23, b8b47ba6 | `SeDoubleMargin` 100000 (`SEDBL_OFF`): no double extension. Reference files from before have no such value and are read that way |
| e9f66702 | commit 998d1ba of this repository, with `port/rd_search.h`, the recursive port, which has not been brought forward |

References come from the engine itself now: `build_rustduck.sh` with `FEATURES=tune`, then `port/enginerefs.cpp`; `--full 0` for an engine
without the full-board terms. **Checked** for ca0e1d1e on the CPU stand-in with the net of 8edf725b: 300 searches at 5,000 nodes with the defaults,
200 with the extension off, 100 at 20,000 nodes with margin 0, 600 at 4,000 with six random sets of constants, all identical. The
set can see the change: with the extension off 6 of the first 300 differ. **Not yet run on a card**, nor in whole games.

## Three nets against each other, 24 December

Nets A (engine commit 896a4da1: kings kb64-a, first small layer 16 wide, no linear output), B (8447317b: kb64-a, 32 wide) and C
(8edf725b: kb16m-s4, 32 wide), all with the search of e9f66702, the full player with 1 MB of hash, balanced openings used nowhere
before, 10,000 pairs a match fixed beforehand, GTX 1080 Ti. Exact before any game: 2,000 single scores a net against its own
commit's engine, 1,200 searches a net. `results/card-2026-12-24/nets3.txt`.

| match | nodes a move | Elo for the first (95%) |
|---|---|---|
| B v B, 1,000 pairs | 5,000 | 0, every pair 1 to 1 |
| A v B | 5,000 | +5.7 (+2.2 to +9.2) |
| B v C | 5,000 | +2.1 (-1.3 to +5.6) |
| A v C | 5,000 | +6.6 (+3.1 to +10.1) |
| A v B | 5,425 v 5,000 | +24.3 (+20.8 to +27.8) |

The last gives A the nodes that its measured speed on the CPU (1.085 times B's) buys. These are matches at fixed nodes; only timed
games decide, and those search far more nodes a move, where a per cent of nodes is worth less.

## Speed work on the card (by a second agent, on branch gpu-search-speed)

The net kernel and the transposed frame are part of the program above; `cuda/warpgen.cu` and the kernels per group are
only on that branch.

GTX 1080 Ti held at 150 W, 23 December. nvprof's kernel times work under WSL; its hardware counters do not, so
bytes and thread use below are counted on the CPU stand-in or calculated.

**First profile**, prototype search with the shipped net, 8,192 / 12,288 lanes: 2.50 / 2.73 M nodes/s at 148 / 147 W.
Net evaluation 41 / 44% of kernel time, search step 41 / 37%, accumulator updates 18 / 18%, everything else under 1%.
Counted: 100 of the 1,536 inputs of the first head layer are not zero, but all 49 KB of its weights were read;
13% of the step's threads worked at a time; about 21% of lane rounds were idle, waiting for the slowest game.

**What helped** (prototype search, same results on 256 positions, plain and final)

| change | lanes | M nodes/s |
|---|---|---|
| start | 8,192 | 2.50 |
| `cuda/net_fast.h`: one net kernel that reads only the weights of non-zero inputs, adds rows two values at a time, finds accumulators by content | 8,192 | 5.08 |
| at most 6 search steps a launch, blocks of 64 threads | 8,192 | 6.90 |
| more lanes (36 KB of accumulators a lane, not 307) | 24,000 | 7.85 |

**The net kernel alone**, replayed on real requests without its writes: 19 M evaluations/s at 149 W and 1,470 MHz, so
it is held back by power. Without the row additions 36 M, without the head weights 25 M, without either 48 M. About 7
rows are added an evaluation, close to the least a move needs.

**Net width**, whole program with the exact search (switch version), 28,000 lanes, budget 10, a net cut down for
timing only: 1,536 wide 8.2, 1,024 wide 10.0, 512 wide 11.1 M nodes/s.

**What did not help the exact search**: a kernel per group of steps over compact lists (0 to -10%); two halves of the
lanes with overlapping kernels and no waits for the host (-2%); requests sorted by king block (-1%); a second short
step for lanes without a request (-2 to -4%); caching all loads in level 1, `-dlcm=ca` (-6%); 8-bit head and output
weights with 4 + 4 accumulator slots (-4%, although +3% in the prototype); step blocks of 32 or 128 threads (same).

### Where the search step's time goes

Cycle counts read inside the kernel, switch version (c48afd6), 24,000 lanes, budget 10:

- About 7 warps are resident on a processor, as each needs 190 registers. A warp takes 610,000 cycles a launch, and
  still 375,000 with the card nearly to itself: it mostly waits for its own results and loads.
- With one game a warp, 31 of 32 threads idle, a launch over all games takes 3.1 times as long, not 32 times. A
  warp then takes 50,000 cycles a launch, 43,000 alone.
- One game a warp costs 24,600 cycles a node (all games) or 20,000 (alone): move generation 19%, playing a move with
  its exchange and check tests 15%, scoring quiets 6%, the rest bookkeeping and loads.
- Capping registers at 96 brings 16 warps in, but the spilled values make each about 3 times slower.

### A warp per game: tried on its heaviest step, slower, dropped

The idea: one game a warp, serial steps in one thread, generation, exchange values, scoring and picking spread over 32.
It was estimated at 2 to 4 times on the search, from the counts above. Those come from the switch version, where the
threads of a warp hardly helped each other; in the ordered pass they do. Tests, 24,000 games:

- `cuda/warpgen.cu`: threats, legal moves in order and exchange values of the captures by 32 threads for one
  position, against a thread a position; identical lists on 48,000 positions. Captures 0.42 ms against 0.079, all
  moves 0.69 against 0.36 (blocks of 64 threads).
- A bookkeeping kernel of 71 registers: one game a warp 0.35 ms a launch, 32 games a warp 0.37.
- The ordered pass: one game a warp 4.7 ms a launch, 32 games 1.1.

### Splitting the ordered pass, and the transposed frame

The pass needs 255 registers, so 8 warps fit a processor. Cut into kernels with fewer (24,000 lanes, M nodes/s): one
9.7, two 9.0, three 8.3, four 7.6, seven 5.6; with caps of 128 registers two give 8.1 and three 7.3. Each further load and
store of the open frame cost about 7%, more than the extra warps bring.

So the frame, its position and four counters (192 bytes) are now kept transposed over the 32 lanes of a warp
(`RG_HOT`): neighbouring threads read neighbouring bytes. 9.58 / 9.53 M nodes/s before, 9.93 / 9.91 after (25 s runs in turn, 149-150 W).
With it two kernels give 10.0, no better than one. Identical: the CPU's results on all card reference sets but
`rsfull` (not run), and 17,047 of 17,047 searches of 128 whole games.

### Short runs against whole games

Timed from the openings, the search looks faster than it is over whole games. `--resume GAMES` starts every lane at a
random ply of a finished game instead. The clock profile of the step (`-DRG_PROFILE`) puts the gap down to entering a node: 47,000
cycles a pass in whole games against 5,900 from openings, for the walk back through earlier positions in the two repetition
tests. Whole games, 30,000 lanes, 15 s, three rounds in turn, 95% intervals:

| program | M nodes/s | change |
|---|---|---|
| gpu-search-fresh 573e223 | 13.27 | |
| the same program a second time | | -0.07% +-2.27 |
| one walk for both tests, eight positions a load | | +3.26% +-1.64 |
| corrections: all reads before the first write | | +0.01% |
| parent's position loaded with its frame | | -0.89% |
| one walk, and move generation before the steps that return | 14.01 | +5.64% +-1.48 |

### The card stood still while the host worked

Two chunks of rounds were queued ahead, so the host's work on the games (moves, end-of-game rules, new jobs) should have cost no
card time. `--gaps 1`, by the card's own clock, showed otherwise: with 30,000 games it stood still for 24% of the time at 100
nodes a move and 4 to 5% at 1,000, about the host's share. Copying the results out waited for the following chunk as well,
also from a non-blocking stream. Now `step_k` writes each result into pinned host memory and nothing is copied. 4,000 games, two
runs each:

| nodes a move | still, before | after | M nodes/s before | after |
|---|---|---|---|---|
| 100 | 18.6 / 17.8% | 0.35 / 0.26% | 7.18 / 7.26 | 8.78 / 8.78 |
| 1,000 | 2.2 / 4.0% | 0.11 / 0.08% | 9.01 / 8.80 | 9.19 / 9.19 |

With 30,000 games, two runs each in turn: 14.09 to 14.58 M nodes/s at 1,000 nodes (+3.5%), 12.32 to 12.43 at 5,000 (+1.0%).

`--threads N` spreads the work on the games over threads; after the fix it adds under 1% here. The games do not depend on N
(150 games and 90 training games, with 1 and 3 threads and with the program before). The host now asks for the end of a chunk
every 0.1 ms: under WSL the driver's own wait kept a whole core busy.

On a rented RTX 5090 (`cuda/pack/run-host.sh`, 110,000 games, two rounds; run by the coordinating session, whose figures these
are), M nodes/s: b465702 58.6 at 1,000 nodes and 66.1 at 5,000; 5fd0f66 63.7 and 82.2; b35dbad **111.0 and 95.6**, the same with
1 to 8 host threads.

### Is the net limited by memory traffic?

In part. `cuda/pack-nettest` times the net kernel alone on one real batch (8,041 requests of 25,152 games) with rows and
accumulators folded onto fewer addresses; every variant computes the same scores (`cuda/nettest.h`). GTX 1080 Ti, 150 W, four
runs each, `results/card-2026-12-24/nettest.txt`:

| places used by rows / accumulators | M evaluations/s | |
|---|---|---|
| 75 MB / 927 MB (as in the search) | 10.67 | |
| rows in 0.1 MB | 12.67 | 1.19x |
| accumulators in 0.6 MB | 12.12 | 1.14x |
| both | 15.63 | 1.46x |

Unfolded the kernel asks for 25 KB an evaluation beyond the layer weights, 267 GB/s, 75% of what plain random reads and
copies reach in the same program (358 GB/s). The rule set beforehand called for 1.5x to say "limited by bandwidth", so the answer
is: far memory costs about a third of the net's time, arithmetic and the caches the rest. Folding helps little (up to 1.06x) above the 2.75 MB of
level 2 cache. Hardware counters were not read, and the bytes are counted, not measured.

### What is left

The net is about half of the time and near its floor in rows; a narrower net is the larger lever (see the
widths above). In the search, what remains is each lane's own loads: table probe, frames pushed and popped, lists.
Not tried: leaving out the accumulator's write where a cutoff is expected (at most 2 to 3%, calculated).

## Memory a game: which bytes buy strength (25 December)

**Answer.** 700 KB a player instead of 2 MB loses nothing measurable at 50,000 nodes a move, 444 KB nothing measurable at 25,000. A tune's
game then takes about 1.65 or 1.1 MB instead of 4.1. The hash table is what must not shrink too far; the histories may.
How fast the card is with that many games is **still open** (below).

### Where the memory goes

A tune's game took 4.07 MB, 98% of it two players' tables; search state and accumulators are 83 KB together. A player, in the full mode, with
what is really used at 25,000 nodes a move (60 games of the engine; entries that are not zero):

| table | KB | entries | one search from empty | a whole game |
|---|---|---|---|---|
| hash | 1,024 | 65,536 | 6,600 | 306,000 different ones stored |
| continuation history | 576 | 294,912 | 880 | 12,700 |
| corrections | 259 | 131,072 + 1,536 | 680 | 24,400 |
| quiet history | 64 | 32,768 | 370 | 3,500 |
| counter moves | 16 | 8,192 | 160 | 2,000 |
| capture history | 9 | 4,608 | 170 | 820 |

### What was changed

- `tt8=SETS`: hash entries of 8 bytes, eight a set. They leave out the evaluation, which is a function of the position and is mostly in the
  evaluation cache; 21 bits of the key are kept besides the set's number, so about one probe in 260,000 that should miss meets a full set and
  finds a wrong entry. The table's move is only played if it is legal.
- `cont=14`: continuation history hashed into 16,384 entries; `corr=12`: correction tables of 4,096 entries. Both existed.
- `-DRG_SHARE`: one evaluation cache for both players of a game (same net only). Simulated on 60 games: 16,384 entries for both leave 0.50
  net evaluations a node, two caches of 2,048 leave 0.65 (corrected: first given as 0.166 and 0.216, each laptop thread's count divided by the
  nodes of all three; the ratio was right).

### Strength

Matches of the engine itself with changeable tables (`gamemem/lab.patch` and `gamemem/memlab.rs` on rustduck 1a657d23; three laptop
threads, 5 to 7 M nodes/s), equal nodes, 1,500 pairs fixed beforehand, against full tables with 16 MB of hash:

| player, KB | hash entries | nodes a move | Elo (95%) |
|---|---|---|---|
| 316 | 16,384 | 25,000 | -6.4 (-13.8 to +1.1) |
| 316 | 16,384 | 50,000 | **-10.3 (-17.2 to -3.5)** |
| 444 | 32,768 | 25,000 | -3.1 (-10.7 to +4.4) |
| 444 | 32,768 | 50,000 | -1.6 (-8.7 to +5.4) |
| 700 | 65,536 | 50,000 | -0.9 (-7.8 to +5.9) |

All have `cont=14 corr=12` and the other tables in full. Same openings at a node count: 444 minus 316 KB +3.2 +-10.0, 700 minus 316 KB
+9.4 +-9.5. Depth reached in fixed games (a cheap test, only for sorting) pointed the same way: at 50,000 nodes 16,384 entries cost 0.165
plies, 32,768 0.072, 1 MB of the engine's own entries 0.029, the smaller histories 0.03 or less, each +-0.03. Entries of one byte in the
histories, a counter move by piece and square, and no threat split cost 0.03 plies or less but save too little to be worth their code.

### On the card

GTX 1080 Ti, 25 December, 498616a: 3,900 of 3,900 searches (5,000 to 50,000 nodes, four sets of constants) equal the engine's with the same
tables, both places for tables and the shared cache in use; 40 of 40 whole games replayed by the engine are identical. 11,680 games of the
316 KB player fit beside each other, against 2,112.

**Speed at 25,000 nodes a move**, the tune's program, searches under way counted (`cuda/gamemem2.sh`, 71f7bca):

| tables a player | games | M nodes/s |
|---|---|---|
| full, 2 MB | 2,112 | 5.80 / 5.77 |
| 700 KB | 4,096 | 6.94 |
| 700 KB | 5,600 | **7.67** |
| 316 KB | 2,048 / 4,096 / 6,016 | 4.63 / 6.57 / 7.24 |
| 316 KB | 8,192 / 11,680 | 7.09 / 7.48 |

So smaller tables make a tune 1.32 times as fast, and more than about 6,000 games add almost nothing. An earlier run (`gamemem.txt`) counted finished
searches only and is of no use for speed; the forecast of 12.5 M was wrong. Why the speed levels off: "What limits the card" below.

A tune with more games at once also learns later: at 8 pairs a step and 6,000 games a step's result arrives about 375 steps after its values
were dealt. More pairs a step, or more steps, are needed to make use of the games.

## Spending a move's nodes better (25 December)

A search cut off at a fixed number of nodes throws its unfinished depth away. `soft=N` begins no new depth after N nodes; `rule=1` moves N
as the engine's clock does (more after a change of best move or a fall of the score, less for a stable move or one that took most of the
nodes). Both are exact against the engine (300 of 300 searches each on the CPU stand-in; on the card 2,300 of 2,300, and 100 of 100 whole games
with the rules on one side only, replayed by the engine). Equal average
nodes, against a hard limit:

| rules | nodes a move | average nodes, with against without | Elo (95%) | pairs |
|---|---|---|---|---|
| soft | 5,000 | 5,082 / 4,967 | +60.6 (+52.9 to +68.4) | 2,000 |
| both, against soft alone | 5,000 | 4,943 / 5,092 | +33.5 (+25.8 to +41.1) | 2,000 |
| both | 5,000 | 4,899 / 4,965 | **+102.0 (+94.0 to +110.1)** | 2,000 |
| both | 25,000 | 23,447 / 24,818 | **+73.9 (+64.9 to +83.0)** | 1,000 |
| both, **on the card**, 700 KB player | 5,000 | 4,979 / 4,967 | **+98.8 (+92.8 to +104.9)** | 3,000 |

Searches of uneven length cost the GTX 1080 Ti 4.5% of its nodes/s at 5,000 nodes (8.70 and 8.65 M without the rules, 8.29 and 8.28 with) and 3.3% at
25,000 (7.24 and 7.00, one run each), 5,600 games at once.

The laptop's 5,000-node players are the small ones (2,048 entries, no continuation history), the others the full ones with 1 MB. Limits: 0.715 (0.93 at 25,000)
of the nominal nodes, hard stop at 3.5 times. This is worth having for training games and for tests at fixed nodes. The engine gains
nothing on a clock, where it already does this.

### Constants for 5,000 nodes

27 constants tuned on the laptop at 5,000 nodes with both rules, the small player, 40,000 games (`gamemem/params27.txt`, result
`gamemem/spsa5k.txt`): against today's values **+18.1 (+12.7 to +23.4)**, 4,000 pairs, but with 5,154 against 4,954 nodes a move. The 4% more nodes
are worth about 9 Elo at our rate of 2.2 a per cent, so about +9 is left, an estimate. (The first run of this match was void: the program did
not read the unrounded values, both sides were equal, and it gave exactly 0.) A tune under these rules rewards spending more; it must
hold the average.

### Where to use the rules

| use | switch? | why, and what to report |
|---|---|---|
| training games | yes, once the card has passed `cuda/noderules.sh` | stronger play at the same cost. Labels of settled positions then come from fewer nodes than those of open ones; what that does to a net is not known. Record both limits and the average nodes a move (the file's header has the limits) |
| net against net | yes, the same rules on both sides | nearer to timed play. A net whose best move settles sooner spends less, so the averages can differ: report them, and set one side's limit so that they agree within 1% |
| search tests at fixed nodes | only where the change is not about the root, the window or the clock | such a change alters how nodes are spent as well as the play. Report both averages; compare only with matches under the same rules; timed games still decide |

Results with a hard limit and with rules must not be put in one table without saying so. The averages were kept equal by choosing the limit on the
engine beforehand, with the same player: 3,575 for the 5,000-node player with 700 KB gives 4,946 against 4,965 nodes a move (800 games).

## How many nodes a move does a test need? (25 December)

Parts of the search switched off, each against the whole search (1 MB of hash), next to the known results at 100,000 nodes (24 December,
1,000 games each, about +-12):

| left out | 5,000 nodes, 1,000 pairs | 25,000 nodes, 600 pairs | 100,000 nodes |
|---|---|---|---|
| singular extensions | -19.0 +-10.7 | -36.0 +-11.8 | -41 |
| corrections | -8.5 +-11.2 | -29.6 +-12.2 | -38 |
| null move | -6.9 +-10.9 | -24.4 +-11.9 | -31 |
| late move reductions | -45.6 +-11.1 | -66.2 +-12.2 | -53 +-16 |
| reverse futility | -117.0 +-12.3 | - | -84 |
| internal reduction | -13.7 +-11.0 | - | -11 |
| ProbCut | -0.9 +-10.8 | - | -8 |

At 25,000 nodes the four that were played agree with 100,000 within the errors. At 5,000 every sign is right, but what needs depth shows a fifth to a half
of its worth. These are large effects; small ones are not covered. The constants tuned this week against those before: -10.5 (-17.9 to -3.1) at 1,000
nodes, +0.3 (-6.1 to +6.7) at 5,000, -3.6 (-10.1 to +2.9) at 25,000, against +2.4 and +10.5 in timed games at 10+0.1 and 60+0.6. So a gain of this
size in long games does not show at 25,000 nodes with a hard limit; three of the 18 values concern the clock and cannot show at all. With the node
rules on for both sides: +2.7 (-3.3 to +8.7), 2,000 pairs on the same openings, but the new constants used 2.2% more nodes (23,745 against
23,237); the change from the hard limit is +6.3 +-8.7. That does not settle whether tuning games should use the rules.

### Proposed calibration on the card

**Question:** can nets trained on other data, where 1,000 nodes gave the wrong answer in 7 of 8 cases, be judged at 25,000? Four pairs of
`cuda/pairs.txt` with known results, 4,000 games each at 25,000 nodes (about +-7), the 444 KB player, openings used nowhere before:

| pair | known, at 200,000 nodes | card at 1,000 nodes |
|---|---|---|
| ownonly, h1536-s1 | -15.0 +-8.7 | +46 |
| t80only, h1536-s1 | -27.7 +-8.6 | -178 |
| schC, schB | +30.8 +-8.3 | in the 24 December run, not looked up here |
| s4-s2, h1536-s2 | +20.9 +-8.3 | +5.3 +-4.0 |

First 100 openings of a net against itself: must be exactly level. **Pass:** all four signs right, and each result within the two errors
together (about +-11) of the known one. If only `ownonly` or `t80only` fails, that pair again at 50,000. **Time:** 13 billion nodes a pair (3.2 M nodes a
game, from the laptop's games), so 36 minutes at 6 M nodes/s and 2.4 hours for all four; the speed is a guess until measured. Needed first:
the match program for several nets built with `-DRG_FIX_TT8`, and its check against the engine for each net.

## Larger ideas, sorted (25 December)

| idea | what is known | verdict |
|---|---|---|
| nodes where they matter (`soft`, `rule`) | +102 Elo at 5,000 nodes, +74 at 25,000 at equal average, matches | built; next the card |
| hash without evaluations, small histories | 2.7 to 3.9 times as many games (calculated), no measurable loss | built, exact on the card; speed open |
| larger evaluation cache, shared by the players | 23% fewer net evaluations (simulated); the net is about half of the time, so about 10% speed (calculated) | built, exact on the card; not timed alone |
| net 1,024 wide for training games | -32 Elo at equal nodes in our own matches against 1.22 times the speed, worth about +40 at 5,000 nodes (from 2.2 Elo a per cent) | about level; not worth a net |
| evaluations shared between games | no two games shared a position after 16 plies | ruled out |
| skipping the net where a cheap bound decides | tried on the card on 23 December, within 1% | ruled out |
| waiting positions sorted by king block; 4 to 6 bit weights | sorting tried, -1%; rows all in the cache would give 1.19 times for the net alone | ruled out as below 1.5 times |
| the idle player's tables in the host's memory | 700 KB a player, moved in and out once a move: about 0.7 GB/s at 12 M nodes/s and 25,000 nodes, halves the memory a game (calculated) | possible, only if more games turn out to help |
| search steps sorted by kind over lanes; a net for quiescence | not counted | open |

## Screening recipes at 25,000 nodes (rule fixed 25 December, 22:30 UTC, before the first game)

**Question.** At 1,000 nodes a move the card agreed with the CPU in only 1 of 8 comparisons of training data or recipes. Does it at 25,000? If so it can screen nets.

**What is played.** The same eight comparisons, the same net files (checked by hash). CPU results: 2,000 games each at 200,000 nodes. In this order:

| | A v B | CPU, Elo of A | at 1,000 nodes | hard limit | node rules |
|---|---|---|---|---|---|
| block 1 | len15 v l05 | +18.1 +-8.2 | +16.1 | first | second |
| | schC v schB | +30.8 +-8.3 | +54.1 | third | fourth |
| block 2 | sub102 v l05 | -19.5 +-8.3 | -37.3 | first | second |
| | t80only v h1536-s1 | -27.7 +-8.6 | -178.5 | third | |
| | schD v schA | +27.7 +-8.4 | +40.7 | fourth | |
| block 3 | ownonly v h1536-s1 | -15.0 +-8.7 | +45.7 | first | |
| | ws0 v l05 | -13.4 +-8.2 | -2.3 | second | fourth |
| | mixg15 v h1536-s1 | -5.6 +-8.1 | +6.7 | third | |

- **Hard limit** 25,000 nodes for both sides: the default, and the only mode the verdict counts.
- **Node rules** (finish the depth, and the clock-like rule: `soft=25250 rule=1`, at most 87,500), which gave the same average as the hard limit before. Four comparisons, chosen by the smallest CPU errors:
  len15, ws0, schC, sub102. mixg15 has the smallest error of all but is left out, because its CPU result does not exclude 0. Same openings as with the hard limit.
- **3,200 games** a match, about +-8. The CPU's own +-8 is the larger part of what is uncertain: with 10,000 games the simulated chance to pass is the same 99% if the card is right. All matches of
  10,000 games would take 14 hours instead of 5.
- Players: search of Rustduck ca0e1d1e, 444 KB of tables and a hash table of its own for each player (`tt8=4096 cont=14 corr=12`), kept through the game. Openings used nowhere before, others for each comparison.
- The cheaper net kernel (`NF_CHEAP`) refuses these nets: they have 16-bit rows, 32 neurons in the first small layer and a linear output. The general one is used, with the rows packed in ten bits.

**Counts as agreeing:** same sign, and the difference within the combined 95% error, sqrt(CPU error squared + card error squared). **Pass: 6 or more of 8** with the hard limit.
Also given: correlation about the origin and slope (CPU = slope x card, errors on both sides), signs right, average nodes of both sides (`cuda/screenfit.py`).

**By chance** (`cuda/screenfit.py --power 8`, simulated): if the card showed only its own noise 1.1 of 8 would agree, if it showed real but unrelated differences of the CPU's size 2.1; 6 or more in 0.0% and 0.5%.
If the card is right, 7.5 of 8 and 6 or more in 99%. If it shows two thirds of every difference, 6.3 and 77%.

**What cannot decide:** mixg15: the CPU result is compatible with 0, so a wrong sign there means nothing, and pure noise "agrees" half the time. ws0 and ownonly are weak: noise near 0 agrees in a third and a fifth of cases.
Three comparisons share l05 and three h1536-s1, so their errors are not independent. The two modes can only be told apart if they differ a lot: about 11 Elo a comparison, with four of them. The CPU results
come from an older engine at 200,000 nodes, and fixed nodes say nothing about speed.

**Exactness first** (`cuda/screen.sh`): 600 searches of the engine's own with each of the 12 nets (25,000 nodes hard, long games at 5,000, node rules), 80 whole games between two nets at 1,000 nodes
replayed by the engine, and a net against itself, exactly level. One difference and nothing is played. 24 games of every match are replayed as well while the next one runs; a match in which one differs does not count.

### Result (26 December, 02:58 to 08:15 UTC)

**6 of 8 agree with the hard limit: passed, exactly at the mark.** 7 of 8 signs are right (at 1,000 nodes 1 of 8 agreed). 3,200 games a match, `results/card-2026-12-26/screen.txt`.

| A v B | CPU | hard limit | node rules | agrees |
|---|---|---|---|---|
| len15 v l05 | +18.1 +-8.2 | +8.7 +-7.3 | +10.4 +-7.0 | yes, both |
| schC v schB | +30.8 +-8.3 | +27.4 +-8.0 | +39.7 +-7.3 | yes, both |
| sub102 v l05 | -19.5 +-8.3 | -29.5 +-7.6 | -23.1 +-6.9 | yes, both |
| schD v schA | +27.7 +-8.4 | +29.1 +-7.8 | | yes |
| ws0 v l05 | -13.4 +-8.2 | -3.9 +-7.3 | -5.2 +-7.2 | yes, both (the card does not exclude 0) |
| mixg15 v h1536-s1 | -5.6 +-8.1 | -2.8 +-7.4 | | yes, but neither excludes 0: no evidence |
| t80only v h1536-s1 | -27.7 +-8.6 | **-75.0 +-7.8** | | **no**: right sign, far too large |
| ownonly v h1536-s1 | -15.0 +-8.7 | **+5.6 +-7.7** | | **no**: wrong sign, not significant |

- Hard limit: correlation +0.81, CPU = 0.60 x card (0.50 to 0.71). Node rules: 4 of 4, +0.95, 0.88 (0.68 to 1.11). The hard limit agrees on the same four too, so this does not show that the rules are better.
- **Both misses are nets trained on other sources of data, the only two such pairs with a clear CPU result.** The five others that were clear all agree. That split was seen afterwards, not foretold.
  Both misses move towards the CPU with more nodes (t80only -178, -75, CPU -28; ownonly +46, +6, CPU -15), so more nodes might mend them; not tested.
- Average nodes: hard limit 24,793 to 24,841, sides within 0.05%. Node rules 26,087 to 26,869, 5 to 8% more than the hard limit, sides up to 2.7% apart (schC 26,153 v 26,869, and it won): the averages asked for were not quite met.
- Exact: 7,200 searches, 80 whole games before the matches and 24 of each match (288), all identical to the engine. At most 26 overflows a match of 3,200 games.
- 7.0 to 7.4 M nodes/s, 26 minutes a match, four at a time.

## What limits the card at 25,000 nodes a move (25 December)

`cuda/why.sh`, f0d05c5, GTX 1080 Ti at 150 W, always 6,016 games, 2 passes a launch, one thing changed at a time:

| changed | nodes a move | M nodes/s | evaluations a node | GB in use |
|---|---|---|---|---|
| small tables | 1,000 | 11.52 | 0.38 | 3.0 |
| small tables | 25,000 | 8.59 | 0.73 | 3.0 |
| 444 KB tables | 25,000 | 9.02 / 8.96 | 0.65 | 5.1 |
| and two players | 25,000 | 8.46 | 0.65 | 7.7 |
| and constants a game (a tune) | 25,000 | 8.38 | 0.64 | 7.7 |
| 444 KB, hash of 16 KB / 1 MB instead | 25,000 | 9.01 / 8.95 | 0.64 / 0.65 | 3.6 / 9.6 |
| 444 KB, evaluation cache of 16 / 256 KB instead of 64 | 25,000 | 8.27 / 9.51 | 0.76 / 0.58 | 4.8 / 6.2 |

So it is the net: deep searches ask for nearly twice as many evaluations a node. Memory in use makes no difference up to 9.6 GB. Two passes a launch
instead of six give about 13% more (measured on gpu-few-games).

**A tune's complete new setup** (`cuda/setup.sh`, 9dc601b): 444 KB a player, one evaluation cache for both, constants a game, 2 passes. Exact with and without
the node rules (4,700 of 4,700 searches; 200 of 200 whole games with the rules replayed by the engine). M nodes/s, searches under way counted:

| games | evaluation cache, entries | rules | 25,000 nodes | 50,000 nodes |
|---|---|---|---|---|
| 6,016 | 8,192 | off | 8.48 | |
| 4,096 / 6,016 / 7,552 | 32,768 | off | 8.16 / 9.40 / 9.03 | |
| 4,096 / **6,016** | **65,536** | off | 8.34 / **9.61, 9.60, 9.59** | 8.85 |
| 6,016 | 65,536 | on | 9.11 | 8.89 |
| 4,096 | 131,072 | off | 8.44 | |

That is 1.65 times the full tables with 2,112 games (5.80 and 5.77 at 25,000 nodes). `cuda/tune-next.sh` has the settings for the next tune and the reasons; it has not been
run. A simulation (`cuda/spsasim.py`) says that steps which arrive 6,016 games late do no harm at the usual step size.

**The hash table in the PC's memory** (`-DRG_HOST`, `cuda/host.sh`): exact (4,300 of 4,300 searches, 200 of 200 games) but 4.43 M nodes/s against 7.17 and
7.13 with 5,600 games, and the same 4.4 to 4.5 with 8,000 and 9,984: a fixed rate of about 6 million small reads a second on PCIe 3 x16. Not used.

**Helper lanes** on one position with one hash, their own histories, 5,000 nodes a lane (laptop): two lanes +109.7 (+100.6 to +118.9) against one, but
-109.6 against one lane with the same nodes in all; four +182.4 and -205.0. With shared histories +30.5 and +46.8. Not worth a lane.

**One hash for both players of a tune** hides what is tuned: singular extensions off cost 36.0 Elo at 25,000 nodes, with a shared table the same games
give +2.3 (-8.0 to +12.7). **Smaller still**, against the 140 KB player: 52 KB -10.1 (-14.2 to -6.1) at 1,000 nodes, -17.6 (-24.1 to -11.1) at 5,000.
Hash entries with a 14-bit key and scores in steps of 8: -7.6 (-15.3 to 0.0) at 25,000 against full tables, where whole entries gave -3.1.

## Self-play speed against a CPU (25 December)

M nodes/s for training games. Card: 2 passes, single runs of 40 to 60 s from openings, times 0.93, as whole games were about 7% slower in earlier runs
(`budgets.txt` has the raw figures and more sizes). CPU: Ryzen 5 9600X, 12 threads, `rustduck datagen` of ca0e1d1e, 50 s each, finished games only,
which makes it a few per cent low at 50,000 nodes.

| nodes a move | 1080 Ti, 2 MB, 4,320 games | 1080 Ti, 700 KB, 10,720 games | 1080 Ti, 140 KB, 38,240 games | 9600X, 16 MB / 1 MB of hash |
|---|---|---|---|---|
| 1,000 | - | - | 13.0 | - |
| 5,000 | - | 10.5 | 11.1 | 23.0 / 22.1 |
| 25,000 | 7.5 | 8.9 | - | 21.1 / 21.6 |
| 50,000 | 7.4 | 8.4 | - | 20.4 / 20.6 |

**RTX 5090, extrapolated,** except 95.6 at 5,000 and 111 at 1,000 nodes, measured with small tables and 110,000 games. Assumed: 31 GB for games; speed
grows as games / (games + H) with H between 8,000 and 18,300 (the latter fitted to 65,536 and 110,000 games on a rented card, the former a guess); it
falls with depth as on the 1080 Ti. Nothing is measured below 32,000 games.

| nodes a move | 2 MB, 14,700 games | 700 KB, 35,400 games | 444 KB and a 256 KB evaluation cache, 38,200 games |
|---|---|---|---|
| 5,000 | 50 to 66 | 73 to 84 | 75 to 85 |
| 25,000 | 42 to 57 | 63 to 71 | 64 to 72 |
| 50,000 | 40 to 53 | 59 to 67 | 60 to 68 |

## More decided games an hour (26 December)

Four changes outside the search. None alters a search's result.

### Ending games earlier: `--end WIN:PLIES:DRAW:PLIES:FROM`

A game is won when both players' last PLIES scores agree on WIN or more, drawn when the last PLIES are all within DRAW, not before FROM plies after the opening
(`EndRule` in `selfplay.h`). Without the option a tune keeps 1200:8:20:16:80 and matches of nets 1200:8 without draws. `--end-study RULE,RULE...` only counts what bolder rules
would have changed in the games being played; every match can pay for its own check that way.

Finished games replayed (results as the games really ended; the 45,665 games at 5,000 nodes had ended at 1,000 for 4 plies or as draws within 10 for 10 plies):

| rule | 5,000 nodes: plies kept | results changed in 10,000 | 25,000 and 50,000 nodes, 888 games: plies kept | changed |
|---|---|---|---|---|
| win 600 for 8 | 88.1% | 26 | 82.7% | 0 |
| win 600 for 4 | 85.6% | 30 | 80.5% | 0 |
| win 500 for 8 | 83.8% | 43 | 80.8% | 0 |
| win 400 for 8 | 77.8% | 122 | 78.4% | 0 |
| draw 20 for 16 from 80 | 98.4% | 4 | 97.7% | 0 |
| draw 20 for 16 from 60 | 97.5% | 9 | 96.7% | 0 |
| draw 20 for 8 from 60 | 93.1% | 53 | 93.9% | 11 |

600 of the 888 are the games that ended first in their matches, so too short; **the choice waits for the 25,000-node games of 26 December.** At most 30 of 10,000 results may change.

### Openings: `port/openings.cpp --search 20000 LOW HIGH`

Openings are chosen by the net alone (at most 80). Searched for 20,000 nodes, 7.7% turn out beyond 170. 10,860 pairs of the tune of 24 December, 50,000 nodes a move:

| size of the searched score | pairs | not level |
|---|---|---|
| 0 to 80 | 7,816 | 47.2% |
| 80 to 130 | 1,465 | 54.5% |
| 130 to 170 | 420 | 49.3% |
| 170 to 250 | 312 | 43.9% |
| 250 to 350 | 96 | 17.7% |
| beyond 350 | 742 | 1.2% |

So openings beyond 170 are left out: 8% more information a pair, about 5% more an hour, as such games are short. 60 to 140 would give some 15% more a pair than today by a simple model of wins and draws;
**not tested.**

### No idle lanes: `--matches FILE --follow 1`

The list of matches is read again whenever the last one has been dealt; new lines are played on the lanes that fall free. Last night's three blocks of 12,800 games ran at 7.0 to 7.4 M nodes/s, against 7.6 M while full.
A match cut short now reports the first pairs dealt up to the first unfinished one, a fair sample; games that finished are not, since short games finish first.

### A clock check before a warp's next pass: `--late CYCLES`

The step kernel waits for its slowest warp (36% longer than the mean at 2,112 games). A warp now begins another pass only while it is less than CYCLES into the launch. 0, the default, is as before. To be timed (`cuda/late.sh`).

### A test that stops early, with thousands of games in flight (not built)

The first games to finish are short and decided, so they are no fair sample, and a rule that looks at them may stop on it. The test we would use:

1. A match is dealt in **batches of 500 pairs**, fixed by their numbers in the opening file. Only whole batches count, whichever games end first.
2. Several matches are open at once, and each has at most one batch in play; lanes that fall free take the next batch of another match (`--follow`). Nothing waits and nothing is thrown away.
   With one open question alone this gains nothing: 5,504 games hold more than five batches.
3. After each batch: S = sum over the pairs of (Elo of the pair's score), LLR = 2 x 4 x S / 135 squared, for +4 against -4 Elo. 135 Elo is the spread of one pair here; it is measured anew from the match's own pairs.
   Stop at +2.94 or more (A is better) or -2.94 or less (B is better), else the next batch, at most 10. After 10 without a bound: undecided, the Elo is reported.
4. An Elo from a match that stopped early is too large in size on average; it is reported as such and not used in fits. Where the size matters (calibrations, slopes), a fixed number of pairs stays the rule.

Simulated (20,000 matches each): pairs needed on average against 5,000 fixed, and the share of wrong answers:

| true Elo | pairs | wrong sign | undecided |
|---|---|---|---|
| 0 | 3,156 | - | 25% |
| 2 | 2,785 | 11% | 16% |
| 4 | 2,090 | 2.4% | 3.6% |
| 8 | 1,200 | 0.1% | 0% |
| 15 | 709 | 0% | 0% |

## A cheaper net kernel (25 December)

At 25,000 nodes a move the net was about 55% of the card's kernel time. `cuda/net_cheap.h` returns the same scores with less traffic and arithmetic. **Build with
`-DNF_CHEAP=5`** (parts 1 and 4 below): 10.72 against 9.10 M nodes/s at 25,000 nodes a move, and training games at 5,000 nodes, with a larger evaluation cache as well, 15.05 against 11.37.

### On the card (GTX 1080 Ti, 150 W, 25 December)

All programs repeated every reference search (3,000 of this player, 1,728 of the engine's own with full tables) and 512 whole games exactly. `cuda/cheap.sh` and `cuda/cheap2.sh`, rules fixed beforehand,
`results/card-2026-12-25/`. 6,016 games at 25,000 nodes a move, 444 KB player, M nodes/s, two rounds:

| parts | M nodes/s | |
|---|---|---|
| none (before) | 9.17 / 9.11 | |
| 1: only what the net has | 10.37 / 10.32 | +13% |
| **1 and 4: packed too** | **10.76 / 10.71** | +17%; three times in turn later: 10.72, 10.73, 10.73 against 9.10 each, **+17.8%** |
| 1, 2 and 4: and the parent's accumulator instead of every node's | 10.21 / 10.18 | |
| all four | 9.96 / 9.95 | |
| all, at least 20 warps on a processor | 8.94 / 8.93 | |
| all, at least 24 | 7.83 / 7.83 | |

The parent rule was the largest gain on the Mac and loses 5% here, although it writes a quarter as many accumulators: this card is held back less by memory traffic, and the rule costs it instructions. More warps
at the price of spilled registers lose clearly. The time of the net's kernel fell from 11.5 to 9.5 s in runs of equal length in which more nodes were done.

**Training games**, small player, whole games (`--resume`), 5,000 nodes a move; screened once each, M nodes/s:

| evaluation cache a game | games | 2 passes | 1 pass |
|---|---|---|---|
| 64 KB | 30,016 | 14.19 | 14.72 |
| **128 KB** | 27,520 | 14.62 | **14.99** |
| 256 KB | 20,000 | 14.41 | 14.51 |

The best against the program before (16 KB, 30,016 games, 1 pass), three times in turn: **15.05, 15.05, 15.04 against 11.38, 11.37, 11.37, +32%**. Evaluations a node fall from 0.50 to 0.39. About 1 GB of the card stays free. The
12.4 to 12.6 published for the old program were not reached today; the search and the net have changed since, and the timing here begins after 16 s. At 1,000 nodes the same setting gave 16.3 (one run of 12 s;
the old program 13.7 with 2 passes in the other script).

**A tune's program**, with 512 KB of evaluation cache for both players and 5,504 games: 9.93 at 25,000 nodes a move and 9.61 at 50,000 (one run each), against 8.49 at 25,000 for the old one with 64 KB and 6,016 games.

### What helped on Apple's GPU, and here

| change | Metal, time of the net kernel | on the card |
|---|---|---|
| only what the shipped net has: 16 neurons in the first small layer, no linear output | had it from the start | **part 1.** The kernel still fetched 6 KB of output weights that are all zero, and twice the first layer's weights: 2,700 instructions become 1,950 |
| a node does not keep its accumulator; the parent's is kept when a second child asks; far positions by king block | -14 and -4% | **part 2** |
| accumulators in 11, 11 and 10 bits | -11% | **part 4.** Costs arithmetic, of which the card, at its power limit, has less to spare than the Mac |
| the list of non-zero inputs from a mask | +7% speed of the kernel with all memory traffic taken away | **part 8** |
| no arrays that end in memory | -5% | does not apply: nvcc keeps them in registers |

New here: the kernel uses 162 registers, so 12 warps fit a processor at once. The new one uses about 135, and `-DNF_BLOCKS=5` or 6 makes the compiler stay at 96 or 80 at the price
of some spilling (20 or 24 warps). The card says no to that (above).

### Counted

`port/netcount.cpp` on 2.2 million evaluations that the Metal program asked for (96 games, 25,000 nodes a move, the 444 KB player, 64 KB of evaluation cache; first 20,000 a game
left out). An evaluation, both sides together:

| rule | rows | sides written | KB of rows, read, written | all, KB | all with 11 bits |
|---|---|---|---|---|---|
| every accumulator kept, 4 + 2 places (today) | 7.76 | 2.00 | 11.6, 5.2, 6.0 | 22.9 | 19.1 |
| the same, 4 + 8 places by king block | 6.96 | 2.00 | 10.4, 5.5, 6.0 | 22.0 | 18.1 |
| the CPU's guess (kept if the last one at this ply was of use), 4 + 8 | 7.96 | 0.70 | 11.9, 5.4, 2.1 | 19.4 | 16.9 |
| **parent kept for the second child, 4 + 8** | 7.72 | 0.50 | 11.6, 5.4, 1.5 | 18.4 | **16.2** |
| guess and parent together, 4 + 8 | 7.10 | 0.83 | 10.7, 5.5, 2.5 | 18.6 | 16.0 |

So 29% fewer bytes, nearly all of it writes. The guess alone saves less; with the parent rule it adds nothing worth its code. The output weights (6 KB) and half of the first layer's, which mostly came
from the caches, are saved on top.

- **Evaluation cache**, evaluations a node at 25,000 nodes on the Mac: 0.52 with 64 KB a game, 0.44 with 256 KB, 0.41 with 1 MB. The last step costs 768 KB a game for 7%.
- **The same position asked for by two games at once**: none in 2.2 million (96 games). A run of 4,096 games showed 0.8%, about what games that were dealt the same starting point explain. Nothing to gain.
- What evaluations are for: 48% quiescence, 32% main search, 20% the decision how far to reduce a move.

### Exactness

`port/netwarp.cpp` runs the card's kernel on the CPU, 32 coroutines a warp, on evaluations of a real run with every game's accumulators kept as on the card, and compares each score with a plain
sum: 120,000 of 120,000 equal for all four parts, 60,000 of 60,000 for each of the smaller sets. The searches and games repeated on the card are listed above.

### What another net could save on a GPU (rough, nothing built)

Taken at 55% of the time for the net; strength is another matter and would need matches.

| net | what gets cheaper | speed of the whole, guessed |
|---|---|---|
| a small second net for quiescence (say 256 wide, own accumulators) | 48% of evaluations at perhaps a quarter of the cost | +20 to 25% |
| 1,024 wide instead of 1,536 | rows and accumulators by a third | +15 to 20% (measured earlier with another program: 1.22 times, and -32 Elo at equal nodes) |
| 512 wide | by two thirds | +35% at most (1.35 times measured then) |
| half as many non-zero inputs after the first layer (83 of 768 a side now) | the first small layer's weights, which come from the caches | +2 to 4% |
| fewer king blocks or bands (fewer sides built from nothing, 1.6 of 7.7 rows) | rows | +3 to 5% |
| rows that fit 6 bits | rows by a quarter, more arithmetic | 0 to +5% |

## Processors with parts, several games a warp (26 December)

**A new net needs no card code of its own since 29 December: [`cuda/NETCARD.md`](cuda/NETCARD.md).**

**Since 27 December this is the program to use for everything** (tune, matches of nets, training data at 5,000 nodes): speeds, checks, settings and the rule for ending won games early are in [`cuda/WARP.md`](cuda/WARP.md), "Release 1.1's search". Settings: `--parts 13:5 --slice 25000`
at 25,000 nodes, `--parts 12:6 --slice 25000 --lanes 10240` with `eval=15` for the small player at 5,000. The table of "What a change costs" below is of 26 December.

**On an RTX 5090** (rented, 25,000 nodes a move): 123 M nodes/s in a tune against 69 for today's program, 122 with one player against 107. Not timed in turn; conditions, energy
and why it first crashed there: [`cuda/WARP.md`](cuda/WARP.md), "On an RTX 5090".

**Answer.** A second engine for the card, begun as one game a warp, does 13.85 M nodes/s at 25,000 nodes a move (444 KB player, 6,144 games) against 12.68 of the program above at its best (12,288 games, 256 KB of evaluation
cache), 9% more at the same 150 W. With 2 MB tables it does 11.6 against 7.1 at 2,112 games. Training games of the small player at 5,000 nodes are level. Same searches and whole games, exactly. (A first
report said 21%: it compared with 5,504 games, where the older program does 11.4. And a window must be as long as a move of every game, 24 s at 12,288 games: the start of a search is cheaper, and shorter windows gave
the older program 13.1.)

**How it works** (`port/rd_warp.h`, `cuda/warp.h`, `cuda/net_warp.h`, built with `-DRG_WARPGAME -DNF_CHEAP=1 -DW_GROUPS=16 -DW_MGROUPS=8`, run with `--parts 13:5` or `--parts auto`)

- One kernel of 15 million clock cycles instead of rounds of a step kernel and a net kernel. There are more games than places; games wait in rings.
- A processor has a part: 13 of 28 only run the net (32 threads an evaluation), 5 only make move lists, exchange values and quiet scores (4 threads a game), 10 walk the trees (2 threads a game). A game whose next step
  belongs to another part is written back (330 bytes) and joins that part's ring.
- The open node stands once a game in shared memory. Loads of a step are asked for together, a word a thread. 16 warps of 128 registers fit a processor.

**Why.** Code. The kernel's usual path is about 8,800 instructions, 94 KB. In a test kernel (`cuda/warp-tests/jump.cu`) blocks of code visited in random order cost 16 warps nine times as many cycles once
they no longer fit the instruction cache, from about 2,400 instructions on. With every warp in another place of the program a node took 8,000 cycles of a processor. Parts keep each processor's code small; several games a warp
let one fetched instruction serve more of them.

### The way there

444 KB player, 25,000 nodes, M nodes/s, single runs of 8 to 24 s, whole games, best split tried:

| step | games | M nodes/s |
|---|---|---|
| one game a warp, one kernel for all | 1,024 | 6.45 |
| net evaluation with fewer waits in a row and fewer registers | 1,536 | 6.96 |
| processors with parts | 1,536 | 7.27 |
| the usual steps in a straight line, one place that writes the hash table | 1,536 | 7.77 |
| 2 / 4 games a warp on the walkers | 1,536 / 3,072 | 9.04 / 9.88 |
| smaller open state; 4 / 8 / 16 games a warp | 3,072 / 4,096 / 6,144 | 10.24 / 11.35 / 12.46 |
| 4 / 8 games a warp where moves are made | 6,144 | 13.19 / 13.80 |

### What did not help

| idea | result |
|---|---|
| warps of a processor in step, a barrier at every phase, teams of 4 / 8 | 5.88 / 5.12 against 6.3 to 6.45 |
| the net's list of inputs from a bit mask | -10% |
| 16 kept accumulators a game instead of 8 | -2% |
| 96 registers and more warps | 3.3 against 9.9 (spills) |
| the walkers' round in two halves with a refill each | -3%, though 56 instead of 49% of the threads work |
| the key's numbers from a table | +0.5%; line masks from a table: nothing |
| all six biases of the net asked for at once, the card's saturating conversion | nothing where the net was not the limit |
| this net evaluation in the older program | 0 to +0.5% at 5,504 games, 0 to +0.8% at 1,024 |
| accumulators packed to 11 and 10 bits | -8% (12.53 against 13.58 / 13.60) |
| three or four rows of the net a wait instead of two | -3 to -4% |
| the root's steps on the move side, out of the walkers' code | nothing at 25,000 nodes (13.45 against 13.53), -6% at 5,000 (15.5 against 16.4) |

**Small changes can cost much.** A counter behind the walkers' loop took the engine from 13.5 to 10.5 M nodes/s together with a changed net loop; each alone was hard to see in the compiled code. A game that found no work went round the loop
by itself, and the compiler decides whether it then meets the others again. Now all games of a warp make one common round (`warp_play`). Time every change by itself, against the build before it, at a fixed split.

### The split, and few games

`--parts auto` starts at 13:5 of 28 and moves a processor from the part that waits to the one that is short. For few games, fewer games a warp are better; 2 MB tables, 25,000 nodes, M nodes/s, single runs:

| games | games a warp: 16 and 8 | 8 and 4 | 4 and 2 | 2 and 1 | 1, no parts | older program |
|---|---|---|---|---|---|---|
| 512 | 5.15 | 5.64 | 6.21 | 6.82 | **7.16** | 2.28 |
| 1,024 | 6.98 | 7.55 | **8.48** | 7.67 | 7.21 | 4.09 |
| 2,112 | 10.13 | **11.58** | 9.69 | 7.67 | 7.35 | 7.09 |

(walkers and makers of moves; `W_GROUPS` and `W_MGROUPS`). The column without parts is an earlier build.

### Energy

At 150 W the card lowers its clock (1,620 to 1,650 MHz here, 1,820 to 1,860 with the older program, 1,940 at most), so the winner is who spends least a node: about 93,000 nodes a joule against 85,000. Measured with
`cuda/warp-tests/power2.cu`: an instruction costs about 0.23 nJ with one thread and 0.4 with 32, a byte from far memory 0.14, from level 2 0.06.

### What it does not do

Late results cost a tune nothing measurable (`cuda/spsasim.py`'s model, 0 to 5,504 games in flight, 12,000 and 24,000 games), so fewer games in flight are no argument by themselves.

### What a change of the search costs now, and what retires the older program

Shared by both: board, exchange evaluation, tables, histories, constants, net files, games, tune, training data (about 5,000 lines). Of its own the new engine has 790 lines of steps and 900 of helpers, the older one 1,040 lines of
steps. A changed constant or table is one change. A changed rule is written in both, and each needs the reference searches (a minute on the card) and 256 whole games; about an hour more a change while both live.

| job | state in the new engine |
|---|---|
| tune, match of two sets of constants | exact: 2,600 searches and 256 whole games; 14.0 / 12.8 / 11.6 M nodes/s at 25,000 / 50,000 / 100,000 nodes against 10.7 / 9.9 / 9.4, both with 5,504 games; the older program's best number is not known |
| games of one player, `--games`, `--resume` | exact: 512 whole games |
| training games, `--datagen` | the same loop; being measured |
| net against net, `--matches` | nets of different king layouts are read, not yet tested |
| two players with other tables (`RG_DUEL`), the hash in the PC's memory (`RG_HOST`, `RG_FAR`), a player's cuts (`lazy`, `qcap`) | not there; the first is used for table studies only |
