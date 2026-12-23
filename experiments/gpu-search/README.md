# gpu-search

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

Next measure completed games per hour with a larger pool of simultaneous games,
a fixed seed, both execution orders and the same node and ply budgets. Record
the share of capped games and completed search depth as well as throughput.
A strength test against an external opponent needs a playable evaluator.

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
