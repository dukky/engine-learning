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


### Steps 2-3: evaluation and search (`search.h`, `search_main.mm`)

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
  however few lanes it has. Getting under 30 ms needs resumable lanes (state kept in device memory, a slice of
  nodes per dispatch). NOT yet built; today's search timings use dispatches longer than the 30 ms target.

## Not yet done

Resumable slices (short command buffers), divergence remedies, sustained/interleaved timing, steps 4a-4c
(games per hour, strength match, net cost estimate).
