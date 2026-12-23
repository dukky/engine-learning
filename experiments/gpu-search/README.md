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
up to 140 ms long: too long for the owner's screen, to be shortened with smaller
chunks. Perft is the best case for a GPU (no divergence in tree shape beyond
subtree size); search will be worse.

## Not yet done

Steps 2 (evaluation), 3 (search), 4 (strength and games/hour), sustained timing.
