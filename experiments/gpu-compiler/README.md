# One set of search rules for the CPU and the graphics card

*Feasibility test, 27 December 2026. Question: can a chess engine's ordinary recursive search be written once and turned by a small tool into the form that plays
tens of thousands of games on a graphics card? The hand-written program to compare with is program 1 of [`../gpu-search`](../gpu-search), at release 1.1's search.*

## What is here

| File | What it is |
|---|---|
| `rules/rustduck.rs` | Release 1.1's whole search as plain recursive Rust: root, main search, quiescence, about 340 lines |
| `rules/toy.rs` | A small search with the same features, for testing the tool |
| `ops.txt` | What the rules may ask the runtime for, and which of it is a shared step |
| `rulec.py` | The tool: Rust subset in, recursive C++ and the state machine out. Python's standard library only |
| `rt.h`, `step.h` | The card's runtime under the rules; board, move generation, tables, net and games are those of `../gpu-search` |
| `order.cpp`, `order.py` | Choose the order of the steps from a recorded search |
| `check.cpp` | Recursion against state machine against the engine's results, one game at a time |
| `patch_program.py`, `build.sh`, `turn1.sh` | The games' program with the generated search in it; builds; a turn on the card |
| `engine/` | The same rules file inside the Rust engine: a runtime of the engine's own parts, and the script that puts both into a checkout |

## How it works

1. **The rules are Rust.** rustc compiles the file as it is, inside the engine. The subset: `let`, `if`, `loop`, `while`, `for` without calls to the search, early returns,
   calls of the search as `x = f(..)`, `x = -f(..)` or `return f(..)`, and `s.something(..)` for everything about boards, moves and tables.
2. **Cut.** The tool cuts each function wherever a game may have to wait: at a call of the search, a net evaluation, and each *shared step* (`meet` and `wide` in `ops.txt`:
   making a move, picking one, generation, exchange values, table lookups). The pieces are the states.
3. **Shared steps** are the point that matters. Wherever the rules ask for a move to be made, the games go to one and the same step and come back to their own place. So 32 games of a
   warp work together although they stand in different functions.
4. **What must be kept.** Ordinary liveness analysis finds the variables needed after a stop. Variables never needed at the same time share a place. A call saves
   the node's variables in a frame, a call in the last position (`return quiescence(..)`) saves nothing.
5. **The order of the steps.** In a pass every step stands once, some twice. A recorded search is replayed under a simple model of the card and the order with the least
   expected time is looked for. This matters a lot: 13.2 million nodes a second with a first, simple order, 16.9 with a better one. A more detailed model of the
   card's costs gave worse orders (15.3), so candidates have to be timed.

Rustduck's rules give 83 states (68 pieces of the rules, 13 shared steps, waiting and returning) and a frame of 88 bytes, against 112 by hand. The frame hardly decides how many
games fit: a game takes 250 to 350 KB, nearly all tables and the net's sums.

## Results

**Exact.** Move, score, depth and nodes, against searches made by the engine itself: the state machine on the GTX 1080 Ti 2,000 of 2,000 for the small player and 2,000 of 2,000 for the
444 KB player, 5,000 nodes each. An early version also passed 2,000 of 2,000 on a CPU with 32 threads a warp in shuffled order, as did the toy search.

**Speed on the card,** GTX 1080 Ti, 150 W, whole games, million nodes a second, same games, tables and net kernel, three rounds in turn:

| Job | Hand-written | Generated, final rules | |
|---|---|---|---|
| 5,000 nodes a move, small player, 27,520 games | 16.41, 16.41, 16.41 | 16.22, 16.23, 16.24 | 99% |
| 25,000 nodes, 444 KB player, 12,288 games | 12.80, 12.80, 12.80 | 12.68, 12.68, 12.68 | 99% |

- An earlier version of the rules, before they were rearranged to suit the CPU engine as well, did 16.74 to 16.75 (102%) in the same rounds. Which of the changes costs the 3% was not looked for.
- At 25,000 nodes the card has a faster hand-written program, with stages and waiting lines (program 2, 13.8 on other days). The tool does not write that form; the generated program is at about 92% of it.
- Not generated and not tried: tunes with values of their own a game, training data runs, newer cards.
- The orders of the final programs are in `orders/`.

**In the engine.** `engine/apply.py` puts the rules file into a checkout of release 1.1, where rustc compiles it as it is, with `engine/runtime.rs` (about 400 lines) between it and the engine's own board,
picker, tables, prefetches and net. The engine's root stays. Same tree: 2,279,351 nodes at `bench 14` and 8,118,765 at `bench 17` in both forms. Cycles on one core of a Ryzen 5 9600X, `bench 13`:

| Comparison | Pairs | Cycles, second against first |
|---|---:|---|
| Engine's own search, shared rules | 500 | +0.2% (-0.4 to +0.9) |
| Control: the engine against a copy of itself | 300 | +0.8% (0.0 to +1.5) |

So no loss can be seen, and one of more than about 0.9% is unlikely; the machine was busy with other work, which limits the precision. Two versions before it measured +0.7% (0.0 to +1.4) and +0.8% (+0.3 to +1.4);
what followed was marking rare paths and copying the undo record in parts. Only this processor, with AVX-512, was tried: no older x86, no Apple chip. Endgame tables are left out of the shared rules,
threads and the engine's tests were not run with them, and options that are off by default are not in them.

## Languages and tools looked at

- **C++20 coroutines:** not on the card. nvcc 12.8 says "device code does not support coroutines", and NVIDIA's guide lists them as unsupported in device code. Their frame would also be
  one block of memory a game, chosen by the compiler, and nothing would bring games together at shared steps.
- **Program-counter autobatching** ([arXiv 1910.11141](https://arxiv.org/abs/1910.11141)): the nearest relative, a program point for each member of a batch, recursion included. It runs on Python array
  programs. Only the abstract was read.
- **VectorVisor** ([USENIX ATC 23](https://www.usenix.org/conference/atc23/presentation/ginzburg)): translates whole CPU programs (WebAssembly) to the card and can pause and resume them. General, but it knows nothing of
  shared steps or of a team of threads helping with a move list. Not tried.
- **cuda-oxide** (NVIDIA, Rust kernels): could replace the C++ that the tool writes, not the cutting. No statement on suspending a function was found. Not tried.
- **A Rust macro** could do the same as `rulec.py`; a separate tool is easier to test and leaves the engine without a build step.

## What another engine would have to supply

1. Its rules in the subset above, with all state in named variables or behind `s.`.
2. The things behind `s.` for its own search: which histories exist, their sizes, how moves are scored, what the hash table keeps. `rt.h` is Rustduck's set, about 500 lines, on about 1,500 more in
   `../gpu-search` that are chess and not Rustduck.
3. A net kernel for its net. The present one is written for one shape.
4. Reference searches with small tables, move, score, depth and nodes, to compare with.

**What fits badly:** tables of many megabytes a game (large continuation histories, big shared hash tables); pointers from one node into another's stack ("the entry two plies before");
several threads on one tree; endgame tables on disk; anything decided by the clock inside the search; a net whose inputs need attack maps for every position. The first two can mostly be
written differently, with other results or some loss of strength.

## Traps

- One wrong value handed to a step showed in 10 of 2,000 searches only. Small tests are not enough.
- Variables sharing a place need a rule for those the runtime itself keeps (the ply).
- A wrong order of the steps is exact and slow. Always run `order.cpp` after changing the rules.
