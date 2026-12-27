# One set of search rules for the CPU and the graphics card

The engine's whole search is one file of ordinary recursive Rust, [`rules/rustduck.rs`](rules/rustduck.rs), a copy of `src/shared/rules.rs` in the engine (rustduck, branch `shared-rules-1227`). rustc compiles it as it is. `rulec.py` turns the same text
into the program that plays thousands of games on a graphics card. How a change is made, what is checked by itself and what still has to be written by hand: [`CHANGING.md`](CHANGING.md).

## What is here

| File | What it is |
|---|---|
| `rules/rustduck.rs`, `rules/options.txt` | The rules and the options' values, taken from the engine by `sync.py`; `rules/card.txt` names the options every game may have its own value of |
| `rules/toy.rs` | A small search with the same features, for testing the tool |
| `ops.txt` | What the rules may ask the runtime for: which of it is a shared step, which part of the card does it, what the card leaves out |
| `rules_subset.py` | Its parser, and by itself a check that a file stays inside the subset; the engine has the same file in its CI |
| `rulec.py` | The compiler: Rust subset in; recursive C++, a state machine and the staged form out. Python's standard library only |
| `rt.h`, `step.h` | Runtime of the state machine: a thread a game (program 1 of `../gpu-search`) |
| `rt_warp.h`, `patch_staged.py` | Runtime of the staged form: several threads a game, processors with a part each (program 2), and the script that puts the generated steps into that program |
| `check.cpp`, `rules_check.sh` | Recursion against state machine against the engine, one game at a time; every narrow register watched |
| `check_engine.sh` | Does the card's search play like this engine? Fails if not |
| `order.cpp`, `order2.cpp`, `orders/` | The order of the steps, chosen from a recorded search |
| `builds.sh`, `turn2.sh`, `stand.sh` | Card builds, a turn on the card, the CPU stand-in |

## How it works

1. **What the card leaves out goes first.** Questions the card always answers with no (`never` in `ops.txt`: stopping, endgame tables, the tests' recorder) and options with a fixed value are worked out, and everything that hangs on them disappears: of about 80 options the 14 a tune moves are left.
2. **Cut.** Each function is cut wherever a game may have to wait: at a call of the search, a net evaluation and each shared step (making a move, picking one, generation, exchange values, table lookups). The pieces are the states.
3. **What must be kept.** Liveness analysis finds the variables needed after a stop. Variables never needed at the same time share a place. A call saves the node's frame (96 bytes, 112 by hand), a call in the last position saves nothing.
4. **The staged form.** The same states, but some processors only evaluate the net, some only make lists, the rest walk the trees. Which part does a piece of the rules is chosen so that games change hands as seldom as possible, about twice a node. The open node stands in shared memory; a step reads what it needs, waits for the
   game's other threads and writes back what is still wanted behind it. A loop over moves whose histories change is shared out to the threads.
5. **The order of the steps** never changes a result, only speed.

@@RESULTS@@

## How numbers are kept

The engine and the recursive form hold everything in 32 bits, the card in as few bytes as `ops.txt` says. A build with `-DGEN_CHECKED` stops when a register is given a value it cannot hold; `rules_check.sh` runs it over every reference set and with option values at the ends of a tune's ranges. The tightest value
is the futility bound: at most 30,767 of 32,767 for any tune. `check.cpp` works that out from the ranges at each start and refuses if they are widened too far.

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
- A search that ends because it has reached the last depth is rare, and the first staged version handed such games round for ever. Reference sets must contain them (`k2k` does).
- The generator of moves is large: called at two places it is compiled twice: 1,600 instructions more in the kernel.
- Endgame-table checks can agree because no tables were found. Ask both engines for the number of files and a known answer.
- A wrong order of the steps is exact and slow.
