# One set of search rules for the CPU and the graphics card

The engine's whole search is one file of ordinary recursive Rust, [`rules/rustduck.rs`](rules/rustduck.rs), a copy of `src/shared/rules.rs` in the engine (rustduck, branch `shared-rules-1227`). rustc compiles it as it is. `rulec.py` turns the same text
into the program that plays thousands of games on a graphics card. How a change is made, what is checked by itself and what still has to be written by hand: [`CHANGING.md`](CHANGING.md).

## What is here

| File | What it is |
|---|---|
| `rules/rustduck.rs`, `rules/options.txt` | The rules and the options' values, taken from the engine by `sync.py`; `rules/card.txt` names the options every game may have its own value of |
| `rules/mini.rs` | The smallest search worth showing: plain alpha-beta with quiescence, 66 lines. 29 December: recursion and state machine alike in 1,536 of 1,536 searches of 1,000 and 5,000 nodes (`build.sh check mini`; on a CPU, not on the card). An empty move list must be dealt with before `pick`: without that line the two forms went different ways |
| `rules/toy.rs` | A small search with the same features, for testing the tool. **Out of date:** it does not follow today's `ops.txt` |
| `ops.txt` | What the rules may ask the runtime for: which of it is a shared step, which part of the card does it, what the card leaves out |
| `rules_subset.py` | Its parser, and by itself a check that a file stays inside the subset; the engine has the same file in its CI |
| `rulec.py` | The compiler: Rust subset in; recursive C++, a state machine and the staged form out. Python's standard library only |
| `rt.h`, `step.h` | Runtime of the state machine: a thread a game (program 1 of `../gpu-search`) |
| `rt_warp.h`, `patch_staged.py` | Runtime of the staged form: several threads a game, processors with a part each (program 2), and the script that puts the generated steps into that program |
| `check.cpp`, `rules_check.sh` | Recursion against state machine against the engine, one game at a time; every narrow register watched |
| `check_engine.sh` | Does the card's search play like this engine? Fails if not |
| `order.cpp`, `order2.cpp`, `orders/` | The order of the steps, chosen from a recorded search |
| `builds.sh`, `turn2.sh`, `stand.sh` | Card builds, a turn on the card, the CPU stand-in |
| `stepcount.py` | Instructions a node of each step, from `nvdisasm` with line numbers and a profile |
| `../gpu-search/cuda/pack-rules/` | A pack that compares both programs on a rented RTX 5090 |

## How it works

1. **What the card leaves out goes first.** Questions the card always answers with no (`never` in `ops.txt`: stopping, endgame tables, the tests' recorder) and options with a fixed value are worked out, and everything that hangs on them disappears: of about 80 options the 14 a tune moves are left.
2. **Cut.** Each function is cut wherever a game may have to wait: at a call of the search, a net evaluation and each shared step (making a move, picking one, generation, exchange values, table lookups). The pieces are the states.
3. **What must be kept.** Liveness analysis finds the variables needed after a stop. Variables never needed at the same time share a place. A call saves the node's frame (96 bytes, 112 by hand), a call in the last position saves nothing.
4. **The staged form.** The same states, but some processors only evaluate the net, some only make lists, the rest walk the trees. Which part does a piece of the rules is chosen so that games change hands as seldom as possible, about twice a node. The open node stands in shared memory; a step reads what it needs, waits for the
   game's other threads and writes back what is still wanted behind it. A loop over moves whose histories change is shared out to the threads.
5. **The order of the steps** never changes a result, only speed.

## Results, 28 December 2026

**The same search.** Engine 8e1c41f3 (rustduck, `shared-rules-1227`, version 1.1.0) against the card's program on the CPU stand-in, threads apart and in shuffled order: 2,500 searches at 5,000 nodes, with 8 sets of option values among them, and
500 whole games of a tune, all alike. An earlier commit of the same rules: 2,000 searches at 25,000 nodes for each player. On the card itself: 2,000 searches at 5,000 nodes for each player, 1,000 with option values. Whole games and 25,000-node searches were not compared on the card.

**Speed on a GTX 1080 Ti at 150 W** (million nodes a second, each at its best split, net : moves; one player and small player from two or three turns):

| job | generated | by hand | |
|---|---|---|---|
| one player, 25,000 nodes, 7,168 games, 13:5 (2 runs and 5) | 14.34 | 14.96 | 95.8% |
| small player, 5,000 nodes, 10,240 games, 13:5 and 12:6 (1 and 3) | 16.57 | 17.43 | 95.1% |
| a tune, 25,000 nodes, 6,144 games, 13:5 (1 and 3) | 13.42 | 14.02 | 95.7% |

In a second comparison, the rehearsal of `../gpu-search/cuda/pack-rules`, each program found its split by itself (two rounds in turn): 96.3%, 100.6% and 96.9%, and 92.1% at 1,000 nodes a move. The hand-written program was one processor off its best there, so
the table above is the fairer one. With the small player the generated program did 16.5 at 13:5, against 17.4 by hand at 12:6.

The aim was 97%. What was tried, and what it was worth:

- **The order of the steps:** the first staged form had 80%, 91% and 82%; an order from recorded searches (`order2`) gave most of the rest. Five more orders are within 0.7% of each other.
- **Splits of the processors:** 13:5 (net : moves) is best at 25,000 nodes for both; at 5,000 the generated program wants 13:5, the hand-written one 12:6; one processor more or less costs 1 to 21%.
- **Small pieces of rules taken off the makers of moves** (`--dear`): at most half a percent. The profile had suggested more.
- **Fewer, larger steps** (28 December, evening; the code is in commit 980d6ef). What follows a shared step done with it, and steps that get over 90% of their games from one other folded into that one, the order chosen anew: 21.8 steps a node became about 12, and the speed fell by 1 to 2% at
  25,000 nodes and 1 to 3% at 5,000; folding still more cost 5 to 7%. The static evaluation done on the spot instead of as a shared step: 2 to 4% slower at the same split.
- **Rare steps in a function of their own** (same commit): 2 to 3% slower at 25,000 nodes, 6% at 5,000, 3% in a tune, and hardly fewer registers spilled (310 bytes instead of 330).
- **Rare steps last, larger groups of steps:** nothing beyond the noise. **Copying more or less code into the steps** (`--dup`) has not been tested fairly: it changes which steps there are, and the order was not chosen again.

It is not the amount of work. Weighted by how often each step runs and how many games share it, the walkers of both programs come to about the same: 844 warp instructions and 13.9 loads a node here, 889 and 13.7 by hand (`stepcount.py` for the plain count). Nor is it the number of steps. In the profile
fewer threads work together in the generation of moves (46% against 58%) and a game stays there longer (218,000 cycles against 187,000); why is not known.

### 29 December: the net with relations, and what the old card dislikes

The net step (`../gpu-search/cuda/net_rel.h`, now `net_card.h`) is shared, so the generated program has it without a change. **Exact on the card itself:** 11,728 scores, 2,000 searches at 5,000 nodes, 2,000 at 25,000 and 1,000 with 8 sets of values, against the engine's main (2bfc4f3d).
RfpDeepStep and ProbcutMargin can now differ from game to game (two lines in `rules/card.txt`); also right in the build that watches narrow registers, with values at the ends of their ranges.

GTX 1080 Ti, 150 W, M nodes/s; a tune at 25,000 nodes, two rounds in turn, seconds 30 to 60:

| net | generated | by hand | |
|---|---|---|---|
| with relations, each at its best split (14:5 and 15:4.5) | 12.10, 12.10 | 12.40, 12.40 | 97.6% |
| of release 1.1, 13:5 both | 13.48, 13.48 | 14.04, 14.01 | 96.1% |

**Where the loss is.** One part at a time was made the bottleneck by the split (one player, 25,000 nodes; the first two rows two rounds in turn, the last one run):

| bottleneck | split | generated | by hand | |
|---|---|---|---|---|
| walkers | 16:6 | 10.31, 10.30 | 10.86, 10.84 | -5.0% |
| makers of moves | 14:3 | 9.41, 9.42 | 9.76, 9.76 | -3.6% |
| net (the same code in both) | 8:6 | 9.51 | 9.58 | -0.7% |

So both generated parts are slower, not one step. It is not spilled registers: the 330 bytes against 142 are nearly all used in the generator of moves, whose code does the same number of such loads and stores in both programs (37 and 26 places here, 35 and 23 by hand). It is not the tests between steps either: groups of 10 steps
instead of 5 had changed nothing. What is left, and not shown, is that a game makes about twice as many stops a node, each reading shared memory anew.

**Tried, none worth 1%:**

- `gives_check` taken from the makers of moves to the walkers, as by hand: 2.7% slower (single runs).
- 4 threads a game instead of 2 on the walkers, 8 instead of 4 on the makers of moves: 31% and 17% slower (single runs). Smaller teams than today's do not fit into shared memory.
- Half a processor more for the makers of moves (12:5.5): +0.3% in a tune, -0.7% with one player.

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
