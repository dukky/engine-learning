# How a change of the search is made

The search is one file: `src/shared/rules.rs` in the engine. The engine compiles it as it is; `rulec.py` makes the card's program from the same text.

1. **Edit the rules** in the engine and work as before: tests, bench, match. The card plays no part in accepting a change.
2. **Take it over here:** `./sync.py ENGINE` copies the rules and reads the options' values from `tunables.rs` and `SearchParams`. With `--check` it only says whether anything is out of date.
3. **Check:** `./check_engine.sh ENGINE [REF]`, no card needed. It fails unless the rules here are the engine's, and unless the recursive form, the state machine and the staged program all repeat searches that
   *this* engine has just made, move, score, depth and nodes, with 8 random sets of option values too, and whole games of a tune. The rest (states, frames, narrow registers, parts) is made anew each time.
4. **On the card:** `STAGED=1 PLAYER=k|s|t ./build.sh staged rustduck NAME`, then the same check with `PROGRAMS=...` in a turn.
5. **If steps were added or removed, choose their order again** (`orders/`; the order never changes a result, only speed): `check --count --trace`, then `order2`.

## What still has to be written by hand

| The change | Besides the rules |
|---|---|
| Margins, conditions, reductions, extensions, another use of what is known | nothing |
| A new option | `tunables.rs`; if a tune on the card is to move it: a line in `rules/card.txt`, its place in `rd_lane.h` and its range in `tune_sets.h` |
| A new number that has to outlive a call | nothing; with a type that is wide enough (`ops.txt` says how many bytes each has) |
| A new record for a function of numbers, a new enum | nothing for the record; a line `enum` in `ops.txt` |
| A new question about the board (`s.something()`) | a line in `ops.txt`; the function in `runtime.rs`, `rt.h` and `rt_warp.h` |
| A new history | the table in the engine and on the card, its place in the scoring of quiets (the engine has AVX-512 and AVX2 kernels for that), the functions as above |
| Something only the card wants to know | `with=` in `ops.txt`: it is given the variable of that name; the rules do not mention it |
| Something only the engine needs | `never` in `ops.txt`: the card leaves it out with everything that hangs on it |
| Another net | nothing: its description and two commands, [`../gpu-search/cuda/NETCARD.md`](../gpu-search/cuda/NETCARD.md); a new kind of input or layer needs a new part there |

Rust outside the subset is refused with its line, here and in the engine's CI (`rules_subset.py`, the compiler's own parser; the same file in both places, which `sync.py --check` compares).

## An example

27 December: tablebase scores in the hash table no longer count above a fifty-move clock of 50, neither for a cutoff nor for the static evaluation (engine cba26904 to c775d016). In the rules: one new function, one more
argument in another. By hand: `fits` became `clock` in the three runtimes, one line each, and the laboratory's tables needed nothing. Reading the engine's change to an exact staged program on the CPU stand-in: 7 minutes.
`sync.py --check` had refused the old rules before.
