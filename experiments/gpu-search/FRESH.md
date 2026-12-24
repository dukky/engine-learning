# Fresh-eyes notes on the speed of the GPU search (24 Dec 2026)

## Cold list, written before reading any notes or commit messages

Where I think the time goes: step kernel ~75%, net ~22%, launches 3%. In the step: PH_GEN 35% (three loops over
moves plus an exact SEE a capture), PH_SCORE 15%, the pick (PH_NEXT) 10%, PH_GO 10%, PH_ENTER/BODY/EVALED 15%,
returns and table writes 10%. Reason: 10.4M nodes/s is ~16,000 warp instructions a node, against a few
thousand scalar instructions of real work, so most lanes are idle in most instructions.

| # | Idea | Guess | Quick test |
|---|---|---|---|
| 1 | One flat loop over all moves in `gen` instead of loops in loops (a warp pays the longest lane of every inner loop) | +10-15% | count iterations a warp in a CPU model, then build |
| 2 | Gather lanes that need the same heavy step (list, sorted by step) and run those side by side | +10-20% | same CPU model with lanes regrouped |
| 3 | Exact SEE only where its value can matter (one capture: only the sign) | +5% | count SEE calls and exchanges |
| 4 | No 512-byte move buffer in thread-local memory: write moves straight to their lists | +5% | compiler's local-memory size, build |
| 5 | Overlap net and step (two halves of the lanes, two streams) so the tail of one kernel is filled by the other | +5-10% | two streams, no change to the kernels |

(Ideas 1 and 2 of this list became "threads of a warp share the work", idea 4 went with it. Idea 5 had been tried: -2%.)

## Result

GTX 1080 Ti at 150 W, positions drawn from all plies of 512 self-play games, small player with kept state, 32,000 lanes
before and 30,000 after, runs of 8 s and 16 s interleaved in reversing order. Intervals are 95%, over rounds.

| nodes a move | before | after (573e223) | change | identical twin of "before" | rounds |
|---|---|---|---|---|---|
| 1,000 | 9.136 M nodes/s | 13.467 | +47.4% (+-0.7) | -0.02% (+-0.16) | 7 |
| 5,000 | 8.747 | 12.354 | +41.2% (+-0.5) | -0.06% (+-0.22) | 6 |

Same move, score, depth and nodes as the CPU on the card: 2,048 searches at 1,000 nodes, 1,500 from long playouts,
512 at 5,000, 128 with full tables. The 1,000-node and playout sets were run on both the small-player build and the general
build, the other two on the general build only. Whole games with kept state were compared on the CPU stand-in only: 8 games at
1,000 nodes (serial loops) and 40 at 100 nodes (shared loops, real warps). Not yet on the card.

| step | effect (2 rounds) |
|---|---|
| evaluation cache a game, 16 KB: about half of all evaluations repeat one of the same game | +31% |
| threads of a warp share list writing, exchange values of captures and quiet scores (1.6 to 3 of 32 were busy) | +11% |
| two entries a cache set | +2% |
| four loads in flight when picking moves and looking for repetitions | 0 (-0.01% +-0.65, 7 rounds); still in the code |

## Tried without gain

| idea | result |
|---|---|
| frame as bitfields, so that it stays packed in registers | -0.7% (2 rounds); 255 registers still used |
| the same with a cap of 168 / 144 / 128 registers | -6 / -9 / -11% |
| net: two rows fetched at once (164 registers) | -4.5%; held at 128 registers -6% |
| net: row addresses by one thread each, a third of the width at a time, 2 / 4 / 6 rows at once | -6 / -7 / -7%, exact |
| net: 5 / 6 blocks at once (96 / 80 registers, spills) | -15 / -40% |
| net: 4 extra accumulator slots instead of 2; blocks of 2 warps | 0 |
| other rules for which accumulator to replace (CPU model) | at most 13% fewer rows, for twice the memory |
| not writing accumulators that look like leaves (CPU count) | 57 to 76% are read again |
| packing the rows (weights counted) | 61% of weights are above 7: too dense |
| two passes a launch | 12.9 against 11.9 M, both with the profile build; the latter also ran --profile 1, so not comparable |

## Where the time goes now

Step and net take about half each. The step's clock profile (`-DRG_PROFILE`, 30,000 lanes): generation 15%, playing a move 12%,
picking 11%, entering a node 7%, captures 7%, root order 6%, evaluated 6%, after a move 6%, quiet scores 4%, futility filter 4%.
A warp takes 163,000 cycles a launch with 2,048 lanes and 219,000 with 30,000: most of it is the warp's own chain of work.
In the net, a second run on the same requests (no rows to add) costs 51 ns an evaluation against 81. Both parts are about 2 ns a
KB moved, and spreading a row's fetch out made it slower, so I read it as limited by memory traffic. Not proven: the
hardware counters do not work under WSL.

## Leads

- Root order and futility filter shared over the warp like the quiet scores: my estimate is 3 to 5% in all.
- Leaving out the wait for a late move's evaluation when it cannot change the reduction (counted: under 1% of nodes at 1,000
  nodes a move, 4% at 5,000).
- Two passes a launch, timed properly.
- Rustduck on the CPU with its usual tables may repeat evaluations too: 52% repeats at 5,000 nodes with the card's "full" tables
  (1 MB, not 16). To be counted in the engine itself.
