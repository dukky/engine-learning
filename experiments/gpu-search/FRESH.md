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
