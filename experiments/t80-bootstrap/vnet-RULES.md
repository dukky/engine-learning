# Own value net, steps 1 and 2: rules, written before the first measurement (22 Dec 2026)

Engine to beat: p1b + v1 (0.35) + Rustduck cc39ca13 (0.65), NNUE after the best capture line (question 8b).

**Step 1, speed.** Simulations per second at a fixed number of simulations, as user cycles per simulation, one
thread, interleaved with today's engine and a second copy of it (control), random weights in the shape measured.
Random weights give other trees, so each shape is measured by the cost of its evaluation inside the same tree:
the net is evaluated at every leaf, its result is thrown away and v1's is used (`MCTS_VSHADOW`), and the same is
done with v1 itself for the cost of v1. Two roles, two limits:
- *alone* (the net replaces v1 and the NNUE): at least 1.15x today's simulations/s, the plan's limit, unchanged.
- *in the mix* (the net replaces v1; the NNUE stays, as in 8b): at least 0.93x. New: with 8b the NNUE stays, so no net
  wider than v1 can reach 1.15x. 0.93x costs about 12 Elo (~115 per doubling, the plan's own budget line), the smallest
  difference 1,000 games resolve. A shape must pass on AVX2 and on AVX-512; it is dropped if it fails in both roles.
"AVX-512 off" must be shown, not assumed: an x86-64-v3 build with every run-time switch off, glibc's too, and the
processor's own count of retired 512-bit operations next to the AVX-512 run's (large there, about zero here).

**Step 2, nets.** Only games choose (1,000 at 16,000 fixed simulations, then 1,200 at 10+0.1). A net is rejected
offline only if it is broken: held-out loss worse than v1's by more than 5%, or trainer and engine disagree.
