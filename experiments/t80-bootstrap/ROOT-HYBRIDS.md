# Rustduck root hybrids

The first pass uses the full Rustduck UCI engine at 665c913a, with one thread,
Hash 256 and the book off. The proposal engine uses the existing p1b policy
and v1 value on the tactical-probe branch, with timed root PUCT and the
existing internal probe and endgame conversion off. No model training is
needed for this pass.

## Fixed-movetime pilot

The adapter keeps both engines warm. It passes the full UCI position history
through to both. The first stage gets 60% of the wall-time budget and the
nomination deadline is at 75%. Rustduck searches only the incumbent and the
challenger in the remaining time. A cheaper nomination leaves more time for
verification. If MCTS agrees with the incumbent, use its most-visited eligible
alternative. If it visited none, the primary engine resumes unrestricted.
Move generation, inference and process traffic are billed to the move.

| Candidate | Control | Question |
|---|---|---|
| Rustduck runner-up | Plain Rustduck | Does spending time rechecking the leading alternatives pay for itself? |
| Rustduck with policy challenger | Rustduck runner-up | Does the existing searchless policy improve the full pipeline? |
| Rustduck with MCTS challenger | Rustduck runner-up | Does a brief MCTS search produce a better challenger? |
| MCTS with Rustduck challenger and verification | Plain MCTS | Does giving Rustduck the final two-move search improve this MCTS player? |

The reciprocal test gives Rustduck the root decision after MCTS supplies the
incumbent. The native tactical probe mixes alpha-beta scores into MCTS and is
a separate treatment. Keep its existing timing fix and game test separate.

Reserve 5900–5907 in the seed-1 shuffled order of `openings-c.txt` for the
four paired comparisons. The 80 ms/move pilot is for legal moves, clock
behavior and gross effects. Keep the exact timings and nominated moves.
Any apparent gain needs a larger paired run with fresh openings. A winning
policy or MCTS nominee also needs a direct comparison with plain Rustduck
and a test under the normal game clock before making a strength claim.

### Pilot result

[Run 51103178951](https://github.com/dukky/engine-learning/actions/runs/51103178951)
completed all four comparisons (eight paired openings each). There were no
time or illegal-move losses. The observed p95 was 80–82 ms across the arms.

| Candidate vs. control | Wins–draws–losses | Score |
|---|---:|---:|
| Rustduck runner-up vs. plain Rustduck | 1–15–0 | 53.1% |
| Policy challenger vs. Rustduck runner-up | 1–13–2 | 46.9% |
| MCTS challenger vs. Rustduck runner-up | 0–14–2 | 43.8% |
| MCTS with Rustduck verification vs. plain MCTS | 11–5–0 | 84.4% |

The three Rustduck-side paired intervals include 50%. The reciprocal arm
improves on the pilot's MCTS control with search-tree reuse, conversion and
the internal probe disabled. To establish what MCTS contributes, compare
the reciprocal arm directly with full-budget Rustduck and the all-Rustduck
shortlist in fresh games. Also repeat against the ordinary MCTS configuration
under its normal clock before extrapolating the gain to that engine.

### Direct comparison with Rustduck

Run MCTS with Rustduck verification against plain Rustduck, using current
Rustduck main at the pin of 1bca86a7 for both. Keep the same 80 ms/move
budget, MCTS settings and 240-ply cap. Reserve 5908–5923 in the seed-1
shuffle of `openings-c.txt` (16 paired openings, 32 games). Report the
paired score and interval. This comparison asks if the whole hybrid can
beat spending the entire budget on ordinary Rustduck search.

[Run 51120835555](https://github.com/dukky/engine-learning/actions/runs/51120835555)
finished 0–21–11 for the hybrid, 32.8% [23.1%, 42.5%] across 16 pairs.
Both sides had a median measured turn of 80 ms and p95 of 81 ms. There
were no time or illegal-move losses. The reciprocal hybrid helped the
pilot MCTS player but lost the direct comparison with ordinary Rustduck.

## Model first, then limited search

Start with p1b as the searchless baseline. Rank all legal moves, play the
top move for the baseline, then use the same ranking to schedule a small
Rustduck search. Compare policy-only, fixed shortlist, and a shortlist with
one independently selected move from a shallow full-width pass. Give the
plain Rustduck control the same wall budget. Run at several move budgets to
check where the shortlist wins or loses as the search gets more time.

The first pilot uses p1b unchanged and the same Rustduck `b60baa37` binary
for verification and the plain control. The shortlist is the top four legal
moves. Verification searches at most depth 8. The extra-move arm spends up
to a quarter of the move time on a depth-4 search of unrestricted root
moves. It adds the result if the completed search picked a move outside the
shortlist and otherwise verifies the four. The policy-only arm uses no
search to choose its move. All work counts against the cap.

Play each variant against plain Rustduck at 30 and 80 ms/move. Use the
same four fresh opening pairs across all arms at a given clock, from
`openings-c.txt` seed-1 ranges 5924–5927 and 5928–5931 respectively.
The pilot measures legality, latency, how often the extra slot is used,
and whether there is a large strength gap. Its small samples leave close
results unresolved.

[Run 51121836837](https://github.com/dukky/engine-learning/actions/runs/51121836837)
completed all 48 games with no time or illegal-move losses.

| Variant vs. plain Rustduck | 30 ms W–D–L | 80 ms W–D–L | Median elapsed at 30 / 80 ms |
|---|---:|---:|---:|
| Policy only | 0–0–8 | 0–0–8 | 1 / <1 ms |
| Top four with Rustduck verification | 0–1–7 | 0–0–8 | 3 / 4 ms |
| Top four plus the shallow Rustduck nominee | 0–1–7 | 0–1–7 | 4 / 3 ms |

The extra nominee was outside the policy shortlist on 91 of 386 moves at
30 ms and 166 of 518 at 80 ms. The extra arm's 80 ms draw was a ply-cap
result. The verifier took at most 12 ms at p95 across the shortlist arms,
so this measures deliberately shallow verification. To separate candidate
quality from shallow verification, measure top-four coverage and allow
the verifier to run to its clock cap with the same candidate moves.

If p1b rarely includes the later best move or training a value head could
improve verification, keep the trunk frozen initially. Upgrade the labels
from a single best move to searched action values. Sample roots from
permitted Rustduck self-play and T80, excluding the project's held-out
games. Split by source game. Record Rustduck scores for a small set of moves
per root (policy picks, Rustduck picks, and sampled low-ranked or forcing
moves), with the same search budget per move. Treat unevaluated moves as
unlabelled and retain mate and WDL information. Hand-check score direction
and stronger-reference disagreement on a small held-out sample before
scaling the labels. Use time-to-decision and paired games to judge the
hybrid. Use shortlist coverage and signed root loss to diagnose it.

A compact action-value head on the existing trunk isolates whether richer
labels help. Train a bigger trunk only if the compact models show an
improving strength curve at matched inference time. A 270M-parameter model
is a distinct searchless-strength experiment. It is approximately 270 MB
for int8 weights alone, before activations and runtime overhead. Measure
one-board latency before committing to that scale.

## Best-first search

Try a B*-inspired root scheduler if the fixed split is spending meaningful
time on candidates that cannot change the decision. Keep a bounded record
per legal root move. On each step, deepen the incumbent or the contender
whose next probe is most likely to affect the root choice. Reuse the normal
Rustduck TT. Learned intervals can steer the scheduler but are heuristic
estimates. Test against the fixed split and plain Rustduck at the same wall
budget before retaining a full interior tree.

Root records are bounded by legal move count. Full B* or best-first minimax
would retain expanded nodes, edges and frontier state. A node cap must
account for bytes per node and for re-expansion after eviction. Earlier
engine-learning graph tests reused positions but did not improve the
equal-time root-quality screen. Full-tree memory work has a weaker case
than the bounded root version until the latter improves game results.
