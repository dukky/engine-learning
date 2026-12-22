# Search audit, 22 Dec (written before reading MATCHES.md)

Base: lead-probe 7445456. Counts: 36 self-play games at 16k simulations a move with the match settings
(p1b + v1, QMODE, ROOTPUCT, NRESOLVE, scale 309): 5,264 searches, 345 million selections. Clock data: the 2,300
games of CI run 51121054608 (10+0.1). Ranked by expected Elo; the estimates are guesses until played.

1. **`isready` throws the game away** (`bin/mcts_uci.rs`, "isready"). It runs a warm-up search and then `forget()`: tree,
   evaluation cache and speed estimate. fastchess 1.8.2 sends `isready` before and after every `position` (logged: 20 in a
   6-ply game), so under fastchess no tree is ever reused. At 16k, 40% of the root's visits at the end of a search came
   from reuse (31.1 of 78.1 million). `tc_match.py` asks once, so our CI matches are not affected; fastchess
   matches (`match/threads`) and other runners that ask are. Fix: warm up once per loaded net.
2. **First-play value from the node's raw evaluation only** (`mcts.rs` `pick_puct_edge`, `par.rs` `pick`). After thousands
   of visits an untried move is still judged by the one static value. At nodes with 64+ visits that value is 0.087 away
   from the mean (as large as a third of the 0.3 reduction), and in 26% of selections there (38.6 of 148 million) the choice between
   "new move" and "known move" would differ. Fix: use the mean (`MCTS_FPUMEAN`).
3. **The clock is not used up** (`bin/mcts_uci.rs`, "go"). Searches use 35-50% of their budget (early stop), and the
   median engine ends with 1.9 s of 10+0.1 unspent. Moves 1-5 get 0.49 s, moves 40-45 0.16 s. Fix: a setting, `MCTS_TMDIV` below 8.
4. **The stop rule assumes the runner-up gets every remaining simulation** (`mcts.rs` `decided`). 98% of searches
   stop by it, so it decides how time is spent, not the budget. Fix: ask for a lead over a share of what is left
   (`MCTS_STOPSHARE`), with a larger budget so that the same time goes to the undecided moves.
   Measured after the blind list (1,813 searches run to the full 16k): the rule stops at 36% of the budget; with a share of
   0.5 / 0.25 / 0.125 at 24% / 17% / 11%, and then 2.3% / 3.9% / 6.7% of moves differ from the full search's choice.
   So 0.25 halves the time for 4% other moves.
5. **Exploration constant after resolved captures** (`cpuct` 1.8). The values changed scale; the constant is the same.
   Fix: a setting, play 1.4 and 2.3 at 16k. (Measured later, five bench positions: the spread of values in a node fell 14% on average,
   0.098 to 0.085.)
6. **A proven result does not replace the values before it** (`backup_from`, solver part). A move proven lost is no longer chosen, but
   its old visits stay in the mean of the node and of all nodes above. 59,894 such moves, 5.7 visits each on
   average; at 1.5% of nodes with 100+ visits the mean is off by more than 0.02, at 1% of roots. Fix: take them out.
7. **On a clock the search counts simulations** (`go`, unless `MCTS_TIMED`): budget = time x speed of earlier moves, so a slow
   machine moment is overrun and a faster endgame is not used. Fix: `MCTS_TIMED=1`.
8. **One legal move is searched**: 75 of 5,264 searches, 1.4% of all simulations (part of it returns through reuse). Fix: stop at once.
9. **The fifty-move clock is invisible until 100** (`begin_node_rep`): a leaf at clock 98 has the value of the same leaf at 0.
   37,727 nodes ended at 100; 2 of 36 games were drawn this way. Fix: shrink values as the clock runs.
10. **One earlier occurrence in the game counts as a draw** (`run_simulation`, `history`): the rule needs two. 48,155 of 42.8 million
    new nodes (0.1%). Fix: count occurrences for positions before the root.
11. **Settings that never take effect**: UCI `Hash` is offered and ignored (one thread: up to 4 million nodes; more: MCTS_MAXNODES);
    `ValueScale`, `MaxConsidered` and `GumbelScale` do nothing with a PUCT root. No Elo; matters for a rating list.
12. **Checked and sound**: signs in backup; proven wins taken at once (775,449 times) and lost moves never chosen while another
    exists; no search stopped with a lost move on top (0 of 5,264, though `decided` does not look); the most visited move
    had a clearly better rival (25%+ of its visits, mean +0.02) in 0.25% of searches; reuse keeps repetition marks valid.

## Against MATCHES.md and the bootstrap README (read afterwards)

| Finding | Tested before? |
|---|---|
| 1 `isready` | No. It came in with the warm-up (55f7ac2). |
| 2 first-play value from the mean | No. Only the size of the reduction: 0.3 +93, 0.6 -29, 0.2 -10 (400 games each, 3,200 simulations), all from the raw evaluation. |
| 3 more of the clock | Yes: t/6 instead of t/8 -2 [-8, +5] (question 7). Closed. One extension for unstable roots (`MCTS_TMEXT`): no gain. |
| 4 share in the stop rule | No. |
| 5 exploration constant | Partly: 2.2 with resolved captures +5 [-6, +16] (question 16d); lower values not since. Growth and spread are question 16/18: left alone. |
| 6 proven results in the means | No. |
| 7 deadline on the clock | Yes, at t/6 with older nets: 0.435 against 0.486. Off. |
| 8, 9, 10, 11 | No. Won endgames without direction (9) were seen early and led to the conversion search. |

## Built (branch `mcts-audit`), both switches off by default and followed by the shared tree

- Fix of 1, no switch: `isready` warms up once per loaded net. Test `isready_keeps_the_tree` (one-thread and shared tree); it fails on the old code.
- `MCTS_FPUMEAN=1` (finding 2). Tests: `first_play_value_follows_the_mean`, the shared tree equals the one-thread tree.
- `MCTS_STOPSHARE` (finding 4, default 1), with `MCTS_TMCAP` (largest part of the clock for one move is 1/this; default 5).

Proposed matches, unused openings, 1,000 games each at fixed simulations against the head without switches:

- F1 `MCTS_FPUMEAN=1`, both sides 16k. Lower bound above 0.500: 1,200 games at 10+0.1.
- F2 `MCTS_STOPSHARE=0.25` at 30k against 16k: about the same work a move (at 32k it evaluated 9.5k positions a move, the
  head at 16k 8.8k; 6 self-play games each). Report the evaluated positions of both sides with the score.
  Lower bound above 0.500: timed with `MCTS_STOPSHARE=0.25 MCTS_TMDIV=4 MCTS_TMCAP=2.5`, 1,200 games; any time loss is a failure.

Without the switches the bench at 16k gives the same moves, node counts and scores as the base. All 49 tests pass on the server `canada`
(AVX2). Not checked: speed on a quiet machine, ARM, any game against another build. No review yet.
