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
5. **Exploration constant after resolved captures** (`cpuct` 1.8). The values changed scale; the constant is the same.
   Fix: a setting, play 1.4 and 2.3 at 16k.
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
