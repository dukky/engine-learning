# Speed pass and threads, 29 December 2026: state, tools, open ideas

Branch `mcts-speed-1229`, from 5c3533a (question 54, rating 3384 with one thread). Reviewed: 6e3c4f6 (speed), 99cad6e (threads).

## State
- **One thread, the same searches as before**, simulations a second against 5c3533a, 95% intervals: AVX2 1.137 [1.124, 1.150], AVX-512 1.123
  [1.112, 1.135] (Ryzen 9600X, quiet), NEON 1.229 [1.219, 1.241] (M3). Proof: 1,839 searches of 12 whole games, the gate, all kernels.
- What gave it: the next child is chosen when a simulation comes back (`choose`), not on the way down; moves ranked only as needed (`rank`);
  the policy net works only on groups of units with an active one, in a better order (144 to 112 groups, `orders/`); vector code for its
  head; line ends remembered (`ends`); no policy run for an only move; memory loaded a simulation ahead.
- **Several threads**: `src/mcts/fast/team.rs` (since 1 January 2027; before: `crew.rs`, see the end), used with `MCTS_THREADS` > 1 unless `MCTS_FAST=0` or UCI `Hash` is set (then the old
  shared tree). Four threads on the M3: 1.15 to 1.19 times the old tree. x86 and playing strength: see the results at the end.
- `MCTS_QUICK=100` (off): the second visit takes a winning capture without the policy net. Question 55.
- Parked: branch `mcts-round-1229` (own exp and tanh, i16 policy head, spread at every eighth visit), 0 to 3%.

## Tools
- `match/speed/ab.py NODES ROUNDS A B...`: engines alive side by side, search by search in turn. The only way that gave +-1% on a shared
  machine; whole runs one after the other scatter by 7 to 10% there. `POS=match/speed/positions.txt PRE="taskset -c 10"`. Put a copy of A
  among the engines as a control. For AVX2 on a CPU with AVX-512: `MCTS_SIMD=avx2 RUSTDUCK_NO_AVX512=1 RUSTDUCK_NO_VNNI=1 RUSTDUCK_NO_NNZ_COMPRESS=1`.
- `match/speed/threads.sh ENGINE`: 1, 2, 4 threads, new tree against old.
- `match/same_games.py`: same searches over whole games. `match/gate.py`: run it with no `MCTS_*` in the environment, or it fails.
- `../t80-bootstrap/regroup`: a unit order for a new policy net. Worth about 20% of layer 2, no change of results: do it for every new net.
- Race detector (Linux, rust-src): `RUSTC_BOOTSTRAP=1 RUSTFLAGS=-Zsanitizer=thread cargo test -Zbuild-std --release --features race-check
  --target x86_64-unknown-linux-gnu --lib --no-run`, then the test binary under `setarch -R` with `fast::team --test-threads 1` (then `fast::gang`): see that it lists tests, and have no `MCTS_*` in the environment.
- Waiting for memory by function (Zen 5): `perf record -e ex_no_retire.load_not_complete:u`.
- Known failing test, also at 5c3533a: `every_option_is_followed_or_refused` (`MCTS_PROVENMEAN`, `MCTS_QPRUNE`: no effect at the test's value).
  Mended on 30 December.

## Where the time goes now (AVX-512, one thread, same-search build)
Policy net with move list 35%, tree walk 17%, Rustduck's net 18%, correction net 9%, capture search 8%. 36% of the cycles wait for a
load; no single place stands out, and most of it is net weights from the third cache.

## Tried, no gain (same searches unless said)
- Two descents at once: 11 to 12% slower on x86, 10% on the M3, before any loss from the changed search. Closed.
- Accumulators from the nearest of 16, 32 or 64 recent positions: fewer rows (8.8 to 5.9), but no faster on AVX-512, 4 to 5% slower on NEON.
- Loading net rows ahead (policy, correction net, NNUE): nothing on x86, 1.6 to 3% slower on NEON.
- Leaving out unit groups that are only faintly active: 2 to 8% fewer groups, not worth a match.
- i8 policy head: the policy's first move changes in 5% of positions; i16: 0.3%.

## Open ideas, with ceilings (shares of the time of one thread; estimates unless said)
1. **A small search of our own at nodes with 32 or more visits.** From branch `mcts-nets-1229`, `match/misses-RULES.md`: of 116 moves that lost
   games, a Rustduck search put in at such nodes repairs 37% with 50 nodes, 38% with 500, 56% with 5,000; Rustduck's net alone (1 node) 12%, the
   right policy 13%. So a better net alone will hardly mend them. It has to be the engine's own search, not Rustduck's. Caution: on the 163
   control positions the 50-node judge made 12 choices wrong, the 500-node one 4, no help 3. And question 37 (a small search at *every* leaf) is
   related: read it first. The test there was at equal simulations, so the time of the small search is not paid for yet.
2. Cheaper nets: one value net in place of two (up to 9%), a smaller policy net (up to about 18%, costs strength). Same-search work alone will
   not reach the 1.7 times that was hoped for.
3. AVX2 only: add the products of several unit groups in i16 before widening, as Rustduck's `Merged` does: up to 3%.
4. Policy layer 1 with i8 rows: up to 4%, changes results.
5. Threads (see the end): keep the crew and its evaluators for a whole game (about 2 ms a search with four threads); `MCTS_QUICK` and `MCTS_TWIN` are not
   supported there; the kept tree is copied by one thread between moves (not measured).

## Results still to come when this was written
- Question 55 (`MCTS_QUICK=100`, 2,400 games, run 52587937644). Rule in `t80-bootstrap/MATCHES.md`.
- Question 56 (four threads, new tree against old, 400 games).
- Thread timing on x86, `match/speed/threads.sh`.

## 30 December (branch `mcts-1230`)

- Question 55 passed (+6 [+2, +9]): `MCTS_QUICK=100` is the default on the one-thread compact tree. Question 56 passed: the compact tree stays for threads.
- `pgo.sh OUT` builds with a profile of the engine's own searches, same searches: 1.021 [1.008, 1.033] times as fast on AVX2 (a rented server, the control copy
  1.003), 1.015 [1.012, 1.018] on NEON (M3, control 0.999). Not used by `ci-build.sh`. AVX-512 not measured.
- A profile of the steady search (AVX2): policy layer 2 20%, tree walk 11%, policy accumulator 10%, the two value nets' refresh 16%, relation inputs 10%.
  Kernel time is start-up only.

## 30 December, second pass (branch `mcts-speed-1230`)

- `ci-build.sh` builds with `pgo.sh`, under the played settings; the gate runs on that build. AVX-512 (Zen 5) 1.013 [1.003, 1.022] times as fast
  (control copy 0.992), same searches. So: 1 to 2% on every kernel.
- Visits of the nodes that get a policy (16,000 simulations, the 120 searches of `match/speed/positions.txt`): 43% reach 4, 25% reach 6,
  15% reach 9, 7% reach 17. The policy net with its move list is about 39% of the time on AVX2. A free cheap policy below 4 visits would save
  about 22% of the time (1.28 times as fast), below 9 about 33% (1.5 times); one costing a quarter of the big one about 1.14 and 1.3 times.
- No existing small net is cheaper: with p1b or r5 as the small net the engine is slower than with the big net alone (their active groups are
  denser than the 2048 net's). A speed gain needs a new, sparse, small net.
- `MCTS_LATE=K` with `MCTS_LATENET` (off; plain tree, `MCTS_FAST=0`): priors from the small net until a node has K visits. With the played net as
  the small one it gives the same moves and scores as without. Question 60 measures what the weaker priors cost.
- Not done: AVX2 products summed in i16 before widening. Two groups' pair sums can pass 32,767 unless the weights are bounded, so it would not
  keep the searches identical without a change to the nets' quantisation; at most 3%, AVX2 only.
- `fast::crew::tests::numbers_add_up_with_threads` failed once in a whole test run on a rented server and passed 12 times alone (6 with this code, 6 without).
- Question 60: -13 [-23, -3] at K=4 and -22 [-33, -11] at K=9 with p1b at equal simulations; both just short of the bar, closed. At the speeds
  expected from a new small net (1.14 and 1.3 times) the gain would about cancel the loss at K=4 and barely beat it at K=9.

## 30 December, after the review (branch `mcts-fixes-1230`)

- Threaded tree: what a thread wrote about a move while another moved the node's columns to a larger block was lost; the move kept the value given to
  moves not visited yet until its next visit. `renew` in `fast/crew.rs` (gone since) works the columns out again after the move. Of the moves that were
  last in a full block and have one visit, 182 to 281 of 11,400 had it before and none after (six runs of the test, 2 and 4 threads, M3);
  old columns of any kind 299 to 365 of 360,000 before, 34 to 118 after. Speed with 4 threads: 0.995 +- 0.011 of before (control 0.999 +- 0.009).
  One thread uses other code: the same searches.
- The old columns that are left come from two threads that write one column in the wrong order, as before; the next visit puts them right.

## 31 December: several threads (branch `mcts-threads-1230`)

- Tools: `match/threads/scale.py` (threads against as many one-thread engines on the same CPUs at the same time; `TABLE=1` lists the positions),
  `match/threads/regret.py` (how good the chosen moves are at equal simulations, judged by long one-thread searches). `MCTS_CREW=1`: the threads' search with one thread.
- Where the time went (server with four real cores, AVX2, 200,000 simulations): 5.14 us of thread time a simulation with one thread, 7.05 with four.
  Of the 1.91 more, tree walk and backup 1.27, waiting for a node another thread works on 0.34, the nets 0.2. No evaluation is done twice.
  Worst (1.9 to 2.4 times with four threads) where a search does many simulations a second, that is where the table knows most of its positions.
- **`MCTS_TBATCH=16`, `MCTS_TBATCHAT=128`** (on with several threads): one way down from the root serves 16 simulations where the nodes have 128 visits or
  more. Four threads against one: policies a second 2.78 to 3.68 times, positions evaluated 2.97 to 4.82 (four engines 3.78 and 3.75); two threads 1.70
  to 2.00. Positions evaluated flatter it: fewer of them need a policy. Move quality at 60,000 simulations, loss against one thread in thousandths
  of a point a move: -0.09 [-0.56, +0.30] and -0.10 [-0.59, +0.34] from an empty tree (before: -0.15, -0.25, +0.28), +0.39 [+0.01, +0.87] and +0.29
  [-0.16, +0.75] with the tree kept (before: +0.06, +0.41); half the simulations cost 1.5 and 2.2. At 16,000: +0.73 [-0.13, +1.72] (before +0.42, +0.27).
- **`MCTS_QUICK` with several threads** (on): 1.03 times the positions a second; quality +0.42 [-0.08, +1.03] and +0.42 [-0.30, +1.22] from an empty tree, +0.13
  [-0.42, +0.74] with the tree kept; the same switch costs one thread +0.63 [-0.04, +1.43].
- A `share` could stay one visit too low after a backup (2 to 9 of 400,000 on a busy server, 800 on a quiet one before, none after); mended.
- Before the threads start, mostly the copy of the kept tree: 3.1% of a move's time with four threads, 1.1% with one. Not done: copying with all threads.
- No gain on that server: reading the table without a lock, counters with their own cache lines (1.01; branch `mcts-threads-alone-1231`, question 68).

## 1 January 2027: a tree laid out for threads (branch `mcts-scale-0101`, `fast/team.rs`, questions 80 to 111)

- A move's counts stand in the parent beside its siblings', four moves to a cache line, and nowhere else; means and shares are made when needed; blocks never
  move. With one thread the same searches as the plain tree (a test, whole games). Against the old threaded tree, simulations a second by position: 1.11 with 8
  threads, 1.05 with 4 (EPYC Zen 5); 4 threads on two cores with one cache 1.04. What else helped: the kept tree copied by all threads, threads that stay between
  searches with the nets' sums, one thread looking for the end, the next step planned on the way back.
- Measure by position (`match/scale8/geo.py`), not by totals: a few positions whose searches end in finished games rule a total. Values a second compare searches
  only if their trees are about as large: in a large tree fewer simulations need a net.
- No gain, all with 8 threads: fetching boards and moves ahead, longer stays below one node (cross-core lines halved, yet slower), not choosing nodes another thread
  works on, wide nodes 8 or 16 moves at a time.
- No limit to its memory but 8 million simulations a search, as before.
- **Closed, 2 January 2027.** In searches with real net work 8 threads do 6.29 times the simulations of one thread, 8 separate copies with trees as large 6.75 times:
  93% of what the machine allows, inside the stop rule (within 10%). In positions where nearly every simulation ends in a finished game 8 threads do only 1.6 times as many.
  At most 7% is left. Strength: new against old tree +10 [-5, +26] with 4 threads on the clock, +14 [-3, +31] with 8 at equal simulations; batches of 32 -13 [-28, +2].
- Not done: question 97 (the clock curve against Rustduck with the new net), question 92 (settings at a million simulations), question 95 (the screen of threads that
  explore differently; the switch was never merged), the rest of question 94 (Rustduck with 2 threads, ours with 8 at equal simulations).
