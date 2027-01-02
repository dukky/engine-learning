# t80-bootstrap: a policy + value net trained for search (21 Dec 2026)

Side bet, branch `mcts-bootstrap-t80`. Plan and the kill criterion (fixed before any
result): `PLAN.md`. Data licence: `CREDITS.md` (Lc0 test80, ODbL 1.0 / DbCL 1.0).

## State (22 Dec 2026, 07:00 UTC)

**Today's engine (2 Jan 2027): policy nets rows-full-1024 and, for busy nodes, rows-full-2048; correction net own-K186n; Rustduck's net 2bfc4f3d.**
**The pair of policy nets:** with one thread, a node that comes to 64 visits asks the bigger net once and goes on with its priors: **+7 [+1, +13]** at 10+0.1, 4,000 games (question 107). It costs some 3% of the time, **116 MB of memory and a second net file of 144 MB** (`MCTS_BIGNET`, `MCTS_BIGAT=64`). With several threads the engine plays as before, with the one net, and does not load the other. `MCTS_BIGAT=0` switches it off, and it needs `Hash` unset (setting it changes to the older tree, which has one net). The tuning scripts (`match/tune`, `mcts-tune-batch.yml`) spell out settings of their own and would tune the engine without the pair: mend them before the next tune. A 4096 net and the pair in the
tree for threads are not built; what would reopen them stands in `BIG-NET-PLAN-2027-01-01.md`. own-K186n is own-K186 trained again on the errors of the Rustduck net that is played now: **+17 [+9, +25]** at 10+0.1, 2,000 games (question 104).
**Rating before this last change (question 100): 3508 [3486, 3531] with one thread, 3536 [3515, 3557] with four,** self-tested on the CCRL Blitz scale, not an official CCRL rating.
rows-full-1024 (question 82: **+40 [+28, +51]** at 10+0.1, 1,200 games against policy-2048-xl with its head in 8 bits) has 1024 units
where the net before had 2048, and describes each move by more than its two squares: what moves, what it takes, whether the target square is attacked or covered, what it attacks from there, what it leaves. Held-out loss 2.1420 (policy-2048-xl 2.1699). How it came about: `POLICY-PLAN-2026-12-31.md`.

Before it: policy-2048-xl, which is policy-2048-long trained twice as long (held-out loss 2.1699 against
2.1759, same speed). It was taken by the owner's decision, without a match that shows a gain (400 games against faults at 16,000 simulations: -3 Elo [-24, +17], no fault); every rating below was played with older nets.

Before it: policy net policy-2048-long + value net own-B (since 23 Dec; the ratings below are with p1b + v1; p1b is p1 trained longer: +23 Elo [+11, +35] over p1 at equal simulations, same
cost; question 3). The numbers below were measured with p1. Read them with their caveats:

- **Rating with the compact tree (28 Dec 2026, one thread): 3373 [3341, 3410]** at 10+0.1 (question 45, 700 games, the anchors and openings of question 35; same nets and settings, the same
  searches 1.5 to 1.8 times as fast; +78 [+35, +119] on paired openings). CCRL Blitz scale, self-tested, not an official CCRL rating. The compact tree works with one thread only so far.
- Before it (policy-2048-long, own-B): 3295 [3267, 3325] with 1 thread, 3369 [3336, 3404] with 4 at 10+0.1 (question 35, evening of 23 Dec, 700 games
  each, the same anchors and openings; +54 [+20, +90] and +42 [+6, +80] since the morning). CCRL Blitz scale, not an official CCRL rating.
- In the morning (policy-18, own-B, value spread): 3242 [3212, 3272] with 1 thread, 3326 [3295, 3357] with 4 (question 25, 23 Dec,
  700 games each, seven anchors, CCRL Blitz scale, not an official CCRL rating). Against other engines the day's gains show less than in games against ourselves.
- Rating before those three changes: **3233 [3205, 3261]** at 10+0.1, one thread (question 13, 22 Dec, 700 games, same anchors and openings as below; change +24 [-14, +62]).
  Played again for question 15, one game at a time: 3213 [3185, 3241]. Read the two together: about 3225, before question 18's +18.
- **With 4 threads: 3317 [3286, 3348], +104 [+70, +137] over one thread** (question 15, 23 Dec, on runners with 2 cores and 4 hardware threads).
- Rating before the two changes adopted on 22 Dec: 3209 [3184, 3234] (p1b + v1, 22 Dec, 700 games against seven anchors from 2932 to 3273;
  v2-engine on the same games: 3169 [3144, 3194]). This replaces the number below. Sampling error only: single anchors imply 3137 to 3271, so
  read it as "about 3200, some tens of Elo either way". CCRL Blitz scale of the anchors, not an official CCRL rating. Details: `MATCHES.md`, question 4.
- Before that: anchored 3032 [2974, 3090] (CI job `anchored-elo.yml`, run 50994181102, 192 games at 50 ms a move;
  v2-engine 2954 [2900, 3009] and v1-engine 2705 [2650, 2760] on the same job). Probably flattering: our
  engine used ~47 of the 50 ms and v2-engine ~40 (audit, 22 Dec), and 49 of the 50 draws are games cut at 200 plies,
  because that runner has no repetition or 50-move rule. Not an official CCRL rating. Superseded.
- **v2-engine at 10+0.1, confirmed on fresh openings: 0.5283 [0.5086, 0.5481], +20 Elo [+6, +33]**, 1,200 games
  (question 1 in `MATCHES.md`, rule fixed beforehand; build with the first mcts-simd speedup). This is the number to quote.
- Earlier, on the reused openings: 0.550 [0.522, 0.578] over 800 games of the same configuration on the same 200
  openings (0.527, then 0.573 with the AVX-512 build). The kernel is only 0-3% faster on the runners, worth
  2-3 Elo, so the difference between the two runs is mostly chance.
- **Selection bias:** all ~31 CI configurations up to here used the same 200 openings, and 12 of them played
  v2-engine, with the best one quoted. The confirmation above came out lower, as expected.
- **v2-engine is not an independent yardstick:** v1-engine, v2-engine and this engine all embed the identical
  Rustduck NNUE file, which makes up 65% of our leaf value.

Adopted since that rating, each at 10+0.1 on fresh openings: Rustduck's newer NNUE cc39ca13 (+15 [+6, +25], question 5) and the NNUE judging
the position after the best capture line (`MCTS_NRESOLVE=1`, +17 [+7, +27], question 8). After the rating of question 13: exploration that follows the spread of a node's values
(`MCTS_VSPREAD=1.0 MCTS_VREF=0.25`, +18 [+9, +26], question 18; played with one thread; the shared tree of several threads follows it, not yet rated).
Then our own value net B in place of v1 (`nets/own-B.bin`, +23 [+14, +31], question 21), and policy net
policy-18 in place of p1b (`nets/policy-18.mcn`, +13 [+3, +24], question 22, played with v1 on both sides), and a flatter policy
(`MCTS_PTEMP=1.2`, +14 [+6, +21], question 29).
Then policy-18-more in place of policy-18 (four times the training, twice the data; +18 [+8, +28], question 30), and policy-2048-long in place of that
(twice as wide; +15 [+6, +24], question 32). Together the newer NNUE is worth +8 [-2, +17] (question 12), so do not
add the two figures; the rating of question 13 gives the total.

Run it with `env MCTS_NET=rows-full-1024.mcn MCTS_BIGNET=rows-full-2048.mcn MCTS_VNET=own-K186n.bin $(cat played-settings.txt) mcts_uci` (`played-settings.txt`: the settings as they are played, from the joint tune of 31 December, +30 [+24, +35], questions 63 and 64; `MCTS_NEEDORDER=1` among them makes the engine refuse a policy net whose order of units it does not know, because that one would play slower than it can). With one thread `MCTS_QUICK=100` is on by itself (question 55, from 30 December). The next net: `NETS-DESIGN.md`.
**A folder from before 1 January 2027 may still hold the old net under the name `policy.mcn`, and the engine plays it without a word** (its order of units is known too). Check before you play:
`echo "ac3cc4b982a00d286c135a70d4ffc96976a2df48023c2d5546af418ab9b1fce6  policy.mcn" | sha256sum -c`, and fetch the net again if that fails; `ci-build.sh` always does both. The correction net is called `vnet.bin` in a build (own-K186n, sha256 78a0406d8b59bc136eb6a3d3e03d32df09684e550b26c8acd25c0844a1965511); a folder that still has `own-K186.bin` is from before this change. The bigger policy net is `bignet.mcn` there (sha256 d2899d14f6b4ac2b4e007addff48fb1d745bfc888b2c4fab3d5a0708a166140f); the played settings contain `MCTS_BIGAT=64`, and with that the engine refuses to start without `MCTS_BIGNET`.
The net is for the CPU: the GPU library (`MCTS_GPU`) takes only plain policy nets such as policy-2048-xl, and the engine stops with "MCNET4 nets are for the CPU".
 `ci-build.sh` fetches
the three nets (branch `nets-own`; the bigger one in two parts, `cat rows-full-2048.mcn.a rows-full-2048.mcn.b > rows-full-2048.mcn`) and Rustduck's `nnue.bin` and `rel.bin` from 2bfc4f3d, and builds the engine; the scale belongs to that net.

**When Rustduck's net changes, four things change with it:** the commit and hashes in `ci-build.sh`, the scale (`MCTS_NNUE_SCALE` in `played-settings.txt`), the reference searches of the gate (`gumbel-search/match/gate/`), and **the correction net, which is trained again on the new net and plays a match** (steps in `vnet-RULES.md`, "Standing practice"; some 10 minutes of CPU, 5 of the card; the last time it was worth +17 [+9, +25]).

## In progress and parked (22 Dec 2026, 12:20 UTC)

The project continues with about two agents (lead and nets). In progress: the match batch (questions 6 and 4, then 5
and 7, `MATCHES.md`), the policy net with 18 threat states (`arms.sh policy-18`, branch `nets-cuda`, f1cf9fe; engine side
merged), and the plan for our own main evaluation net, to replace Rustduck's NNUE.

Parked, one line each on how to resume (branches of this repository):

- **Tactical probe** (`MCTS_PROBE`, branch `mcts-probe`): closed. +5 Elo [-6, +15] over 1,200 timed games (question 11). Removed from the code; last in 6897e05. First
  thing to try if it is ever resumed: resetting the priors it raises at every move.
- **Mate in one at expansion** (`mcts-search`, `MCTS_MATE1`): correct on 18,400 hits and 19,558 non-hits. Resume: measure its cost on the
  desktop; take it if under 1%.
- **Loss ledger** (done, `mcts-probe`, `match/ledger/`): of 100 lost games 55 value errors, 19 too few simulations, 11 policy misses, 15 other; an alpha-beta sees
  39 of the 55 within depth 10.
- **Transposition graph** (`MCTS_GRAPH`): closed; 9-10% of visits go to second copies up to ply 80, and equal time showed nothing.
- **Exploration growing with visits** (`MCTS_CGROW=0.4`): +22 [+13, +32] at 16k (question 16), not tried on top of the value spread, which was adopted. Never tested: `MCTS_BEST`, `MCTS_LCB`.
- **Root hybrid with Rustduck** (`hybrid-parked`): dropped, not to be resumed: Rustduck would make the final choice, and the engine is meant to be its own thing.
- **GPU search** (`mcts-gpu-1080`: evaluator, scripts, figures and verdict in `experiments/gpu-eval/README.md` there): with today's net the GTX 1080 Ti search reaches 233,000 positions/s
  against 318,000 on one CPU thread and 1,000,000 on six; the CPU half is the limit, only a fifth of the leaves needs the net. It could only pay with a net of 4 times the width or a
  convolution and a multi-threaded tree. Collecting 128 leaves at once cost 61 Elo at 16k simulations (G1). Dropped if it still costs over 40 at 64k (G3).
- **Multi-threaded search** (`MCTS_THREADS`, `par.rs`): merged 22 Dec after an independent review with a race detector. A shared tree with virtual loss; one
  thread by default and unchanged. An option the shared tree cannot do is refused with a message. Rated in question 15. Known and small, only with UCI
  `Hash` set (our matches do not set it): with 4 threads the pruning of a full tree takes 5-8% of the time and often frees nothing because one thread alone ran out of nodes
  (share the free nodes); its time estimate should not be halved below what was measured.
- **Policy net 2048 wide**: loss 2.350 against 2.379 in short runs, 15-21% slower search. Resume after policy-18, on the same inputs.
- **Value net trained on quiet positions** (`nets-cuda`): prepared, not run; may be replaced by the main-net plan.
- **int8 policy head** (`mcts-simd-head`): no gain that a match could show. Resume only if the policy head grows.

## What was built

- `v6format.py`, `check_format.py`: our reader for raw Lc0 v6 training records, written
  from the public field layout and verified on data: decoded boards' legal-move sets match
  the policy entries >= 0 for 99.5% of records (the rest: Chess960-style castling, and en
  passant, which input format 1 does not encode; those records are dropped and counted),
  and all 281 played promotions reproduce the promoted piece. No Lc0 code read or used.
- `feed.py` + `convert` (Rust, `src/main.rs`): streams a test80 hourly tar from
  storage.lczero.org into our `T80P` records (320 bytes: side-to-move board, castling,
  rule50, result W/D/L, root Q/D, plies left, ply index, up to 64 legal moves with visit
  probabilities). Every record's legal set is re-checked against chesscore.
- Data: 6 partial July 2024 hours (the server drops long streams) = **24.23M training
  positions** from ~200k games; held-out: 2.41M positions (22k games) from 26 July 09:17.
  Never March 2024. ~7.8 GB on the laptop scratch disk (not in git).
- `train.py` (PyTorch, laptop M3 GPU via MPS): our net, 772 inputs (768 piece-square in the
  side-to-move frame + 4 castling) -> H1 -> H2 (ReLU); policy = one logit per (from, to)
  plus 66 under-promotions, softmax over legal moves, soft cross-entropy to the visit
  distribution; value = W/D/L head, target 0.5 * result + 0.5 * root Q/D. Export `.mcn`
  (f32). Rust inference `gumbel-search/src/mcnet.rs` (parity: Python and Rust top-1/AUC agree
  to 0.001 on the same val file).
- `gumbel-search`: `mcts_uci` (Gumbel MCTS with the new net; repetition draws inside the tree
  from the game history; clock-based simulation budget; env options MCTS_VALUE (0 net,
  1 NNUE, 2 mean of net and NNUE+quiescence), MCTS_QDEPTH, MCTS_CONSIDERED, MCTS_PUCT,
  MCTS_GUMBEL, MCTS_VSCALE), `gate_t80` (policy/value gates), `match/tc_match.py` (clock
  matches). `decision_check.py`: agreement with the T80 move at fixed nodes, any UCI engine.
- Openings: `openings-t80.txt`, 300 ply-16 positions from held-out T80 games.

Nets (laptop MPS, batch 4096): r1 = 512/256, 30k steps (5.1 epochs), 1.6M params, ~25 min;
r2 = 1024/512, 25k steps, ~3.4M params, ~30 min. GPU-hours: ~1.0 laptop M3, 0 desktop.

## Pre-match gates (held-out hour; 50,000 positions = every 48th record)

| | top-1 all | top-1 plies 20-79 | mean rank 20-79 | value AUC (decisive) 20-79 / all |
|---|---:|---:|---:|---:|
| old policy p579k-e6 (alpha-beta labels) | 18.5% | 14.8% | 10.0 | - |
| r1 (512/256) | 34.7% | **32.9%** | 4.9 | 0.782 / 0.853 |
| r2 (1024/512) | 36.3% | **34.0%** | 4.7 | 0.788 / 0.855 |
| NNUE value (Rustduck net, best logistic scale 300 cp) | | | | 0.823 / 0.876 |

95% intervals on top-1 at n = 23k are about +-0.6 points. Policy gate (>= 30% middlegame):
**passed** on this measure (agreement with the T80 most-visited move; the 17 Dec numbers
used a different reference, so the old 6-8% figure is not directly comparable; on this
data the old policy scores 14.8%). Value gate (new value beats the NNUE): **not passed**;
our value head is worse than the NNUE at predicting results in the middlegame.

## Matches (v0 = engine-learning v0, ~1820; node-matched = `go nodes` for both, v0 at 800
nodes = depth 2-3 + quiescence; 100 games = 50 openings x 2 colours, T80 openings)

| MCTS setting (net r1, 64 considered root moves) | 800 sims | 3200 sims | 12800 sims |
|---|---:|---:|---:|
| net value, Gumbel interior | 0.415 (-60 +-70) | 0.390 (-78 +-71) | 0.546 (+32 +-80) at 76/100 games, running |
| net value, PUCT interior | 0.585 (+60 +-70) | 0.690 (+139 +-75) | |
| net + NNUE-q8 value, Gumbel interior | 0.535 (+24 +-69) | 0.555 (+38 +-70) | 0.801 (+242 +-111) at 68/100 games, running |
| net + NNUE-q8 value, PUCT interior | 0.660 (+115 +-73) | 0.695 (+143 +-76) | 0.792 (+232 +-160) at 36/100, running |
| r2 (1024/512) net + NNUE-q8, PUCT | 0.660 (+115 +-83) at 78/100, running (r1: 0.660) | | |

Clock match (desktop, 2 games in parallel, loaded machine; both engines equally):
**10+0.1 vs v0: 0W 15D 85L, score 0.075 (-436 +-157), 100 games.** At ~20k sims/s the MCTS
gets ~8-10k simulations a move while v0 searches ~400k nodes (depth 8-9).

Earlier r0 probes (40 games, old 27-line openings; first net 4.3M positions): net value
0.188 at 800 sims (17 Dec policy + NNUE: 0.087); max_considered 16 vs 64 and value modes
pointed to the settings above. Single-position checks: the 16-move Gumbel root can exclude
the best move when its prior is ~2% (the c5b4 case), so 64 considered is the default now.

## Decision quality vs the T80 move (1,000 held-out positions, plies 20-79)

| engine (fixed nodes, deterministic) | agrees with T80 |
|---|---:|
| r1 policy alone (1 sim) | 31.1% +- 2.9 |
| MCTS r1 + NNUE-q8, Gumbel, 800 sims | 41.4% +- 3.1 |
| MCTS same, 3200 sims | 45.4% +- 3.1 |
| v0, 20k nodes | 37.8% +- 3.0 |
| Rustduck 1.0, 20k nodes | 63.7% +- 3.0 |
| Rustduck 1.0, 200k nodes | 70.8% +- 2.8 |

Hybrid signal (exploratory): where Rustduck at 200k nodes disagrees with T80 (292
positions), MCTS-3200 picks the T80 move 25.3%, Rustduck at 20k 24.7%, the policy alone
19.9%. No selector exists that knows when to trust the MCTS, so this is not yet a gain.

## Verdict against the kill criterion (PLAN.md) (21 Dec, before the search fixes; v0 was beaten later that day)

1. >= 55% vs v0 in 200 games at 10+0.1: **fail** (7.5% in 100 games; more games would not
   change it).
2. +100 Elo from 800 to 16k nodes: **provisional pass**, not final: Gumbel + NNUE-q8 value goes from +24 +-69 (800) to +242 +-111 (12800, 68 of 100 games), about +218 +-131; net-only value from -60 +-70 to +32 +-80 (76 games), about +92. Read the final lines of the 12800 logs before quoting it.
3. middlegame policy top-1 >= 30%: **pass** (32.9% r1, 34.0% r2).

So the T80 bootstrap fixed the policy (2.2x the old top-1) and made the search scale, but
CPU MCTS with these nets is far from alpha-beta per unit time. Per the plan: park the
"MCTS engine beats v0 at equal time" question; keep the hybrid track open.

## Next decisions (owner) (21 Dec, overtaken: see State above)

- Hybrid: the cheap tests are (a) the T80 policy as a root/ALL-node move-ordering prior in
  Rustduck (one bench-changing SPRT), (b) a short MCTS at the root only when Rustduck's root
  is unstable, judged first offline with decision_check on Rustduck's audit positions.
- Engine track (if wanted): PUCT interior is clearly better than the Gumbel interior here;
  int8/int16 SIMD inference (~3-5x sims/s), more data (only 6 partial hours used), and a value
  trained on leaf-like positions are the levers. None closes a 400-Elo time gap quickly.

## Iterating toward equal time (owner, 21 Dec evening: beat v0 at 10+0.1, >50% over 200 games)

One change at a time; sims/s and score logged after each. Speed figures are mcts_uci with
r1 (512/256) and the mixed value (net + NNUE after quiescence), 1 thread.

| Step | Change | Speed | Score |
|---|---|---|---|
| base | PUCT interior default, c64, mixq8 | desktop mid ~8k sims/s, bench ~30k | 10+0.1 vs v0 (desktop, loaded): 39 g, 0.256 |
| s2 | make/unmake capture-only quiescence (same values) | mid ~11k | - |
| s3 | 8-accumulator policy dot | mid ~12k, bench 40k | - |
| s4 | SEE < 0 skip + delta pruning in quiescence (q nodes/leaf 67 -> 14) | mid ~17-18k, bench 46k | 10+0.1 (desktop, loaded): 17 g, 0.353 (stopped, desktop overloaded) |
| s5 | Zobrist-keyed eval cache (400k entries) | seq 39k -> 51k | - |
| s6/l7 | NNUE state kept in tree positions | laptop single FEN 2.5x faster; desktop with game history 3x slower (root's stack replayed by every child); materialising the node accumulator first fixed half of it | dropped as default |
| l8 | `reset_to` refreshes through the Finny table (exact; unit test vs fresh positions) | laptop prof 8000 sims: nnue+q 241 -> 178 ms | plain tree positions again by default |
| QMODE | material-only capture search + NNUE at the quiet leaf (MCTS_QMODE=1) vs NNUE stand-pat q | same speed range | node-matched 3200 vs v0@800: q0 0.725, q1 0.740 (100 g each) |
| l9 | PUCT at the root too (no sequential halving, most-visited move) | same | node-matched 3200 vs v0@800: 0.900 (+382 +-129), cpuct 2.5 also 0.900, vs 0.74 with the Gumbel root |
| l10 | tree reuse across moves (PUCT root; subtree within two plies) + early stop when the best root move cannot be overtaken | seq run: 1.9k-4.5k root visits carried per move | 10+0.1 on the laptop: running |
| l10 result | laptop 10+0.1, stopped at 29 games | - | 0W 25D 4L, 0.431. Of 12 draws checked, 10 were won endgames (often Q vs bare K, +9 or more) drawn by the 50-move rule: a saturated value gives visits no direction to mate |
| l11 | conversion search for won reduced endgames (`src/endgame.rs`: alpha-beta, mate scores, repetitions as draws, material + pawn advance + mop-up eval; NNUE saturates there and was useless) when ahead >= 450 and the opponent has <= a rook of pieces | KQK, KRK, KRPK, KQK(corner) all mate vs v0 in 15-29 plies | **10+0.1 vs v0, laptop, openings 0-49 both colours: 100 games, 83W 5D 12L, 0.855 (+308 +-104)**. Second 100 (openings 50-99) stopped at 32 games, 26W 3D 3L (laptop load rose: other agents); CI copy queued (GitHub runner queue stalled account-wide, 21 Dec evening) |
| - | register-blocked f32 layer 2 (identical results) | trunk ~13% faster | - |
| l12 | int8 layer 2 by default: u8 activations (clip 2.0, p99.9 is 1.6) x i8 weights with per-output scales, `src/simd.rs` kernels NEON `sdot` (inline asm; the intrinsic is unstable) / AVX2 `maddubs` / scalar, runtime dispatch, kernel parity unit test (AVX2 checked in CI) | laptop trunk 9.7 -> 3.6 us, full eval 10.9 -> 5.4 us | parity vs float, 2043 game positions: top-1 policy 97.4%, mean abs value delta 0.003 (max 0.04); match pending |
| - | cached softmax priors in edges (no allocation in PUCT selection; identical moves) | with int8: 8000 sims at a middlegame 129-138 -> 91-96 ms (1.4x vs l11) | - |
| - | MCTS-solver (proven mates propagate; selection and root choice use them) and a policy logit bonus for checking moves (MCTS_CHECKBONUS, default 0) | - | bonus 1-2 finds Legal's mate (Nf6+, mate in 2) in 90-1300 sims, without it not in 8000; match test pending |
| - | (superseded) i16 layer 2 | trunk 8.3 -> 7.8 us only: layer 1 is 2 us, layer 2 dominates; scalar i8 without dot-product SIMD gains ~7% | needs NEON sdot / AVX2 maddubs to pay |

**Gate met (CI, 21 Dec 19:27-20:05 UTC, run 50878633472, l11-equivalent build, ubuntu runners,
openings 0-99 both colours): 200 games vs v0 at 10+0.1, 153W 15D 32L, score 0.802
[0.751, 0.854], Elo +244 [+191, +307].** Bench on the runner: 91k sims/s (24000 sims, 4000 x 6 positions).

**Calibration vs v1 (CI, run 50886706600, int8 + solver build, 10+0.1, openings 0-99 both colours):
200 games, 16W 56D 128L, score 0.220 [0.176, 0.264], Elo -220 [-268, -178].** The laptop's 0.316
over 38 games was optimistic. v0 -> MCTS -> v1 on CI: +244, then -220.

Levers toward v1, ranked by expected Elo per hour of work (estimates, before measurement):

| Rank | Lever | Expected | Cost | Notes |
|---|---|---|---|---|
| 1 | Tactical exploration: check-move prior bonus (built, MCTS_CHECKBONUS) with the solver | +20-60 | CI only | losses are mostly middlegame tactics (material drops, mating attacks); first CI test queued |
| 2 | More T80 data: r1 saw 24M positions (6 partial hours); 3-5x more, same net | +30-80 | ~3-5 h download/convert (light), 1-2 h Metal training | the policy/value are the engine; r2 (bigger) on the same data was flat, so data before size |
| 3 | Time management: spend more on unstable roots (best-move changes, low visit margin), less on forced/clear moves; early stop exists | +15-40 | 1-2 h, CI tests | cheap; MCTS uses t/25 + 0.8 inc flat |
| 4 | Net size vs speed: a smaller trunk (256/128) at ~2x sims vs r1 | -20..+40 | 1 h training per point | only after data (2); scaling at 800->12800 sims was +200, so speed matters |
| 5 | Value head trained on leaf-like positions (positions the tree evaluates, labelled by deeper search or game result) | +30-100, uncertain | a day: data generation on CI or idle machines, then training | mixed value (net + NNUE q) beat both alone; a better net value lets us drop NNUE (~40% of time) |
| 6 | Remaining SIMD: layer 1 int16 / incremental from the parent, int8 policy head | +10-25 | 2-4 h | layer 2 int8 done (1.4x sims) |
| 7 | Conversion search beyond reduced endgames | +0-15 | 1 h | remaining draws are mostly balanced endgames |

Toward v1 (CI, 200 games each at 10+0.1, openings 0-99 both colours):

| Step | Change | Score vs v1 | Elo |
|---|---|---|---|
| base | int8 layer 2 + solver (run 50886706600) | 0.220 [0.176, 0.264] | -220 |
| cb1 | check-move prior bonus 1.0 (run 50893879742); now default | 0.260 [0.212, 0.308] | -182 [-228, -141] |
| l1 | int16 layer 1 (speed, eval 5.4 -> 4.1 us) (run 50906535523) | 0.292 [0.241, 0.344] | -153 [-199, -112] |
| tm | + MCTS_TMEXT=1 (one 1x extension on unstable roots), same run | 0.275 [0.228, 0.322] | -168: no gain, stays off |
| vmix | r3, net weight 0.7 in the mixed value (run 50916477581) | 0.242 [0.198, 0.287] | -198: much worse; the NNUE half matters |
| cpuct | r3, CPUCT 2.5 (same run) | 0.362 [0.314, 0.411] | -98 [-136, -62]: +19 vs 1.5, within noise |
| cpuct400 | r3, CPUCT 1.5 vs 2.5, 400 games each (run 50927755202) | 0.320 [0.285, 0.355] vs **0.375 [0.338, 0.412]** | -131 vs **-89**: CPUCT 2.5 is now the default |
| eqsims | r4 vs r3 at equal simulations (3200/move, 400 games, run 50937637544) | 0.531 [0.491, 0.572] | +22 [-6, +50]: r4 is a little better per simulation, not enough to pay its 1.6x eval cost |
| value | r3 with NNUE + capture search alone as the value (same run, 400 games) | 0.225 [0.192, 0.258] | -215: far worse than the mix (0.320 at CPUCT 1.5), although NNUE+q ranks leaves better against Rustduck labels. The leaf-label metric does not predict playing strength: the game-trained net value carries something the search needs |
| size | r4: 1024/256 on the same 54M set, 60k steps (Metal, ~75 min at 75-90k pos/s). Held-out: top-1 37.8% (r3 36.2%), plies 20-79 35.6% (34.2%), logloss 0.742 (0.747), AUC 0.857 (0.856); int8 parity 96.8%. Eval 7.2 us vs r3 4.5 us (1.6x) (run 50921914711) | 0.300 [0.252, 0.348] | -147: worse than r3 (0.343); the 1.6x eval cost outweighs +1.4 points top-1 |
| vmix | r3, net weight 0.3 (same run) | 0.300 [0.251, 0.349] | -147: worse; 0.5 stays |
| long | r5: r3 shape, 120k steps instead of 60k (Metal, ~2 h with other load). Held-out: top-1 37.1% (r3 36.2%), plies 20-79 34.9% (34.2%), logloss 0.743 (0.747); same speed as r3; int8 parity 95.6% | r5 rows below | |
| data | r3: same 512/256 net on 54M positions (r1: 24M; more July 2024 hours), externally shuffled, 60k steps x 4096 on Metal (~35 min). Held-out hour: top-1 36.2% (r1 34.7%), plies 20-79 34.2% (32.5%), value logloss 0.747 (0.754), AUC 0.856 (0.851). int8 parity 95.7% top-1 (run 50913487559) | 0.343 [0.292, 0.393] | -113 [-154, -76] |
| cb2 | r3, check bonus 2 at CPUCT 1.5, 400 games (run 50937637544) | 0.329 [0.294, 0.364] | -124: not told apart from bonus 1 (0.320) here; later, one against the other, 2 scored -39 +-34 (below); stays 1 |
| r5 | r5 at CPUCT 1.5, 400 games (run 50943636307; old selection) | 0.336 [0.301, 0.372] | -118: r3 had 0.320, a difference within noise |

## Selection fixes (22 Dec, night): self-play at equal simulations

Laptop, `selfm.sh`-style: both sides net r3, 3200 simulations a move, 400 games (200 openings,
both colours) unless noted. Equal simulations, so speed does not count; CI at 10+0.1 decides.

| Change | Score vs the version before it | Elo |
|---|---|---|
| **First selection follows the prior.** With no visited move the exploration term sqrt(sum N) was 0, all moves tied and the first *generated* move was searched: a wasted evaluation at nearly every expanded node | 0.664 | **+118 +-36** |
| First-play reduction 0.3: unvisited moves start at node value - 0.3 sqrt(prior mass visited), not at the node value | 0.631 | **+93 +-35** |
| first-play reduction 0.6 vs 0.3 | 0.459 | -29 +-34 (no) |
| CPUCT 1.8 vs 2.5, both with 0.3 | 0.585 | +60 +-35 |
| same at 16,000 simulations, 200 games | 0.507 | +5 +-49 |
| CPUCT 1.2 vs 1.8 | 0.446 | -38 +-34 (no) |
| net r5, CPUCT 1.8: policy temperature 1.3 vs 1 | 0.501 | +1 +-34 (no) |
| net r5, CPUCT 1.8: first-play reduction 0.2 vs 0.3 | 0.486 | -10 +-34 (no) |
| net r5, CPUCT 1.8: net weight in the value (`MCTS_VMIX`) 0.35 vs 0.5 | 0.569 | **+48 +-35** |
| same, 0.65 vs 0.5 | 0.400 | -70 +-35 (no) |
| same, no check bonus vs bonus 1 | 0.386 | -80 +-35 (the bonus stays) |
| net weight 0.2 vs 0.35 | 0.486 | -10 +-34 (no) |
| check bonus 2 vs 1 (net weight 0.35) | 0.444 | -39 +-34 (no) |

**v2, first reading (CI, 10+0.1, run 50953588224; r5, net weight still 0.5): 400 games, 75W 174D 151L,
0.405 [0.369, 0.441], Elo -67 [-93, -41].** Net weight 0.35 (run 50956304776): 0.417 [0.382, 0.453],
-58 [-84, -33], the same within noise. More clock per move (run 50958625953): t/12 0.419 [0.386, 0.452], -57;
**t/8 0.472 [0.437, 0.508], -19 [-44, +5]**, no time losses.
**With the value net v1 (run 50966002348): t/8 0.486 [0.451, 0.522], -10 [-34, +15]**; t/5 0.472 [0.437, 0.508],
-19. t/8 is the default now. CPUCT 2.5 instead of 1.8 (run 50972926707): 0.494 [0.460, 0.528], no difference.

**v1 beaten at equal time (CI, 10+0.1, run 50950866033): r5, both fixes, CPUCT 1.8 (now the
default): 400 games, 148W 163D 89L, 0.574 [0.537, 0.611], Elo +52 [+26, +78].** All decisive games
ended in checkmate. The same net with the old selection at CPUCT 2.5: 0.419 [0.383, 0.454], -57
(r3 there: 0.375; r5 probably better, about 1.7 standard errors). The base net is r5 from here on.
r6 (value target 0.3 result + 0.7 root) equals r3 on every held-out number: no match played.

Earlier search constants in this file (CPUCT, VMIX, check bonus, net sizes) were measured with the
broken first selection, so they may not hold any more.

## Stage 1: separate nets (measured before building)

- With first-play reduction 46-51% of the evaluated leaves are visited again (34-40% without);
  only those need a policy (`MCTS_PROF=1`).
- Time per evaluated leaf (laptop, 30k simulations): net ~45%, NNUE + captures ~20%, tree ~35%.
- Inference (laptop, loaded): r3 7.2 us, value-only 512/32 1.7 us, policy-only 512/256 5.8 us,
  1024/256 10.6 us, 1024/512 16.4 us, 2048/256 17.2 us. So value 512/32 + policy 1024/256 at half the
  leaves costs about what r3 costs now.
- Built: `MCTS_VNET` (value net at every leaf, `MCTS_NET` then gives only policies, computed when a
  node is visited again), format MCNET2, threat inputs (6 states per piece: attacked, attacked by a
  lesser piece, x defended; same number of active inputs), `train2.py` (`--heads 1` policy, `2` value).
- Data: packed buckets (`src/pack.rs`, 57.6 B per position; `convert repack`, `--pack`, `unpack`),
  hours spread over April-December 2024 (never March, never 26 July).
- **v1 (value net, threat inputs, 512/32, 30k steps x 4096 on 60-100M positions):** held-out log loss
  0.727, AUC 0.864 (r3: 0.747, 0.856) at 1.7 us against 7.2. With r5 as the policy net the search runs
  1.145x as many simulations. int8 parity: mean value difference 0.004, max 0.025. Self-play at 3200 sims vs r5
  alone: 0.539, +27 +-34 (400 games), before counting the speed. CI vs v2 at t/12 (run 50960715728): 0.459 [0.423, 0.494], -29, against
  0.419 for r5 alone. Net weight 0.55 vs 0.35 with it: 0.466 (no).
- **p1 (policy net, threat inputs, 1024/256, 50k steps x 4096 on 100-170M positions):** held-out top-1
  40.2%, plies 20-79 38.2% (r5: 37.1%, 34.9%), policy loss 2.291. int8 vs float top-1 agreement 94.7%.
  Search ~6% slower than with r5 as the policy. Its 30k-step snapshot vs r5 as the policy at equal
  simulations: 0.570, +49 +-35 (400 games).
  **CI vs v2 at 10+0.1 with value net v1 (run 50977175763): 400 games, 111W 200D 89L, 0.527 [0.493, 0.562],
  Elo +19 [-5, +43]:** ahead of v2, not yet beyond the noise.
- v2 (value net, 1024/32, 50k steps, the data of p1 and later hours): held-out log loss 0.719, AUC 0.869.
  Self-play vs v1 with p1 (300 games, equal simulations): 0.535, +24 +-40; the search is 8% slower.
  **CI vs v2-engine (run 50995472562): 0.525 [0.490, 0.560], the same as with v1 (0.527): v1 stays**, it is
  smaller and faster.
- p1b (p1 trained 40k steps more, half the learning rate, on all 210M positions): held-out top-1 40.7%,
  plies 20-79 38.6%, policy loss 2.275 (p1: 40.2%, 38.2%, 2.291); same speed. CI vs v2-engine: queued.
- **Why p1 is better: the threat inputs** (mcts-nets, 22 Dec; policy only, 1024/256, 10,000 steps, 41M positions,
  everything else equal): held-out loss 2.379 with them (two seeds 0.0002 apart) against 2.452 with plain inputs;
  middlegame top-1 35.6% against 32.4%. Short runs: the gain at full length is not measured.
- `MCTS_TIMED=1` (a deadline instead of a simulation budget on a clock) at t/6 with r5 + v1
  (run 50973557546): 0.435 [0.398, 0.472], worse than the budget at t/8 (0.486): off.
- Clock use: with t/25 a move the engine kept 7-8 of its 10 s after 40 moves (decided searches stop
  early); with t/12 about 5 s. `MCTS_TMDIV`, CI test of 12 and 8 vs v2 queued.

Lever 5, value from the positions the search evaluates (22 Dec, night). Leaves: 1% of the
leaves the r3 MCTS evaluated in self-play at 800 sims (`MCTS_DUMP`), split by game (every
10th game held out). Labels from **our own engine, Rustduck 1.0**, at fixed nodes, 1 thread:
1k nodes 497/s, 5k 176/s, 100k 11.6/s; mean |expected-score difference| vs 100k: 0.039 (1k),
0.019 (5k). Held-out: 3,000 leaves labelled at 100k nodes; metric = Spearman rank correlation
and calibrated log loss against sigmoid(cp/250) (`vmeasure.py`):

| Value | Spearman | Calibrated logloss (excess) |
|---|---|---|
| r3 net value (game-trained) | 0.692 | 0.511 (0.153) |
| NNUE + material capture search (Rustduck net) | **0.893** | **0.422 (0.064)** |
| mix 0.5/0.5 (today's default) | 0.865 | 0.442 (0.084) |
| r3 value head retrained on 64k labelled leaves, trunk frozen | 0.735 | 0.493 |
| same, trunk trained too (64k leaves) | 0.762 | 0.483 |
| same, trunk trained, 179k leaves | 0.765 | 0.480 |

So (measured): the borrowed NNUE + capture search is a much better leaf value than our net's
value, and the mix is worse than NNUE alone on leaves. Retraining our value on leaf labels
closes only a small part of the gap and the data curve is flat from 64k to 179k: the shared
512-wide policy trunk on 772 piece-square inputs does not see tactics the way the NNUE (king
buckets, trained on billions of positions) plus a capture search does. Dropping the NNUE is
not in reach this way. The other direction failed too: NNUE + q alone as the value scored
0.225 vs v1 against 0.320 for the mix (400 games each), so the leaf-label metric is not a
usable gate for value changes; games are.

Desktop clock matches of earlier builds (finished/stopped 21 Dec evening, loaded desktop):
PUCT base 200 games 8W 118D 74L 0.335; s4 (SEE-pruned q) 165 games 9W 129D 27L 0.445. Both
pre-conversion: mostly drawn won endgames.

Calibration vs v1 (~2810 anchor, ~2705 CI-matched), l11, laptop 10+0.1, stopped at 38 games
(load rising): 8W 8D 22L, 0.316 (about -130 Elo; very wide interval). Note the vs-v0 score
implies roughly 2130 on v0's scale, so v1 at -130 is not transitive with the anchor ratings:
the ratings were measured at 50 ms/move, and v0's scale may not hold at 10+0.1. CI repeats
both before anything counts.

Net inference cost (netbench, laptop): trunk 8.4 us, full eval 9.7 us per position; layer 2
(512x256) is ~75% of it. Next speed lever: SIMD i8/i16 layer 2 (NEON on the laptop, AVX2 on CI
and the desktop, runtime dispatch, scalar fallback, parity test vs float). Owner, 21 Dec: CPU
inference/training rather than Metal unless Metal already works and is clearly faster.

Equal-time matches ran on engine-learning CI (`mcts-match.yml`, removed on 30 December: it knew only the older
nets; matches now go through `.github/workflows/mcts-opponents.yml` and `ci-opponents.json`; summary with a 95%
interval) or on the laptop (2 games at a time). The desktop is closed to this work (overloaded).
The r1 net is committed (`nets/r1.mcn`, 6.4 MB) so CI can use it; the NNUE value net comes from
Rustduck commit c4d48286, md5-checked.

## Loss ledger, tactical probe, graph (22 Dec)

Data, rules (written before classifying) and tools: `../gumbel-search/match/ledger/`. Stockfish is only the judge.

**Why 100 games were lost to v2-engine** (p1 + v1, 10+0.1; the one decisive move per game): 55 value errors (our own
40k-simulation searches prefer the bad move, and 320k still plays a bad one), 19 too few simulations, 11 policy misses,
7 gradual, 4 not reproduced, 4 selection. Value errors are early: 36 before ply 40, 16 in plies 40-79, 3 later. Alpha-beta
(v2-engine) sees 100 cp by depth 4 in 15 of the 55, by depth 10 in 39. Time trouble could not be judged (no clock times).

**Tactical probe** (`MCTS_PROBE=0.5`; removed after question 11, last in 6897e05): a small alpha-beta beside the tree; its score is mixed into
the root moves it examined. Raising priors alone cured 1 of 19 value errors, so the score has to count.
- Lost positions not used for its design (61): good moves 2 -> 24; control change 2; twice the simulations 2; VRESOLVE 10.
- 2,000 general positions at equal time (35,700 against 40,000 simulations), judged change in expected score per move:
  **+4.7e-3 [+1.8, +7.7]**; moves better by over 0.15: 44, worse: 19. First 1,000 +3.2 [-0.7, +7.0], second +6.3 [+1.8, +10.7].
- **The tool failed its own calibration**: twice the simulations +1.2e-3 [-0.05, +2.5], half -1.0 [-2.7, +0.8], net weight
  0.65 (known worse in games) -0.5 [-3.2, +2.2]: right signs, too little power. So this justifies a match, not adoption.
- It needs Rustduck's NNUE: with our value net -2.0 [-6.0, +2.1] (1,000), with material only -7.3 [-11.3, -3.2] (2,000),
  although material did best on the lost positions (27 of 61). Lost positions alone mislead.

**VRESOLVE** at net weight 0.65, same tool: -4.9e-3 [-8.6, -1.2] (1,000 positions, 40k simulations each); the probe on top of it +5.3 [+0.3, +10.3].

**Transposition graph** (`MCTS_GRAPH`): dropped. Over 791 searches of 20 replayed games second copies of a position take 9.2%
of the visits before ply 40, 9.9% to ply 80, 14.6% later; at about equal time -0.2e-3 [-2.4, +2.1].

**Mate in one** (`MCTS_MATE1`): 18,400 hits, 0 false; 19,558 other positions, 0 missed. Cost on the reworked board +2.2% +-2.5
(control -0.5%), before it +3.5% +-1.9: not shown to be under 1%, off.

## Old: where the running jobs were (21 Dec, ~20:40 UTC; finished or stopped)

- Desktop `~/agent-runs/mcts/`: `nm-r1-mixq-c64-12800.log`, `nm-r1-mixq-c64-puct-12800.log`,
  `nm-r2-mixq-c64-puct-800.log` (1 thread each; `tail -n1` shows the running score, FINAL
  when done). Clock match result: `tc-r1-mixq-c64.log`.
- Laptop scratch `runs/nm-r1-net-c64-12800.log` (1 thread).
