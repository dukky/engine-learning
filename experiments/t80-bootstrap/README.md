# t80-bootstrap: a policy + value net trained for search (21 Dec 2026)

Side bet, branch `mcts-bootstrap-t80`. Plan and the kill criterion (fixed before any
result): `PLAN.md`. Data licence: `CREDITS.md` (Lc0 test80, ODbL 1.0 / DbCL 1.0).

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

## Verdict against the kill criterion (PLAN.md)

1. >= 55% vs v0 in 200 games at 10+0.1: **fail** (7.5% in 100 games; more games would not
   change it).
2. +100 Elo from 800 to 16k nodes: **provisional pass**, not final: Gumbel + NNUE-q8 value goes from +24 +-69 (800) to +242 +-111 (12800, 68 of 100 games), about +218 +-131; net-only value from -60 +-70 to +32 +-80 (76 games), about +92. Read the final lines of the 12800 logs before quoting it.
3. middlegame policy top-1 >= 30%: **pass** (32.9% r1, 34.0% r2).

So the T80 bootstrap fixed the policy (2.2x the old top-1) and made the search scale, but
CPU MCTS with these nets is far from alpha-beta per unit time. Per the plan: park the
"MCTS engine beats v0 at equal time" question; keep the hybrid track open.

## Next decisions (owner)

- Hybrid: the cheap tests are (a) the T80 policy as a root/ALL-node move-ordering prior in
  Rustduck (one bench-changing SPRT), (b) a short MCTS at the root only when Rustduck's root
  is unstable, judged first offline with decision_check on Rustduck's audit positions.
- Engine track (if wanted): PUCT interior is clearly better than the Gumbel interior here;
  int8/int16 SIMD inference (~3-5x sims/s), more data (only 6 partial hours used), and a value
  trained on leaf-like positions are the levers. None closes a 400-Elo time gap quickly.

## Where the running jobs are (21 Dec, ~20:40 UTC)

- Desktop `~/agent-runs/mcts/`: `nm-r1-mixq-c64-12800.log`, `nm-r1-mixq-c64-puct-12800.log`,
  `nm-r2-mixq-c64-puct-800.log` (1 thread each; `tail -n1` shows the running score, FINAL
  when done). Clock match result: `tc-r1-mixq-c64.log`.
- Laptop scratch `runs/nm-r1-net-c64-12800.log` (1 thread).
