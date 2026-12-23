# Handoff (23 December, ~20:22 UTC)

Read `README.md` for results and conditions. This file is the working state.

## Order of work (agreed with the coordinator, carries over)

GPU search is the evening's priority. The 1080 Ti is ours until 23:55 UTC (trainer
stopped, keeps ~3.1 GB, resumes itself at 00:00; never signal it). Power limit
stays 150 W. No `nets-gpu.lock` needed tonight. If finished early:
`touch ~/agent-runs/gpu-search/RELEASE`. About 22:35 the desktop runs ~5 min of
CPU checks: at most 2 CPU threads there. Short message to the coordinator at each
point below, or if stuck over 45 minutes.

1. Rustduck's shipped net on the card. **Done and exact** (see below); speed and
   games/h not yet measured.
2. A floor answer for point 4 with the existing search plus that net (node
   multiplier from matches against Rustduck). **Not started.**
3. The exact search port on the card (with everything, identical to the CPU
   port). **Not started**; design below. Coordinator's original list then:
   equal-time ranking (small, medium, full) measured on the card with table
   sizes chosen by bytes per game against lanes; desktop card for matches once
   identity holds.
4. One figure: games/h of equal quality on the card against the desktop CPU's 12
   threads with Rustduck at 1,000 and 5,000 nodes (equal quality = level match
   and similar blunder rate).

## Pieces and what is exact against what

| piece | files | exactness |
|---|---|---|
| Prototype search, state machine, shared by CPU, Metal, CUDA | `chess.h`, `search.h`, `net.h`, `selfplay.h` | CPU = Metal = CUDA (positions and whole games) |
| Metal programs | `search_main.mm`, `gpu_batch.h`, `kernels.metal`, `player.mm`, `netbench.mm` | - |
| Plain trained nets (768->W)x2->8 | `train.sh`, `netcheck.mm`, `bin/nets/w*.bin` | = trainer's loss; card = CPU at 256 and 1024 |
| CUDA program (batched: search kernel + net kernels, self-play loop) | `cuda/search.cu`, `cuda/shim.h` (CPU stand-in), `cuda/build.sh`, `cuda/check.sh` | see above |
| Rustduck's shipped net in chunk functions | `port/rd_net.h`, `port/netcheck.cpp`; CUDA `update_k`+`eval_k` under `-DRD_NET` | = Rustduck eval on 20,000 positions; card prototype search = CPU prototype with `--rustduck-eval`, 256/256 positions plain and final |
| Exact CPU port of Rustduck's search (recursive C++) | `port/rd_search.h`, `port/bridge_prim.rs`, `port/oracle.mm`, `port/edge.fen` | = Rustduck e9f66702 cold: move, score, depth, nodes on 13,600+ searches |
| Table ablation on that port | `port/match.mm`, `port/ablate.sh` | running, see below |
| Strength/quality scripts | `strength.sh`, `ablate.sh`, `tune.sh`, `goal2.py`; `bin/quality.sh` (ignored by git) | - |

Unfinished: the 128-game card check of the shipped net (result at the end of this
file if it arrived), the ablation's last rows, README sections for the net on the
card and the ablation (not written).

## Build and check

Mac (2 CPU threads):

```sh
BUILD_JOBS=2 ./build.sh                                   # Metal programs, search_w*/n*
./build_rustduck.sh /path/to/rustduck e9f66702            # bridge (2a8d1013 was used for the earlier strength tables)
port/build.sh                                             # oracle, port_match, netcheck_rd
git -C /path/to/rustduck show e9f66702:net/nnue.bin > bin/rustduck.nnue
./bin/netcheck_rd bin/rustduck.nnue 20000
./bin/oracle --n 2000 --nodes 5000                        # also --nodes 0 --depth 10, --history 24, --fens port/edge.fen
cuda/build.sh emu rd    # or emu 0 / emu 256
./bin/search_emurd --net bin/rustduck.nnue --n 64 --nodes 1000 --seed 9 --lanes 16 --features 1574911 --show
./bin/search_w0 --n 64 --nodes 1000 --seed 9 --rustduck-eval --cpu 1 --features all,hist,keep,part --show   # must agree
```

References for card checks (`bin/desk/`, made on the Mac): `refrd-{plain,final}.txt`
(256 positions, seed 9), `rd-final.games` (128 games), `ref{256,1024}-*.txt`,
`w*-*.games`, `starts.bin` (16,384 balanced 8-ply openings).
Feature bits: plain 0, final `all,hist,keep,part` = 1574911 (526335 without `keep`).

Desktop (folder `~/agent-runs/gpu-search`, a plain copy of the files, no git).
Copy with plain `ssh ... 'tar xzf - -C ~/agent-runs/gpu-search'` under a local
time limit: `dssh` discards stdin. Build:

```sh
export PATH=$HOME/cuda-12.8/bin:$PATH:/usr/lib/wsl/lib
NVCC="nice -n 19 taskset -c 0,1 nvcc -arch=sm_61" sh cuda/build.sh cuda rd     # or cuda 0 / 256 / 1024
bin/search_cudard --net bin/rustduck.nnue --n 256 --nodes 1000 --seed 9 --lanes 256 --features 0 --show
bin/search_cudard --net bin/rustduck.nnue --features 1574911 --nodes 1000 --starts bin/desk/starts.bin \
    --n 16384 --lanes 8192 --seconds 30        # prints RESULT ... mnps plies_s
```

`--fmad=false` is in `build.sh` and is required (the head's float tail).
`cuda/card_run.sh`, `card_run2.sh` are the earlier timing scripts.
Games/h: plies/s x 3600 / plies per game (or nodes/s / nodes per game from the
Mac's full games); the loop starts all games at ply 0, so short windows see
opening positions.

## Card pitfalls found

- `LAUNCH(kernel, 1, ...)` runs 256 threads. `prepare_k` must act in one thread
  only. The stand-in now rounds launches up the same way.
- 16-bit loads by one thread per request: 10-20x slower (32-byte access units).
  A warp per request with 16-byte loads; structs must be `alignas(16)`.
- The root accumulator rebuild done serially in `search_init` stalled whole
  warps (3x at 1024). It is request type 4 now.
- A kernel must not write an accumulator and read other lanes' parts of it in the
  same launch: `update_k` and `eval_k` are separate launches.
- Kernels are compiled for Metal at run time from `bin/kernels` (copied by
  `build.sh`): never run an old binary against edited sources.
- Self-play comparisons need adjudication on both sides.
- Memory with the paused trainer: about 8.1 GB free of 11.

## Shipped net on the card: design as built

- File as it is: 64 blocks x 768 x 1536 int8 rows (shift from the header), bias,
  output weights, head words. Neuron reordering is not applied (values are
  unchanged by it). Weights 76 MB, shared.
- Accumulators int16, `(S_MAXPLY+2) x 2 x 1536` a lane = 307 KB at 48 plies;
  with 99.5 KB of lane state about 407 KB a lane, plus 80 KB a game with kept
  state. About 12,000 lanes should fit beside the paused trainer
  (1,024/4,096/8,192/12,288 are the lane counts to time).
- `update_k`: rows from parent (`L->st[ply]`) and child (`L->cur`) bitboard
  differences; a perspective whose context (king bucket, mirror, faced-material
  band) changed is rebuilt from the bias. 16 values a thread, 3 chunks a lane.
  No accumulator cache.
- `eval_k`: 192 chunks of 8 pairs (linear SCReLU terms and first head layer),
  warp reduction by shuffle, float tail and f64 rounding in lane 31. Result is
  Rustduck's static eval (net / 2).
- Possible savings if lanes matter: fewer plies of accumulator, or lazy updates.

## Search port on the card: design (not started)

- The recursion must become a per-lane state machine like `search.h` (a warp per
  search would waste 31 lanes; per-thread recursion cannot batch the net).
- Frames per ply hold: depth, alpha, beta, key, prev move, flags (check, pv,
  cut, tt_pv, improving), the probed entry, raw/corrected eval and corr slots,
  picker state (stage, list bounds), best, best move, tried lists, and the
  continuation point. Resume points: after root child, null child, probcut qs,
  probcut search, singular verification, first child, reduced, zero-window,
  full-window, qs child; `quiescence` entered from `negamax` without counting a
  node.
- Move lists in a per-lane arena; keep generation order, since ties go to the
  first best and `take_best` moves the last entry into the gap.
- Primitives to write and match Rustduck exactly: move generation **order**
  (`movegen.rs`, including `generate_legal_moves_with` and captures-only),
  `see` (value, used in ordering) and `see_ge`, zobrist keys
  (`Zobrist::new`, splitmix64 from 0x9e3779b97f4a7c15), `child_hash` and
  `null_move_hash`, upcoming-repetition detection (`cycle.rs`), insufficient
  material, stalemate, threat maps, `gives_check`.
- Test each primitive on the CPU against `bridge_prim.rs` calls, then the state
  machine against the recursive `rd_search.h` (node trace: `Search::trace`).
- Table sizes from the ablation: at 1,000-5,000 nodes, cold, a 2,048-entry table
  (`tt=9`) costs nothing measurable, a 1,024-entry correction table (`corr=10`)
  nothing, a 4,096-entry continuation history about 5 Elo, none about the same.

## Numbers to carry

Card, final prototype search, M nodes/s at 4,096/8,192/16,384 lanes: width 256
4.13/5.91/7.62 (131 W); width 1,024 3.76/5.22 (136 W). No net: plain 22.4, final
12.2. Same-net gap to Rustduck (prototype, kept state): 60/104/159 Elo at
1,000/2,000/5,000 nodes. Rustduck self-play blunders per 100 moves 2.02 (1,000
nodes) and 0.80 (5,000), judged at 50,000.

## Running jobs

- Mac, PID 1004 (`sh port/ablate.sh 400 bin/desk/starts.bin bin/port_ablate.log`,
  children `port_match`, 2 threads): the table ablation. Appends one line per
  match to `bin/port_ablate.log`; 13 variants x 1,000/2,000/5,000 nodes; about 20
  of 39 done at 20:21 (remaining: corr=0 5000, counter, capture, threat,
  singular, probcut, the combined small set). **Leave it running.** Do not edit
  `port/ablate.sh` while it runs.
- No other job of this agent is left once the card check ends.

## Card games check with the shipped net

RESULT w=1536 features=1574911 games=128 lanes=128 seconds=137.9 plies=17830 nodes=17696482 mnps=0.128 plies_s=129.3 IDENTICAL 128 of 128 games games 138s 
(128 games, 128 lanes, 200 s limit; an empty or missing IDENTICAL line means it hit the limit: rerun with more time or fewer games.)
