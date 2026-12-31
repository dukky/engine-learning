# gpu-eval: does a GPU pay for the MCTS?

- `geval.swift` (Metal) and `geval.cu` (CUDA 12.x + cuBLAS): evaluate the policy and value nets in batches behind one C
  interface. `gumbel-search/src/gpu.rs` loads the library at run time (`MCTS_GPU=path`), so the engine has no new dependency.
  Checked with `mcts_uci gpuparity` (Metal; the CUDA library is built but has not run yet).
- `bench.swift`, `bench.cu`: positions per second by batch and net shape, random weights.
- `GPU_OUT=dir cargo build --release` builds the Metal parts; the CUDA commands are at the top of the `.cu` files.
- `M3-2026-12-31.md`: Lc0 on the laptop's GPU against our engine on its CPU; `local_match.py`, `uci_speed.py`.
- Search: `MCTS_BATCH` leaves per batch, `MCTS_BDEPTH` batches outstanding, `MCTS_VLOSS`.

## Measured, 22 Dec 2026 (M3 laptop, bursts of 0.25-0.3 s per figure, half precision)

Simulations per second, today's nets (p1 + v1), three middlegames, four alternating rounds: CPU 294-310k; GPU 64 leaves x 2
batches 274-280k, 128 x 2 386-388k, 256 x 2 415-418k. Match results: `../t80-bootstrap/MATCHES.md`, G1 and G2.

| Net | M multiply-adds | batch 8 | 32 | 128 | 512 | (positions/s, 3 batches in flight; one policy-shaped net) |
|---|---:|---:|---:|---:|---:|---|
| 1024/256 (p1's shape) | 0.3 | 137k | 457k | 939k | 1335k | |
| 4096/1024 | 4.4 | 47k | 107k | 153k | 207k | |
| 8192/1024 | 8.7 | 28k | 63k | 89k | 103k | |
| attention 64 wide, 2 layers | 6.1 | 37k | 96k | 120k | 137k | |
| convolution 64 planes, 3 blocks | 15 | 55k | 80k | 108k | 96k | |
| attention 128 x 4 | 39 | 17k | 23k | 27k | 29k | |
| convolution 128 x 6 | 115 | 11k | 14k | 16k | 16k | |

One batch at a time costs at least 0.3-0.6 ms, whatever its size. Only 9-16k of 32k simulations needed a net evaluation.

Policy pilot (`../t80-bootstrap/board_net.py`), 41M positions, one seed, held-out loss / plies 20-79 top-1: convolution 64 x 3
(0.25M parameters) 2.282 / 38.9%; control 1024/256 at the same budget 2.379 / 35.6%. Training ran at 11-13k positions/s on the
M3 (PyTorch). No game has been played with it.

## GTX 1080 Ti with today's engine, 23 Dec 2026 (150 W; OpenBench on 4 CPU threads meanwhile; `gtx1080ti-1223.log`, `gpuwin.sh`)

policy-2048-long on the card, own-B and the NNUE on the CPU, one CPU thread, 300,000 simulations on each of three middlegames, two rounds. Parity with the CPU's float net exact.

- In the search: best 128 x 2 leaves, 233,000 evaluated positions/s; CPU alone 318,000 (1 thread), 794,000 (4), 1,000,000 (6).
- The CPU side is the limit: of 1.03 s for 300,000 leaves (batch 256 x 2, one position), 0.49 s choosing leaves, 0.25 s expanding and backing up, 0.18 s inputs, 0.10 s values,
  0.02 s waiting for the card. Only 59,000 of the 299,000 leaves needed the net, the others were in the cache.
- Net alone, best batch: 2048/256 870,000 positions/s, 4096/512 399,000, 8192/1024 161,000, 16384/2048 53,000, convolution 64 x 3 85,000.
- An extra net of random weights in every batch of the search: 8192/1024 177,000 to 217,000 positions/s, 16384/2048 88,000 to 105,000.
- **Verdict: no use for today's net on any card.** A GPU version would need a multi-threaded tree that feeds the card, a much larger net (4 times the width, or a convolution),
  and a batching loss that is small at real search sizes: question G3 in `../t80-bootstrap/MATCHES.md`. No GPU engine is built before that.

