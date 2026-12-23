# Fast policy training on the GTX 1080 Ti

`train_policy.py` trains the same net as `train2.py --heads 1 --inputs fine` (same data stream, loss, AdamW, schedule,
`.pt` and `.mcn` files) with hand-written kernels (`kernels.cu`, called through ctypes on PyTorch's own stream). PyTorch keeps the
memory, the three dense products, the evaluation and the export.

    CUDA_HOME=~/cuda-12.8 ./build.sh          # libpolicy.so; CUDA 12, no root
    FAST=1 ../run.sh NAME --heads 1 --h1 1024 --h2 256 --inputs fine --seed 1 --steps N --val "$DATA/val200k.f"
    python3 check.py RECORDS [WEIGHTS.pt]     # gradients, optimiser and 20 steps against train2.py; rules in its header
    python3 profile_train2.py RECORDS [fused,merged]        # time per part of train2.py
    python3 train_policy.py ... --profile     # the same for the kernels

`--exact-order` sums in a fixed order; without it the last bits differ from run to run (as in train2.py).

## Measured, 23 December 2026 (1024/256, 18 states, batch 4096, 150 W, CPU threads 4-7)

| positions/s | |
|---|---|
| `train2.py` as it was (policy-18) | 118,000 |
| `--fast ahead` (read ahead) | 121,000 |
| `--fast ahead,fused` (plus fused AdamW) | 131,000 |
| `--fast ahead,fused,merged` (plus one summed input table) | 190,000 |
| `train_policy.py` | 720,000 |

Milliseconds per step, the GPU waited for after each part (so the sum is a little more than a step takes). The floor is an estimate:
bytes that must move at 400 GB/s (900 GB/s from the L2 cache), arithmetic at 10 TFLOP/s.

| part | train2.py | kernels | floor | what bounds it |
|---|---|---|---|---|
| upload, decode, lists | 3.2 | 0.8 | 0.3 | 1.6 MB per batch over PCIe |
| input layer forward | 8.2 | 0.44 | 0.4 | ~20 rows of 4 KB per position, mostly from L2 |
| dense layer, both ways | 1.8 | 1.2 | 0.6 | 6.4 GFLOP |
| policy output, loss, both ways | 6.1 | 0.9 | 0.5 | ~28 legal moves x 1 KB per position, three times |
| input layer backward | 12.1 | 1.3 | 0.9 | ~20 rows of 4 KB per position from memory |
| AdamW | 5.5 | 2.0 | 1.5 | 0.6 GB read and written |
| sum | 36.9 | 6.6 | 4.2 | |

What paid: one row per piece from a table of sums (`base + mid + thr`) instead of three, and the gradients of `base` and `mid` summed from
that table's; logits of the legal moves only; gradient sums from lists per row instead of PyTorch's sort; one AdamW pass that also writes the table.
What lost: legal moves only *inside PyTorch* (its backward sorts 262,144 rows: 36 ms).
Not done: half-precision rows and exact skipping of untouched rows (both pay in Rustduck's trainer; at most ~1 ms here).

## Equal learning

`check.py`: PASS with fresh and with policy-18's weights (its first two runs failed; the reasons are in its header). Six paired runs, 10,000 steps
(41M positions), held-out loss on val200k.f:

| seed | train2.py | kernels |
|---|---|---|
| 1 | 2.3571 | 2.3580 |
| 2 | 2.3564 | 2.3562 |
| 3 | 2.3576 | 2.3577 |
| mean | 2.3570 | 2.3573 |

The mean difference (+0.0003) is smaller than the spread between seeds (0.0012); 115,000 against 724,000 positions/s in these runs, GPU 97% busy.
Not shown: a full-length run against policy-18.
