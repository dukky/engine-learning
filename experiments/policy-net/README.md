# policy-net foundations

Foundations for the tiny policy net used by the Gumbel-MCTS experiment
(and potentially a root-only prior in Rustduck later). This directory has the
data format, a label generator that can drive any UCI engine, two trainers
(PyTorch for the desktop GPU, pure numpy for smoke tests anywhere), the
quantised `.rdpol` export, and parity tests against the Rust inference.

## Model

Factorised move policy, 768 → 256 (ReLU) → 128 = 64 + 64 logits:

```text
input   768 binary piece-square features
        index = rel_colour*384 + kind*64 + square
        rel_colour = 0 own piece / 1 opponent piece (relative to side to move)
        kind = 0 P, 1 N, 2 B, 3 R, 4 Q, 5 K; square a1=0..h8=63
hidden  256, ReLU
output  64 "from" logits + 64 "to" logits
        logit(move from->to) = out[from] + out[64 + to]
```

- Legal-move mask: softmax over legal `(from, to)` pairs only.
- Promotion variants share a from/to score; the head does not choose the
  promotion piece (labels store the promotion code, training uses from/to).
- ~230k parameters. Exported quantised per-row int8 (`s = max|row|/127`) into
  a `.rdpol` file (232,468 bytes); see `model_io.py` for the byte layout and
  `../gumbel-mcts/src/policy.rs` for the Rust loader/forward pass.
- No value head yet: Gumbel MCTS uses `v0-engine`'s handcrafted eval as value.

`features.py` is the single source of truth for the encoding; the Rust side
mirrors it in `features()` with a unit test, and `tests/rust_parity.py`
compares end-to-end logits.

## Label shards (`.rdpol` dataset files)

`gen_labels.py` writes fixed 32-byte records after an 8-byte `RDPOLD1\0` magic
(see `dataset.py` docstring for the exact layout): occupancy, 4-bit piece
codes, the labelled move (from/to/promotion), side to move, castling rights,
en-passant file and the engine's `score cp/mate` (i16). Castling/en-passant
are kept so training can regenerate legal moves; features ignore them.

Input to `gen_labels.py` is text, one position per line:

* Rustduck datagen text: `<FEN> | <score_cp white view> | <result white view>`
  (the FEN before the first ` | ` is used), or
* a plain FEN line.

For each position it runs the engine with `go nodes N`, stores the returned
`bestmove` as the label and the final `score cp` (or ±30000 for a mate score)
from the engine's point of view.

### Generating labels at home (desktop, real data)

Use Rustduck as the labelling engine and datagen text files as the positions
(1–3k nodes per position is the planned range; measure label quality vs
speed):

```bash
cd experiments/policy-net
python -m venv .venv && ./.venv/bin/pip install -r requirements.txt
mkdir -p shards out
./.venv/bin/python gen_labels.py \
    --engine /path/to/rustduck \
    --nodes 1000 \
    --input /path/to/datagen-text/*.txt.gz \
    --out shards/labels-000.rdpol \
    --workers 8 --limit 2000000
```

`--input` accepts several files; `.gz` is handled; `-` reads stdin. Shards are
written in input order. Note `--limit N` applies per invocation (a simple way
to carve a pilot set before labelling the full pool).

Local smoke pipeline (weak v0 labels, just proves the plumbing):

```bash
./.venv/bin/python tools/sample_positions.py --games 700 --out out/smoke_pos.txt
./.venv/bin/python gen_labels.py --engine ../../v0-engine/target/release/v0-engine \
    --nodes 250 --input out/smoke_pos.txt --out out/smoke.rdpol --workers 2
```

## Training

PyTorch (desktop GPU; not run on the gateway — no torch there):

```bash
./.venv/bin/python train_torch.py --data shards/labels-*.rdpol \
    --out out/policy.rdpol --epochs 3 --batch-size 1024 --device cuda
```

- Loss: cross-entropy over legal from/to moves; top-1 accuracy on legal moves.
- `ShardDataset` random-accesses shards without loading them into RAM (safe
  with DataLoader workers; reopens its file handle per pid). Loading calls
  `python-chess` legal-move generation per position — the main CPU cost if the
  GPU is idle; batch size 1024–4096 is sensible.
- Outputs: `out/policy.pt` checkpoint and quantised `out/policy.rdpol`.

Pure numpy reference trainer (no torch; used for the smoke test):

```bash
./.venv/bin/python train_numpy.py --data out/smoke.rdpol \
    --out out/smoke-policy.rdpol --epochs 8 --batch-size 64 --lr 3e-3
```

It dumps `out/smoke-policy.rdpol.npz` float weights as well and evaluates the
quantised net after export.

## Tests / status checked on the gateway

```bash
./.venv/bin/python tests/test_pipeline.py   # 5 checks: features, record roundtrip, promo/ep, rdpol forward, mask
./.venv/bin/python tests/rust_parity.py --net out/smoke-policy.rdpol \
    --fen "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
```

- Smoke set: 696 random-playout positions labelled by v0-engine at 250 nodes.
- `train_numpy.py` 8 epochs: train top-1 → 100% (overfits 626 positions),
  val top-1 ~20–25% (weak random-playout labels; chance ≈5–10% for ~20–35
  legal moves). Quantised val loss equals float val loss (3.2881) — the int8
  export did not change predictions on this data.
- Rust vs numpy logits: max abs difference 1.7e-6 on two test FENs.
- `gumbel-mcts --net out/smoke-policy.rdpol --sims 256` loads and plays with
  the net (≈8.5k sims/s with scalar inference).

## Limits / next steps

- Real labels and training are to be run on the desktop with Rustduck and the
  position pool; nothing here is a strength claim yet.
- The policy head ignores promotion piece and does not see castling/ep/clock
  directly (they matter only via the legal-move mask; a small state-feature
  block is a later option).
- A value head (768→256→1, trained on results/score) would replace the
  handcrafted value in Gumbel MCTS; the `.rdpol` format would grow one tensor.
- Large-scale label generation will be I/O-bound on UCI text; run several
  engine workers per shard and/or batch positions into one engine process
  (the current generator already keeps one engine per worker and pipes one
  position at a time).
