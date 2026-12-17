# Benchmarks

Rough strength estimates for the v0, v1 and v2 engines, and the head-to-head
match run on GitHub Actions. These are learning-project numbers, not official
ratings. Treat every Elo figure as an estimate with wide error bars.

## Summary

| Engine | Rough Elo | 95% CI | Source | Games | Time control |
|---|---:|---|---|---:|---|
| v0-engine | ~1820 | 1770 .. 1864 | Matches vs CCRL-rated anchors (not run in CI) | 400 | 50 ms/move |
| v1-engine | ~2810 | 2766 .. 2858 | Matches vs CCRL-rated anchors (not run in CI) | 192 | 50 ms/move |
| v2-engine | ~2970 | 2927 .. 3019 | Matches vs CCRL-rated anchors (not run in CI) | 192 | 50 ms/move |
| v1-engine, CI (matched) | 2705 | 2650 .. 2760 | CI anchored job (`anchored-elo.yml`, run 50018460756), scalar | 192 | 50 ms/move |
| v2-engine, AVX-512 (CI, matched) | 2954 | 2900 .. 3009 | CI anchored job (`anchored-elo.yml`, run 50016999511), `avx512vnni` | 192 | 50 ms/move |

The two CI rows are the matched comparison: same runner, same six anchors, same
time per move. The local rows were run on a machine that isn't recorded, and
their v1 figure (2810) is about 100 Elo above the CI v1 figure. Compare CI with CI.

Head-to-head, GitHub Actions (x86-64 Linux, `ubuntu-latest`, AVX-512/VNNI):

| Match | Games | W/D/L | Score | Approx Elo diff (95% CI) |
|---|---:|---|---:|---|
| v2 vs v1 | 64 | 47/16/1 | 85.9% | +314 (+241 .. +422) |

The GitHub Actions run is the only benchmark in the repository that runs in CI.
The v0, v1 and v2 ratings in the table above come from the engine READMEs
(`v0-engine/README.md`, `v1-engine/README.md`, `v2-engine/README.md`). Those
READMEs record their own games and anchors, but the repository does not record
a CI run that produced them.

## Search speed (NPS)

Median of three 1.5-second searches from the start position, with
`tools/nps_bench.py`.

| Platform | v1 NPS | v2 NPS | v2 / v1 |
|---|---:|---:|---:|
| x86-64 Linux, `ubuntu-latest` (CI job `nps`, run 50015711428) | 136,155 | 456,919 | 3.36x |
| Apple Silicon (development machine, `v2-engine/README.md`) | ~304k | ~753k | ~2.5x |

The Apple Silicon row is the earlier local measurement. A local re-run on
2026-12-17 reproduced it (v1 304,408 and v2 752,929 in one 1.5 s run each). The
x86 kernel set selected in the `nps` job is not in its log, but the `games` job
on the same runner image selected `avx512vnni`.

## How the ratings were made

### Anchor ratings (v0, v1, v2)

Each engine was played at 50 ms per move against real CCRL-rated engines. The
rating comes from a logistic fit to the results, with a bootstrap confidence
interval.

- **v0** (400 games): Stash 14 (CCRL 2059), Stash 15.3 (2173), Rusty Rival
  1.0.23 (2218), Stash 17.0 (2297), Tantabus 1.0.2 (2331), Reckless 0.2.0 (2352).
- **v1** (192 games, 32 per anchor): Velvet 1.1.0 (2654), Stash 21.0 (2714),
  Velvet 1.2.0 (2765), Reckless 0.4.0 (2932), Inanis 1.4.0 (2956), Viridithas
  4.0.0 (3024). Inanis returned an illegal move in 3 of its 32 games; those
  were scored as losses for Inanis.
- **v2** (192 games, 32 per anchor): the same six anchors and opening book as
  v1. v2 scored 65.6% overall. Per anchor (W/D/L): Velvet 1.1.0 24/6/2,
  Stash 21.0 27/4/1, Velvet 1.2.0 18/10/4, Reckless 0.4.0 9/13/10, Inanis 1.4.0
  17/5/10, Viridithas 4.0.0 6/12/14. Inanis returned the illegal move `h1h1` in
  5 of its 32 games; those were scored as losses for Inanis.

The anchor ratings are CCRL Blitz ratings. The games were played at 50 ms per
move without time-control normalisation, so these numbers are estimates on a
CCRL-like scale, not official CCRL ratings. The scale is not reliable outside
this comparison.

### v2 vs v1 match on GitHub Actions

Workflow: `.github/workflows/v2.yml`, job `games`, run
[49926547086](https://github.com/dukky/engine-learning/actions/runs/49926547086)
(commit `1c8a987`).

- 64 games, 50 ms per move, max 200 plies, 4 games in parallel.
- Openings from `tools/openings.txt`, run by `tools/gauntlet.py`.
- Result: 47 wins, 16 draws, 1 loss for v2 (score 85.9%, 80.0% .. 91.9%).
- Plies: average 137.5, median 122.5, min 42, max 206.
- Runner: `ubuntu-latest` (x86-64). The SIMD kernel set selected was
  `avx512vnni`. The same run's `test (ubuntu-latest)` job also passed the SIMD
  parity tests with that kernel set.
- The job's own gate (v2 must score at least 50%) passed.
- Raw output is in the workflow artifact `v2-vs-v1-match`
  (`v2-vs-v1.jsonl`, `v2-vs-v1.log`), kept for 90 days.

Caveat: 64 games with one loss gives a wide interval, and a shared CI runner
adds timing noise at 50 ms per move. Use the match result as a direction, not a
precise number.

## Matched CI comparison: v1 vs v2 (anchored)

Both engines were run through `.github/workflows/anchored-elo.yml` on
`ubuntu-latest` against the same six anchors, 32 games each, at 50 ms per move.

| Engine | Kernel | Anchored Elo (95% CI) | Games | Score vs anchors |
|---|---|---:|---:|---|
| v1 | scalar | 2705 (2650 .. 2760) | 192 | Velvet 1.1.0 51.6%, Stash 21.0 51.6%, Velvet 1.2.0 31.2%, Reckless 0.4.0 18.8%, Inanis 1.4.0 26.6%, Viridithas 4.0.0 21.9% |
| v2 | `avx512vnni` | 2954 (2900 .. 3009) | 192 | Velvet 1.1.0 76.6%, Stash 21.0 76.6%, Velvet 1.2.0 76.6%, Reckless 0.4.0 48.4%, Inanis 1.4.0 65.6%, Viridithas 4.0.0 39.1% |

On matched runs v2 is about **+249 Elo** above v1 (intervals do not overlap),
and the head-to-head match above (+314) points the same way.

This replaces the earlier local estimate of about +158 Elo (v2 2970 vs v1 2811).
That figure compared a local v1 run with a local v2 run on different hardware,
so it isn't a like-for-like difference.

The CI v1 result also disagrees with the local v1 anchor scores in the v1
README (for example Inanis: 26.6% in CI, 35.9% locally). The cause of that gap
is not known yet.

## Caveats

- All time controls are 50 ms per move, which is not a normal tournament time
  control.
- The anchors are only CCRL Blitz ratings. Results are not normalised to CCRL
  time control.
- Sample sizes are small: 64 to 400 games per engine.
- The ratings are estimates on a CCRL-like scale. They are good for comparing
  these engines with each other. They are not official ratings.

## Reproducing

Anchored Elo, as run in CI: start `.github/workflows/anchored-elo.yml` by hand
(`engine` input `v1` or `v2`). It builds the engine and the six anchors in
`tools/anchors.json` on `ubuntu-latest` and fits one Elo with
`tools/fit_anchored_elo.py`.

Head-to-head match, as run in CI:

```bash
cargo build --release --manifest-path v1-engine/Cargo.toml
cargo build --release --manifest-path v2-engine/Cargo.toml
python3 tools/gauntlet.py \
  --engine-a v2-engine/target/release/v2-engine --engine-a-name v2 \
  --engine-b v1-engine/target/release/v1-engine --engine-b-name v1 \
  --games 64 --movetime 50 --max-plies 200 --parallel 4 \
  --openings-file tools/openings.txt \
  --jsonl v2-vs-v1.jsonl | tee v2-vs-v1.log
```
