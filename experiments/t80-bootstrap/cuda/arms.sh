#!/bin/bash
# The planned GPU runs, one name per run: arms.sh NAME (environment as in run.sh). Nothing here starts without a name.
# Rules are fixed before the runs; games decide in the end.
#
# value-control / value-quiet: the v1 shape (threat 512/32), 30k steps x 4096 = 123M positions, same seed. "quiet" trains
#   only on positions not in check and without a winning capture (~70% of T80), for an engine that evaluates the net at the
#   end of the best capture line. PASS if the loss on the quiet held-out positions (compare_nets.py --flags) is at least
#   0.002 below the control AND Spearman of the resolved net on the reporting half of the new search leaves is not lower
#   (95% interval of the paired difference not entirely below 0). The control is needed: v1's data grew while it trained.
# policy-18: the long policy arm: p1b's shape (1024/256) with 18 threat states per piece, 90k steps x 4096 = 369M positions
#   (p1b had 50k + 40k) in one cosine from 1e-3. PASS if the held-out loss is at most 2.263 (p1b: 2.275) AND the engine
#   computes the same inputs and outputs as the trainer; then a match at equal time decides. Limit: 3 hours of GPU;
#   below 35,000 positions/s set STEPS to what fits in 3 hours before starting.
# data-quarter / data-all: policy 1024/256, 50k steps, on 16 of the 64 buckets (53M positions, ~4 passes) or on all
#   (210M, ~1 pass). Says whether more T80 data or more steps is the lever. No pass rule: it sets the length of the long run.
set -euo pipefail
R=$(dirname "$0")/run.sh
P="--heads 1 --h1 1024 --h2 256 --inputs threat --seed 1"
V="--heads 2 --h1 512 --h2 32 --inputs threat --seed 1 --steps 30000"
case "${1:?run name}" in
  value-control) $R value-control $V;;
  value-quiet) $R value-quiet $V --quiet;;
  policy-18) $R policy-18 --heads 1 --h1 1024 --h2 256 --inputs fine --seed 1 --steps "${STEPS:-90000}" --val "$DATA/val200k.f";;
  data-all) $R data-all $P --steps 50000;;
  data-quarter)
    for s in pack0 pack; do
      mkdir -p "$DATA/quarter/$s"
      for i in $(seq -w 0 63); do
        f="$DATA/quarter/$s/$i.pk"
        if [ $((10#$i)) -ge 16 ]; then : > "$f"
        elif [ "$(stat -c %s "$f" 2>/dev/null)" != "$(stat -c %s "$DATA/$s/$i.pk")" ]; then
          cp "$DATA/$s/$i.pk" "$f.part" && mv "$f.part" "$f"  # an interrupted copy never looks complete
        fi
      done
    done
    ln -sfn "$DATA/val200k.w" "$DATA/quarter/val200k.w"
    DATA="$DATA/quarter" $R data-quarter $P --steps 50000;;
  *) echo "unknown run $1"; exit 1;;
esac
