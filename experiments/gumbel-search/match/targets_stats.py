#!/usr/bin/env python3
"""Summary of self-play search targets (selfplay_targets output)."""
import collections
import glob
import json
import sys

sys.path.insert(0, "match")
from value_check import auc  # noqa: E402

files = sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "data/sp800_s*.jsonl"))
ends = collections.Counter()
games = set()
zs = collections.Counter()
vals, labels = [], []
plies = []
for f in files:
    for line in open(f):
        r = json.loads(line)
        games.add((f, r["game"]))
        zs[r["z"]] += 1
        ends[r["end"]] += 1
        plies.append(r["ply"])
        if r["z"] != 0.5:
            vals.append(r["root_value"])
            labels.append(int(r["z"] == 1.0))
n = sum(zs.values())
print(f"files {len(files)}, games {len(games)}, positions {n}")
print("game-end reasons (per position):", dict(ends.most_common()))
print(f"positions by z (side to move): win {zs[1.0]}, draw {zs[0.5]}, loss {zs[0.0]}")
print(f"mean game length {sum(plies)/max(1,len(plies)):.0f} plies per position index")
print(f"search root value AUC vs result (wins vs losses, draws skipped): {auc(vals, labels):.3f}")
