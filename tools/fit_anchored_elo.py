#!/usr/bin/env python3
"""Fit one Elo for an engine from its results against fixed-rated anchors.

Input: gauntlet.py --jsonl files (one per anchor), each with a `run_end` line
holding the engine's wins/draws/losses against that anchor. Anchor ratings come
from tools/anchors.json.

Model: the expected score against an anchor of rating R is
E(r) = 1 / (1 + 10 ** ((R - r) / 400)). The rating r is the root of
sum_i n_i (s_i - E_i(r)) = 0, where s_i is the engine's score (draw = 0.5) and
n_i the games against anchor i. The 95% CI uses the Fisher information of that
binomial model: SE = 1 / sqrt(sum_i n_i E_i (1 - E_i) (ln 10 / 400)^2).
This treats games as independent and so is only approximate (draws make the
true variance smaller than a win/loss model, and the sample is small).

Usage:
  python3 tools/fit_anchored_elo.py --anchors tools/anchors.json \
      --engine v2 --summary out.md --json out.json \
      results/*.jsonl
"""
import argparse
import json
import math
import sys

K = math.log(10) / 400.0


def load_end(path):
    end = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("event") == "run_end":
                end = row
    if end is None:
        raise SystemExit(f"{path}: no run_end line (the match did not finish)")
    if end.get("error"):
        raise SystemExit(f"{path}: match reported error: {end['error']}")
    return end


def expected(r, anchor_rating):
    return 1.0 / (1.0 + 10.0 ** ((anchor_rating - r) / 400.0))


def fit(points):
    """points: list of (n, score_fraction, anchor_rating). Returns (r, se)."""
    def g(r):
        return sum(n * (s - expected(r, R)) for n, s, R in points)

    lo, hi = 0.0, 5000.0
    for _ in range(200):  # bisection; g is decreasing in r
        mid = (lo + hi) / 2
        if g(mid) > 0:
            lo = mid
        else:
            hi = mid
    r = (lo + hi) / 2
    info = sum(n * expected(r, R) * (1 - expected(r, R)) for n, _, R in points) * K * K
    se = 1.0 / math.sqrt(info)
    return r, se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", required=True)
    ap.add_argument("--engine", required=True, help="name used in the jsonl (a_name)")
    ap.add_argument("--summary", help="write a markdown summary here")
    ap.add_argument("--json", help="write machine-readable results here")
    ap.add_argument("jsonl", nargs="+")
    args = ap.parse_args()

    ratings = {a["name"]: a["ccrl"] for a in json.load(open(args.anchors))["anchors"]}
    rows = []
    points = []
    for path in args.jsonl:
        end = load_end(path)
        name = end["b_name"]
        if name not in ratings:
            raise SystemExit(f"{path}: anchor {name!r} not in {args.anchors}")
        if end["a_name"] != args.engine:
            raise SystemExit(f"{path}: engine is {end['a_name']!r}, expected {args.engine!r}")
        n = end["games_played"]
        s = end["score_frac"]
        points.append((n, s, ratings[name]))
        rows.append({
            "anchor": name, "ccrl": ratings[name], "games": n,
            "wins": end["wins"], "draws": end["draws"], "losses": end["losses"],
            "score_pct": round(100 * s, 1),
        })

    if not points:
        raise SystemExit("no results")
    r, se = fit(points)
    total = sum(p[0] for p in points)
    out = {
        "engine": args.engine,
        "elo": round(r, 1),
        "ci95": [round(r - 1.96 * se, 1), round(r + 1.96 * se, 1)],
        "games": total,
        "anchors": rows,
        "model": "logistic MLE, anchor ratings fixed (CCRL Blitz), binomial Fisher CI",
    }

    lines = [
        f"## {args.engine} anchored Elo",
        "",
        f"**{r:.0f} Elo** (95% CI {r - 1.96 * se:.0f} .. {r + 1.96 * se:.0f}) "
        f"from {total} games at fixed time per move.",
        "",
        "| Anchor | CCRL | Games | W/D/L | Score |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| {row['anchor']} | {row['ccrl']} | {row['games']} | "
                     f"{row['wins']}/{row['draws']}/{row['losses']} | {row['score_pct']:.1f}% |")
    lines += ["", f"Model: {out['model']}."]
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
