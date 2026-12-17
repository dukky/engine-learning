#!/usr/bin/env python3
"""Median search NPS for a UCI engine.

Runs `go movetime <ms>` from the start position `--runs` times and reports the
median of the `nps` value on the last `info depth` line of each search. This is
the same method as the Apple Silicon numbers in v2-engine/README.md
(three 1.5-second runs from the start position).

Usage:
    python3 tools/nps_bench.py --engine v2-engine/target/release/v2-engine \
        --name v2 --movetime 1500 --runs 3
"""
import argparse
import json
import platform
import re
import statistics
import subprocess
import sys

NPS_RE = re.compile(r"\bnps (\d+)\b")


def run_once(engine: str, movetime_ms: int) -> int:
    script = f"position startpos\ngo movetime {movetime_ms}\n"
    # Let the engine quit after bestmove so the process exits cleanly.
    script += "quit\n"
    out = subprocess.run(
        [engine],
        input=script,
        capture_output=True,
        text=True,
        timeout=max(30, movetime_ms // 1000 * 4),
        check=True,
    ).stdout
    nps_values = [int(m.group(1)) for line in out.splitlines()
                  if line.startswith("info depth") for m in [NPS_RE.search(line)] if m]
    if not nps_values:
        raise RuntimeError(f"{engine}: no 'info depth ... nps' line in output")
    return nps_values[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--movetime", type=int, default=1500)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--json", help="also write the result to this file")
    args = ap.parse_args()

    samples = [run_once(args.engine, args.movetime) for _ in range(args.runs)]
    result = {
        "engine": args.name,
        "movetime_ms": args.movetime,
        "runs": args.runs,
        "nps_samples": samples,
        "nps_median": int(statistics.median(samples)),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    print(json.dumps(result))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
