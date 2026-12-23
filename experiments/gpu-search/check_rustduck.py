#!/usr/bin/env python3
"""Check the full CPU adapter against the standalone Rustduck at the same ref."""
import argparse
from pathlib import Path
import re
import subprocess


POSITIONS = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
)


def checked_output(args):
    return subprocess.run(args, check=True, text=True, capture_output=True, timeout=15).stdout


def native_search(binary, fen, nodes, depth):
    output = checked_output([
        binary, "setoption name Hash value 16", f"position fen {fen}",
        f"go nodes {nodes} depth {depth}",
    ])
    best = re.findall(r"^bestmove (\S+)", output, re.MULTILINE)[-1]
    iterations = re.findall(r"^info depth (\d+) score cp (-?\d+) nodes (\d+)", output, re.MULTILINE)
    if not iterations:
        raise ValueError(f"no completed centipawn iteration for {fen}: {output}")
    depth, score, count = map(int, iterations[-1])
    tail = re.findall(r"^info nodes (\d+)", output, re.MULTILINE)
    return best, score, int(tail[-1]) if tail else count, depth


def bridge_search(binary, fen, nodes, depth):
    output = checked_output([
        binary, "--rustduck-full", "--show", "--fen", fen, "--nodes", str(nodes),
        "--maxd", str(depth), "--hash", "16",
    ])
    move, score, count, depth = re.findall(
        r"^  0 (\S+) score (-?\d+) nodes (\d+) depth (\d+)", output, re.MULTILINE
    )[-1]
    return move, int(score), int(count), int(depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rustduck", type=Path, help="standalone binary built from the bridge's ref")
    parser.add_argument("--nodes", type=int, default=4_000)
    args = parser.parse_args()
    adapter = Path(__file__).resolve().parent / "bin" / "search_w0"
    for fen in POSITIONS:
        expected = native_search(args.rustduck.resolve(), fen, args.nodes, 20)
        actual = bridge_search(adapter, fen, args.nodes, 20)
        if actual != expected:
            raise SystemExit(f"{fen}\nstandalone: {expected}\nbridge:     {actual}")
        print(f"exact: {actual}  {fen}")


if __name__ == "__main__":
    main()
