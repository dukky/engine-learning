#!/usr/bin/env python3
"""The net-width curve: speeds with the trained nets, then a round robin at equal time per move.

Matches run on the CPU: the GPU searches the same trees, so the games at a given node budget are the
same. Each width's node budget is its measured speed (GPU, or CPU x2) times a common time per move,
chosen so that width 256 gets --base nodes.
usage: goal2.py speed | robin gpu|cpu [--pairs N] [--base NODES]
"""
import argparse, itertools, json, math, pathlib, re, subprocess

HERE = pathlib.Path(__file__).resolve().parent
WIDTHS = [64, 128, 256, 512, 768, 1024]


def run(args):
    return subprocess.run([str(a) for a in args], cwd=HERE, capture_output=True, text=True, check=True).stdout


def speed():
    out = {"gpu": {}, "cpu": {}}
    for _ in range(2):
        for w in WIDTHS:
            for side, extra in (("gpu", ["--gpu", "--lanes", 4096, "--target", 8 if w >= 768 else 12]), ("cpu", ["--cpu", 2])):
                text = run([f"bin/search_n{w}", "--net", f"bin/nets/w{w}.bin", "--n", 32768, "--nodes", 2000,
                            "--seed", 21, "--features", "all", *extra])
                line = next(l for l in text.splitlines() if l.startswith(side))
                rate = float(re.search(r"([\d.]+) Mnodes/s", line).group(1))
                out[side].setdefault(str(w), []).append(rate)
                print(w, side, line, flush=True)
    (HERE / "bin/speeds.json").write_text(json.dumps(out))


def elo(score):
    score = min(max(score, 0.002), 0.998)
    return -400 * math.log10(1 / score - 1)


def robin(side, pairs, base):
    rates = {int(w): sum(v) / len(v) for w, v in json.loads((HERE / "bin/speeds.json").read_text())[side].items()}
    nodes = {w: round(base * rates[w] / rates[256]) for w in WIDTHS}
    print("nodes per move:", nodes, flush=True)
    results = {}
    for a, b in itertools.combinations(WIDTHS, 2):
        text = run(["bin/search_w0", "--selfplay", "--paired", "--adjudicate", "--open-plies", 8, "--seed", 41,
                    "--cpu", 2, "--n", pairs, "--plies", 300, "--features", "all", "--opp-features", "all",
                    "--a", f"bin/player_n{a}.dylib,bin/nets/w{a}.bin,{nodes[a]}",
                    "--b", f"bin/player_n{b}.dylib,bin/nets/w{b}.bin,{nodes[b]}"])
        line = next(l for l in text.splitlines() if l.startswith("score"))
        score = float(line.split()[1])
        results[a, b] = score
        print(f"{a} vs {b}: {line}", flush=True)
    # ratings that best predict the match scores (equal weight per match), mean zero
    r = {w: 0.0 for w in WIDTHS}
    for _ in range(4000):
        for w in WIDTHS:
            gap = 0.0
            for (a, b), s in results.items():
                if w in (a, b):
                    mine, other = (s, b) if w == a else (1 - s, a)
                    gap += mine - 1 / (1 + 10 ** ((r[other] - r[w]) / 400))
            r[w] += 40 * gap
        mean = sum(r.values()) / len(r)
        r = {w: v - mean for w, v in r.items()}
    for w in WIDTHS:
        print(f"RATING {side} width {w}: {r[w]:+.0f}  ({rates[w]:.2f} M nodes/s, {nodes[w]} nodes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["speed", "robin"])
    ap.add_argument("side", nargs="?", default="gpu")
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--base", type=int, default=3000)
    args = ap.parse_args()
    speed() if args.what == "speed" else robin(args.side, args.pairs, args.base)
