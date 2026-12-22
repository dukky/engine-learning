"""parity.py OLD NEW NETS_DIR GAMES_GLOB [N]: same searches from two binaries, per mode. Real game positions, three
consecutive moves of one side each (tree reuse). Fails on a crash or a missing best move."""
import glob, json, os, random, re, subprocess, sys
old, new, N, pat = sys.argv[1:5]
N, n = N.rstrip("/") + "/", int(sys.argv[5]) if len(sys.argv) > 5 else 20
games = [json.loads(l) for f in sorted(glob.glob(pat))[:6] for l in open(f)]
rnd = random.Random(7)
lines, want = ["uci", "isready"], 0
for g in rnd.sample([g for g in games if g["plies"] > 40], n):
    p = rnd.randrange(0, g["plies"] - 12)
    lines.append("ucinewgame")
    for k in (0, 2, 4):
        mv = g["moves"][: p + k]
        lines += ["position " + g["start"] + (" moves " + " ".join(mv) if mv else ""), "go nodes 6000"]
        want += 1
inp = "\n".join(lines + ["quit"]) + "\n"
def run(b, env):
    r = subprocess.run([b], input=inp, capture_output=True, text=True, env={**os.environ, "MCTS_QMODE": "1", "MCTS_ROOTPUCT": "1", **env})
    out = [re.sub(r" (time|nps) \d+", "", l) for l in r.stdout.splitlines() if l.startswith(("info depth", "bestmove"))]
    b = sum(l.startswith("bestmove") for l in out)
    if r.returncode or b != want or any(l == "bestmove 0000" for l in out):
        sys.exit(f"BAD RUN {env}: exit {r.returncode}, {b} of {want} best moves; {r.stderr[-300:]}")
    return out
P = dict(MCTS_NET=N + "p1.mcn", MCTS_VNET=N + "v1.mcn")
R = dict(MCTS_NET=N + "r5.mcn", MCTS_VNET=N + "v1.mcn")
modes = {"match p1+v1": P, "match r5+v1": R, "NNUE only": {**P, "MCTS_VALUE": "1"}, "own value only": {**P, "MCTS_VALUE": "0"},
         "VRESOLVE mix": {**P, "MCTS_VRESOLVE": "1", "MCTS_VMIX": "0.6"}, "VRESOLVE own": {**P, "MCTS_VRESOLVE": "1", "MCTS_VALUE": "0"},
         "graph": {**P, "MCTS_GRAPH": "1"}, "mate1": {**P, "MCTS_MATE1": "1"}}
if os.environ.get("MODES"): modes = {k: v for k, v in modes.items() if k in os.environ["MODES"].split(",")}
for name, env in modes.items():
    a, b = run(old, env), run(new, env)
    d = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
    print(f"{name:16s} {want} searches, {len(a)} lines, {'identical' if d == 0 else str(d) + ' lines DIFFER'}", flush=True)
