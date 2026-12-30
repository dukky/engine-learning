"""Does the engine compute the same on this CPU as on a machine without AVX-512?

usage: gate.py MCTS_UCI PERFT_BENCH NETS_DIR            compare; exit 1 on any difference
       gate.py MCTS_UCI PERFT_BENCH NETS_DIR --write    store the reference (a machine without AVX-512)
Fixed-simulation searches (32 per setting, tree reuse included, timed endgame conversion off) in the
settings that are played, and perft. Compared with gate/reference.txt, and with this machine's own
run with the AVX-512 kernels switched off. Reference: the first three settings from an Intel Broadwell
server (AVX2 only), which an Apple M3 reproduced exactly; the later ones from that M3; "own net" from
such a server.
"""
import os, platform, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)) + "/gate/"
# The embedded NNUE decides the scores: GATE_NNUE=cc39ca13 for a build with Rustduck's newer net.
NNUE = os.environ.get("GATE_NNUE", "")[:8]
SCALE = {"cc39ca13": "309", "2bfc4f3d": "297"}.get(NNUE)  # 2bfc4f3d: the net with attack inputs
REFERENCE = HERE + (f"reference-{NNUE}.txt" if SCALE else "reference.txt")
OFF = {"MCTS_SIMD": "avx2", "RUSTDUCK_NO_AVX512": "1", "RUSTDUCK_NO_VNNI": "1", "RUSTDUCK_NO_NNZ_COMPRESS": "1"}
SETTINGS = {
    "today": {},
    "resolve mix": {"MCTS_VRESOLVE": "1", "MCTS_VMIX": "0.65"},
    "resolve own": {"MCTS_VRESOLVE": "1", "MCTS_VALUE": "0"},
    "nnue resolved": {"MCTS_NRESOLVE": "1"},
    "both resolved": {"MCTS_VRESOLVE": "1", "MCTS_NRESOLVE": "1"},
    "nnue alone resolved": {"MCTS_NRESOLVE": "1", "MCTS_VALUE": "1"},
    "clip 3": {"MCTS_XCLIP": "3"},
    # our own value net as it is played (its kernels are not those of the .mcn nets)
    "own net": {"MCTS_VNET": "NETS/own-B.bin", "MCTS_NRESOLVE": "1", "MCTS_VSPREAD": "1.0", "MCTS_VREF": "0.25"},
    # the second visit to a winning capture without the policy (the default of the one-thread compact tree)
    "quick": {"MCTS_NRESOLVE": "1", "MCTS_QUICK": "100"},
}
def searches(uci, nets, extra):
    lines, want = ["uci", "isready"], 0
    for l in open(HERE + "positions.txt"):
        if l.startswith("position"):
            lines += [l.strip(), "go nodes 5000"]
            want += 1
        elif not l.startswith("#"):
            lines.append(l.strip())
    env = {**os.environ, "MCTS_NET": nets + "/p1b.mcn", "MCTS_VNET": nets + "/v1.mcn", "MCTS_QMODE": "1", "MCTS_ROOTPUCT": "1", "MCTS_CONVERT": "0", "MCTS_QUICK": "0", **({"MCTS_NNUE_SCALE": SCALE} if SCALE else {})}
    out = []
    for name, s in SETTINGS.items():
        s = {k: v.replace("NETS", nets) for k, v in s.items()}
        r = subprocess.run([uci], input="\n".join(lines + ["quit"]) + "\n", capture_output=True, text=True, env={**env, **s, **extra})
        got = [re.sub(r" (time|nps) \d+", "", l) for l in r.stdout.splitlines() if l.startswith(("info depth", "bestmove"))]
        if r.returncode or sum(l.startswith("bestmove") for l in got) != want:
            sys.exit(f"GATE FAILED: {name} {extra}: exit {r.returncode}, {len(got)} lines; {r.stderr[-400:]}")
        out += [f"{name}: {l}" for l in got]
    return out


def main():
    uci, perft, nets = sys.argv[1:4]
    cpu = platform.processor() or "?"
    flags = ""
    if os.path.exists("/proc/cpuinfo"):
        info = open("/proc/cpuinfo").read()
        cpu = re.search(r"model name\s*: (.*)", info).group(1)
        flags = " ".join(sorted(set(re.findall(r"avx512\w*", info))))
    print(f"CPU: {cpu}; {flags or 'no AVX-512'}")
    r = subprocess.run([perft, "deep"], capture_output=True, text=True)  # checks the known counts itself
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    if r.returncode or len(lines) < 6:
        sys.exit(f"GATE FAILED on {cpu}: perft exit {r.returncode}\n{r.stdout[-600:]}\n{r.stderr[-600:]}")
    print(f"perft: {len(lines)} lines, all counts right")
    got = searches(uci, nets, {})
    if "--write" in sys.argv:
        if flags:
            sys.exit("the reference must come from a machine without AVX-512")
        open(REFERENCE, "w").write("\n".join(got) + "\n")
        return print(f"reference written, {len(got)} lines")
    for what, other in (("this CPU without AVX-512", searches(uci, nets, OFF)), ("the reference machine", open(REFERENCE).read().splitlines())):
        d = [(a, b) for a, b in zip(got, other) if a != b]
        if d or len(got) != len(other):
            sys.exit(f"GATE FAILED on {cpu}: {len(d)} of {len(got)} lines differ from {what}, first:\n  here:  {d[0][0] if d else len(got)}\n  there: {d[0][1] if d else len(other)}")
        print(f"searches: {len(got)} lines identical to {what}")


if __name__ == "__main__":
    main()
