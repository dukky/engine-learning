#!/usr/bin/env python3
"""Positions a second with several threads against as many one-thread engines on the same CPUs at the same time.

usage: scale.py ROUNDS MOVETIME_MS NAME=ENGINE:THREADS:COPIES[:ENV=V,ENV=V][@CPUS] ...
CPUS: 0,2 or `pair` (the hardware threads of one core), `cores` (one thread of each core), `all` (default; one of each core first).
A configuration gets the first THREADS x COPIES of them, each copy its own. Other settings (MCTS_NET ...) come from the environment.
Every search starts from an empty tree; the order of the configurations is shuffled at every position (POS=file, NPOS=how many).
Counted: positions evaluated and, if the build reports them, policies computed (nearest to work done). Simulations are not counted: those
that end in a finished game cost next to nothing. The first configuration is 1; intervals: 95%, by position.
"""
import os, random, re, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
rounds, ms = int(sys.argv[1]), int(sys.argv[2])
allowed = sorted(os.sched_getaffinity(0)); cores = {}
for c in allowed:
    p = f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"
    cores.setdefault(open(p).read().strip() if os.path.exists(p) else str(c), []).append(c)
cores = list(cores.values())
SETS = {"pair": cores[0], "cores": [c[0] for c in cores], "all": [c[k] for k in range(max(map(len, cores))) for c in cores if k < len(c)]}
print("cores (their hardware threads):", cores, flush=True)
P = [l.strip() for l in open(os.environ.get("POS", here + "/../speed/positions.txt")) if l.startswith("position")]
random.Random(5).shuffle(P); P = P[:int(os.environ.get("NPOS", 24))]
class E:
    def __init__(s, cmd, cpus, env):
        s.p = subprocess.Popen(["taskset", "-c", ",".join(map(str, cpus)), cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               env={**os.environ, "MCTS_PARSTAT": "1", "MCTS_CREW": "1", "MCTS_QUICK": "0", **env})
        s.put("uci\nisready\n"); s.until("readyok")
    def put(s, x): s.p.stdin.write(x); s.p.stdin.flush()
    def until(s, w):
        o = []
        for l in s.p.stdout:
            o.append(l)
            if l.startswith(w): return "".join(o)
        raise SystemExit("engine died:\n" + "".join(o)[-2000:])
C = {}
for a in sys.argv[3:]:
    name, spec = a.split("=", 1); spec, _, cpus = spec.partition("@"); f = spec.split(":", 3)
    cpus = SETS[cpus or "all"] if (cpus or "all") in SETS else [int(c) for c in cpus.split(",")]
    env = dict(x.split("=") for x in f[3].split(",")) if len(f) > 3 else {}
    t, n = int(f[1]), int(f[2])
    if len(cpus) < t * n:
        print(f"{name}: needs {t * n} CPUs, there are {len(cpus)}: left out"); continue
    C[name] = [E(f[0], cpus[t * k:t * k + t], {**env, "MCTS_THREADS": str(t)}) for k in range(n)]
R = {n: [[0.0, 0.0] for _ in P] for n in C}  # by position
for r in range(rounds):
    for i in range(len(P)):
        for n in random.sample(list(C), len(C)):
            at = [(i + 5 * k) % len(P) for k in range(len(C[n]))]  # copies play shifted positions: over the whole set each is searched equally often
            for j, e in zip(at, C[n]): e.put(f"ucinewgame\n{P[j]}\nisready\n"); e.until("readyok")
            for e in C[n]: e.put(f"go movetime {ms}\n")
            for j, e in zip(at, C[n]):
                o = e.until("bestmove"); m = re.findall(r"^info depth.* nodes (\d+) time (\d+)", o, re.M); w = re.findall(r"^crew: .*policies: (\d+).* ms ([\d.]+)", o, re.M)
                if m: R[n][j][0] += int(m[-1][0]) * 1000 / max(int(m[-1][1]), 1) / rounds
                if w: R[n][j][1] += int(w[-1][0]) * 1000 / float(w[-1][1]) / rounds
first = R[next(iter(C))]; picks = [random.choices(range(len(P)), k=len(P)) for _ in range(1000)]
for n, v in R.items():
    line = f"{n:14s}"
    for j, what in enumerate(("evaluated", "policies")):
        if not all(x[j] for x in v) or not all(x[j] for x in first): continue
        q = sorted(sum(v[i][j] for i in p) / sum(first[i][j] for i in p) for p in picks)
        line += f"  {what} {sum(x[j] for x in v) / len(v):8.0f}/s x{sum(x[j] for x in v) / sum(x[j] for x in first):.3f} [{q[25]:.3f}, {q[974]:.3f}]"
    print(line, flush=True)
for c in C.values():
    for e in c: e.p.kill()
