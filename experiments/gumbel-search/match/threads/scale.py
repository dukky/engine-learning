#!/usr/bin/env python3
"""Positions a second with several threads against as many one-thread engines on the same CPUs at the same time.

usage: scale.py ROUNDS MOVETIME_MS NAME=ENGINE:THREADS:COPIES[:ENV=V,ENV=V] ...
Three counts: simulations (some end in a finished game and cost little), evaluated positions, and policies computed (nearest to work done).
Settings (MCTS_NET ...) come from the environment. PIN=0,1,2,3 (default all): a configuration of n threads gets the first n of them; copies one each.
Every search starts from an empty tree. The order of the configurations is shuffled at every position. Speeds are relative to the first one.
"""
import os, random, re, statistics, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
rounds, ms = int(sys.argv[1]), int(sys.argv[2])
pin = os.environ.get("PIN", ",".join(map(str, range(os.cpu_count())))).split(",")
P = [l.strip() for l in open(os.environ.get("POS", here + "/../speed/positions.txt")) if l.startswith("position")]
random.Random(5).shuffle(P); P = P[:int(os.environ.get("NPOS", 24))]
class E:
    def __init__(s, cmd, cpus, env):
        s.p = subprocess.Popen(["taskset", "-c", cpus, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "MCTS_PARSTAT": "1", "MCTS_CREW": "1", **env})
        s.put("uci\nisready\n"); s.until("readyok")
    def put(s, x): s.p.stdin.write(x); s.p.stdin.flush()
    def until(s, w):
        o = []
        for l in s.p.stdout:
            o.append(l)
            if l.startswith(w): return "".join(o)
        raise SystemExit("engine died")
C = {}
for a in sys.argv[3:]:
    name, spec = a.split("=", 1); f = spec.split(":", 3)
    env = dict(x.split("=") for x in f[3].split(",")) if len(f) > 3 else {}
    t, n = int(f[1]), int(f[2])
    C[name] = [E(f[0], ",".join(pin[:t]) if n == 1 else pin[k], {**env, "MCTS_THREADS": str(t)}) for k in range(n)]
R = {n: [] for n in C}
for r in range(rounds):
    for i, l in enumerate(P):
        for n in random.sample(list(C), len(C)):
            for k, e in enumerate(C[n]): e.put(f"ucinewgame\n{P[(i + 5 * k) % len(P)] if k else l}\nisready\n"); e.until("readyok")
            for e in C[n]: e.put(f"go movetime {ms}\n")
            got = [0.0] * 3
            for e in C[n]:
                o = e.until("bestmove"); m = re.findall(r"^crew: (.*)", o, re.M)
                if m:
                    ms_ = float(re.search(r" ms ([\d.]+)", m[-1]).group(1)) / 1000
                    for j, w in enumerate(("sims", "evals", "policies")): got[j] += int(re.search(w + r": (\d+)", m[-1]).group(1)) / ms_
            R[n].append(got)
first = R[next(iter(C))]
N = len(P)
for n, v in R.items():
    t = [sum(x[j] for x in v) for j in range(3)]; f = [sum(x[j] for x in first) for j in range(3)]
    per = [sum(x[2] for x in v[r * N:(r + 1) * N]) / sum(x[2] for x in first[r * N:(r + 1) * N]) for r in range(rounds)]
    print(f"{n:16s} a second: simulations {t[0] / len(v):8.0f} x{t[0] / f[0]:.3f}  evaluated {t[1] / len(v):8.0f} x{t[1] / f[1]:.3f}  policies {t[2] / len(v):7.0f} x{t[2] / f[2]:.3f} (rounds {min(per):.3f} to {max(per):.3f})", flush=True)
