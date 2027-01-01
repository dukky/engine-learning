#!/usr/bin/env python3
"""Where the speed of several threads goes (question 80).

usage: split.py OUT.json ROUNDS MOVETIME_MS NAME=ENGINE:THREADS:COPIES[:ENV=V,..] ...
Games of ../speed/positions.txt (two searches a game, the tree kept from the first to the second where it can be), engines alive for a whole round;
(from 2 s a search on started for each game: together they would need more memory than there is);
the configurations take turns game by game in a new order each time. Copies search shifted games at the same time, each on a CPU of its own.
Of every search: wall ms, CPU ms, simulations, positions evaluated, values and policies computed, ms before the threads start, waiting, chosen again, depth.
"""
import collections, json, os, random, re, subprocess, sys, time
here = os.path.dirname(os.path.abspath(__file__)); TICK = os.sysconf("SC_CLK_TCK")
out, rounds, ms = sys.argv[1], int(sys.argv[2]), sys.argv[3]
G = [g.strip().split("\n") for g in open(here + "/../speed/positions.txt").read().split("ucinewgame\n") if g.strip()][:int(os.environ.get("GAMES", 40))]


class E:
    def __init__(s, cmd, cpus, env):
        s.p = subprocess.Popen(["taskset", "-c", ",".join(map(str, cpus)), cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               env={**os.environ, "MCTS_PARSTAT": "1", "MCTS_CREW": "1", "MCTS_CONVERT": "0", **env})
        s.ask("uci\nisready", "readyok")
    def put(s, x): s.p.stdin.write(x + "\n"); s.p.stdin.flush()
    def until(s, w):
        o = []
        for l in s.p.stdout:
            o.append(l)
            if l.startswith(w): return "".join(o)
        raise SystemExit("engine died:\n" + "".join(o)[-2000:])
    def ask(s, x, w): s.put(x); return s.until(w)
    def cpu(s):
        f = open(f"/proc/{s.p.pid}/stat").read().rsplit(")", 1)[1].split(); return (int(f[11]) + int(f[12])) * 1000 / TICK


CPUS = [int(c) for c in os.environ.get("CPUS", "0 1 2 3 4 5 6 7").split()]
C = {}
for a in sys.argv[4:]:
    name, spec = a.split("=", 1); f = spec.split(":", 3); t, n = int(f[1]), int(f[2])
    env = dict(x.split("=") for x in f[3].split(",")) if len(f) > 3 else {}
    C[name] = [(f[0], CPUS[k * t % len(CPUS):][:t], {**env, "MCTS_THREADS": str(t)}) for k in range(n)]
R = collections.defaultdict(list)
for r in range(rounds):
    fresh = int(ms) >= 2000
    live = {} if fresh else {n: [E(*x) for x in c] for n, c in C.items()}
    for i in range(len(G)):
        for n in random.sample(list(C), len(C)):
            e = [E(*x) for x in C[n]] if fresh else live[n]; g = [G[(i + 5 * k) % len(G)] for k in range(len(e))]
            for x in e: x.ask("ucinewgame\nisready", "readyok")
            for m in range(min(map(len, g))):
                c0 = [x.cpu() for x in e]
                for x, h in zip(e, g): x.put(f"{h[m]}\ngo movetime {ms}")
                for k, x in enumerate(e):
                    o = x.until("bestmove"); w = re.findall(r"^crew: Counts \{(.*?)\} ms ([\d.]+), ([\d.]+) of them.*nodes (\d+)", o, re.M)
                    if not w: continue
                    d = {a: int(b) for a, b in re.findall(r"(\w+): (\d+)", w[-1][0])}
                    R[n].append({**d, "ms": float(w[-1][1]), "early": float(w[-1][2]), "tree": int(w[-1][3]), "cpu": x.cpu() - c0[k], "game": (i + 5 * k) % len(G), "move": m, "round": r})
            if fresh:
                for x in e: x.p.kill(); x.p.wait()
    for e in live.values():
        for x in e: x.p.kill(); x.p.wait()
    json.dump({"threads": {n: (c[0][2]["MCTS_THREADS"], len(c)) for n, c in C.items()}, "rows": R}, open(out, "w"))
