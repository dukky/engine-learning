#!/usr/bin/env python3
"""Cycles of the same one-thread searches (fixed nodes), builds in turn in a new order each round: median over rounds of the ratio to the first.
usage: cyc.py ROUNDS NODES LINES CPU "ENV=V ... BIN" ...   PERF: the perf to use; EL: checkout with the nets"""
import os, random, subprocess, sys
rounds, nodes, lines, cpu = (int(x) for x in sys.argv[1:5]); A = sys.argv[5:]; EL = os.environ["EL"]; here = os.path.dirname(os.path.abspath(__file__))
env = {**os.environ, "MCTS_NET": EL + "/policy.mcn", "MCTS_VNET": EL + "/vnet.bin", "MCTS_BIGNET": EL + "/bignet.mcn", "MCTS_THREADS": "1", **dict(x.split("=") for x in open(EL + "/experiments/t80-bootstrap/played-settings.txt").read().split())}
text = "uci\nisready\n" + "".join(l + (f"go nodes {nodes}\n" if l.startswith("position") else "") for l in open(here + "/../speed/positions.txt").readlines()[:lines]) + "quit\n"
EV = ["cycles:u", "instructions:u", "ex_no_retire.load_not_complete:u"]; R = {a: [] for a in A}
for r in range(rounds):
    for a in random.sample(A, len(A)):
        *e, b = a.split(); p = subprocess.run(["taskset", "-c", str(cpu), os.environ.get("PERF", "perf"), "stat", "-x,", "-e", ",".join(EV), b], input=text, capture_output=True, text=True, env={**env, **dict(x.split("=") for x in e)})
        R[a].append([int(next(l for l in p.stderr.splitlines() if v in l).split(",")[0]) for v in EV])
med = lambda v: sorted(v)[len(v) // 2]
for a in A:
    q = [[x[k] / y[k] for x, y in zip(R[a], R[A[0]])] for k in range(3)]; s = sorted(q[0])
    print(f"{a[-60:]:60s} cycles {med(q[0]):.3f} (middle half {s[len(s) // 4]:.3f} to {s[3 * len(s) // 4]:.3f}) best {min(x[0] for x in R[a]) / min(x[0] for x in R[A[0]]):.3f}  instructions {med(q[1]):.3f}  waiting for loads {med(q[2]):.3f}", flush=True)
