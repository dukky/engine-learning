"""Nodes a second (as each engine counts them) with 1 thread alone, with as many one-thread copies as there are CPUs, and with all threads.

usage: speed.py THREADS MOVETIME_MS NPOS "NAME: COMMAND | OPTION=VALUE | ..." ...    ({T} in a command or option is the number of threads)
Linux. Every search starts new; the order of the configurations is shuffled at every position; intervals 95%, by position.
"""
import os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here + "/..")
from tc_match import Uci

T, ms, npos = (int(x) for x in sys.argv[1:4])
P = [l.strip() for l in open(here + "/../speed/positions.txt") if l.startswith("position")]
random.Random(5).shuffle(P); P = P[:npos]


def start(cmd, opts, cpus):
    os.sched_setaffinity(0, cpus)  # of this thread; the engine inherits it
    return Uci(cmd, opts)


def go(e, pos):
    e.send("ucinewgame"); e.send(pos); e.send("isready"); e.wait("readyok")
    e.nodes, c0, t = 0, e.usage(), time.perf_counter()
    e.send(f"go movetime {ms}"); e.wait("bestmove", 60)
    s = time.perf_counter() - t
    return e.nodes / s, (e.usage() - c0) / s


C = {}
for a in sys.argv[4:]:
    name, rest = a.split(":", 1)
    cmd, *opts = [x.strip() for x in rest.split("|")]
    for kind, t, sets in (("1 thread alone", 1, [{0}]), (f"{T} copies", 1, [{k} for k in range(T)]), (f"{T} threads", T, [set(range(T))])):
        with ThreadPoolExecutor(1) as x:
            C[name.strip(), kind] = [x.submit(start, cmd.replace("{T}", str(t)), [o.replace("{T}", str(t)) for o in opts], s).result() for s in sets]
R = {c: [] for c in C}; U = {c: [] for c in C}
for i, pos in enumerate(P):
    for c in random.sample(list(C), len(C)):
        with ThreadPoolExecutor(len(C[c])) as x:
            r = list(x.map(go, C[c], [P[(i + 3 * k) % len(P)] for k in range(len(C[c]))]))
        # copies play shifted positions, over the whole set each position equally often; per copy is the unit
        R[c].append(sum(a for a, _ in r) if "copies" in c[1] else r[0][0]); U[c].append(sum(b for _, b in r))
for c in C:
    base = R[c[0], "1 thread alone"]
    m, b = sum(R[c]) / len(P), sum(base) / len(P)
    boot = sorted(sum(R[c][i] for i in k) / sum(base[i] for i in k) for k in (random.choices(range(len(P)), k=len(P)) for _ in range(2000)))
    print(f"{c[0]:10s} {c[1]:15s} {m:12,.0f} nodes/s, x{m / b:.2f} [{boot[50]:.2f}, {boot[1949]:.2f}], {sum(U[c]) / len(P):.2f} CPUs, peak {max(e.rss for e in C[c])} MB an engine", flush=True)
for es in C.values():
    for e in es: e.close()
