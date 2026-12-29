"""Nodes a second, CPU use and memory of an engine at fixed time a move, alone or several at once.

usage: speeds.py --pin '0' [--pin '0;2'] --cmd "NAME: COMMAND | OPTION=VALUE | ..." [--cmd ...]
Each --pin is one round: ';' separates engines running at the same time, each on its CPUs.
"""
import argparse, os, subprocess, sys, threading, time

from tc_match import Uci

FENS = ["r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8",
        "2r3k1/1p3pp1/p2p1n1p/3Pp3/1P2P3/P1N2P2/6PP/2R3K1 b - - 0 25",
        "r4rk1/1bq1bppp/p2ppn2/1p6/3NPP2/P1N1B3/1PP1Q1PP/R4RK1 w - - 0 14"]


def run(cmd, opts, cpus, ms, out):
    # the CPUs are set for this thread, and what it starts inherits them
    os.sched_setaffinity(0, cpus)
    e = Uci(cmd, opts)
    nodes = secs = 0
    c0 = e.usage()
    for f in FENS:
        e.send("ucinewgame"); e.send("isready"); e.wait("readyok")
        e.send("position fen " + f)
        t = time.perf_counter(); e.nodes = 0
        e.send(f"go movetime {ms}"); e.wait("bestmove"); secs += time.perf_counter() - t; nodes += e.nodes
    out.append((nodes / secs, (e.usage() - c0) / secs, e.rss)); e.close()


ap = argparse.ArgumentParser()
ap.add_argument("--pin", action="append", required=True); ap.add_argument("--cmd", action="append", required=True)
ap.add_argument("--ms", type=int, default=3000)
a = ap.parse_args()
for c in a.cmd:
    name, rest = c.split(":", 1)
    cmd, *opts = [x.strip() for x in rest.split("|")]
    for p in a.pin:
        out, sets = [], [{int(x) for x in s.split(",")} for s in p.split(";")]
        ts = [threading.Thread(target=run, args=(cmd, opts, s, a.ms, out)) for s in sets]
        [t.start() for t in ts]; [t.join() for t in ts]
        print(f"{name.strip():28s} cpus {p:8s} " + ("  ".join(f"{n:9.0f} nodes/s, {u:4.2f} CPUs, {m} MB" for n, u, m in out) if len(out) == len(sets) else "FAILED"), flush=True)
