#!/usr/bin/env python3
"""vprice.py SECONDS CPUS OPENINGS NAME=COMMAND NAME=COMMAND ..: simulations a second of several engines, as they play: one copy of the same engine on each CPU of CPUS ("0;2") at a time.

Rounds of one search of 150,000 simulations a position, every round another position, the engines in an order that rotates; the first engine is the base. Give the base a second time under another name:
that is the null pair. Prints each engine's speed against the base with a 95% interval from the rounds. 1% of time is about 1.5 Elo."""
import math, subprocess, sys, time
seconds, cpus, openings, engines = float(sys.argv[1]), sys.argv[2].split(";"), sys.argv[3], [a.split("=", 1) for a in sys.argv[4:]]
fens = [l.strip()[4:] for l in open(openings) if l.startswith("fen ")]


class Engine:
    def __init__(self, cmd, cpu):
        self.p = subprocess.Popen(["taskset", "-c", cpu, *cmd.split()], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.say("uci\nisready"); self.until("readyok")

    def say(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def until(self, word):
        last = ""
        for l in self.p.stdout:
            if l.startswith("info depth"):
                last = l
            if l.startswith(word):
                return last
        sys.exit("an engine has gone")


E = {n: [Engine(c, k) for k in cpus] for n, c in engines}
names, rounds, t0, k = [n for n, _ in engines], [], time.time(), 0
while time.time() - t0 < seconds or len(rounds) < 8:
    r = {}
    for n in names[k % len(names):] + names[:k % len(names)]:
        for i, e in enumerate(E[n]):
            e.say(f"ucinewgame\nposition fen {fens[(k * len(cpus) + i) % len(fens)]}\ngo nodes 150000")
        per = []
        for e in E[n]:
            t = e.until("bestmove").split(); per.append(tuple(float(t[t.index(w) + 1]) if w in t else 0.0 for w in ("time", "nodes")))
        # (a position whose result is proven at once says nothing about speed: its round is left out for every engine)
        r[n] = sum(math.log(x / y) for x, y in per) / len(per) if all(x > 0 and y >= 20000 for x, y in per) else None
    k += 1
    if None not in r.values():
        rounds.append(r)
m = len(rounds); print(f"{m} of {k} rounds count, {len(cpus)} copies at a time; {names[0]}: {1000 / math.exp(sum(r[names[0]] for r in rounds) / m):,.0f} simulations a second")
for n in names[1:]:
    d = [r[n] - r[names[0]] for r in rounds]; a = sum(d) / m; s = math.sqrt(sum((x - a) ** 2 for x in d) / (m - 1) / m)
    print(f"{n}: time a simulation {100 * (math.exp(a) - 1):+.1f}% [{100 * (math.exp(a - 1.96 * s) - 1):+.1f}, {100 * (math.exp(a + 1.96 * s) - 1):+.1f}] of {names[0]}'s")
