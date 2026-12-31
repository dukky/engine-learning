"""uci_speed.py: nodes a second of UCI engines kept alive (warmed up first), searches from an empty tree, arms in turn.
usage: uci_speed.py --ms 1000 --pos FILE --n 6 --rounds 1 --warm 15 'name|command|Opt=val;Opt=val' ...   (WARM = seconds of searches not counted)"""
import argparse, shlex, statistics as st, subprocess, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("--ms", type=int, default=1000); ap.add_argument("--pos", required=True); ap.add_argument("--n", type=int, default=6)
ap.add_argument("--rounds", type=int, default=1); ap.add_argument("--warm", type=float, default=15); ap.add_argument("--rest", type=float, default=0.0); ap.add_argument("arms", nargs="+"); a = ap.parse_args()
pos = [l.strip()[9:] for l in open(a.pos) if l.startswith('position ')]; assert pos; step = max(1, len(pos) // a.n); warm_pos, pos = pos[1::step], pos[::step][:a.n]
class E:
    def __init__(s, arm):
        s.name, cmd, opts = (arm.split("|") + ["", ""])[:3]
        s.p = subprocess.Popen(shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        s.r = []; s.say("uci"); s.wait("uciok")
        for o in filter(None, opts.split(";")): s.say("setoption name %s value %s" % tuple(o.split("=", 1)))
        s.say("isready"); s.wait("readyok")
    def say(s, x): s.p.stdin.write(x + "\n"); s.p.stdin.flush()
    def wait(s, w):
        n = 0
        while True:
            l = s.p.stdout.readline()
            if not l: sys.exit(s.name + ": gone")
            if l.startswith("info") and " nodes " in l: n = int(l.split(" nodes ")[1].split()[0])
            if l.startswith(w): return n
    def go(s, p, ms):
        s.say("ucinewgame"); s.say("position " + p); s.say("isready"); s.wait("readyok")
        t = time.perf_counter(); s.say(f"go movetime {ms}"); n = s.wait("bestmove"); return n / (time.perf_counter() - t)
es = [E(x) for x in a.arms]
for e in es:
    t, i = time.time(), 0
    while time.time() - t < a.warm: e.go(warm_pos[i % len(warm_pos)], 1000); i += 1
for r in range(a.rounds):
    for p in pos:
        for e in es: e.r.append(e.go(p, a.ms)); time.sleep(a.rest)
for e in es:
    e.say("quit"); print(f"{e.name:28s} mean {st.mean(e.r):9.0f}  median {st.median(e.r):9.0f}  min {min(e.r):8.0f}  max {max(e.r):8.0f}")
