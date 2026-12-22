"""Nodes per second against threads, for any UCI engine with a Threads option.

usage: speed.py --cmd CMD --threads 1,2,4,6,8,12,2s,6p,12p --ms 2000 --reps 5 --out speed.jsonl
Up to 6 threads run on one hardware thread per core (Linux, cpus 0,2,4..), more on all
of them; "2s" is two threads on the two hardware threads of one core; "6p" and "12p" are
that many independent 1-thread engines at once (their summed speed): what the machine
allows when nothing is shared between threads. "1s" (MCTS only) is one thread on the
shared tree; "1" is the sequential search. Settings are
interleaved in a new random order every round, each search starts from an empty hash
or tree. Speed = summed nodes / summed time over the positions, both from the engine's
last info line, which has to cover the whole search (checked: its time must be within
10% of the time measured here). Ratios to 1 thread are taken round by round; 95%
interval from Student's t over the rounds.
"""
import argparse, json, math, os, random, re, shlex, subprocess, time
from concurrent.futures import ThreadPoolExecutor

FENS = [
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10",
    "2r2rk1/1bqnbppp/pp1ppn2/8/2PNP3/1PN1BP2/P2Q2PP/2RR1BK1 w - - 0 15",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "8/5pk1/6p1/3P4/1p3P2/1P4P1/5K2/8 w - - 0 40",
    "3r2k1/pp3ppp/2n1b3/8/4N3/2P1B3/PP3PPP/3R2K1 w - - 0 22",
]


# SPEED_CPUS=... overrides every pinning (to try the script out on a busy machine).
def cpus(t):
    if t == "2s":
        return "0,1"
    n = 1 if t == "1s" else int(t)
    return ",".join(str(2 * i) for i in range(6)) if n <= 6 else "0-11"


def run(cmd, t, ms, hash_mb):
    if t.endswith("p"):
        n = int(t[:-1])
        with ThreadPoolExecutor(n) as ex:
            r = list(ex.map(lambda i: one(cmd, 1, str(2 * i if n <= 6 else i), ms, hash_mb), range(n)))
        return {"threads": t, "nps": sum(x["nps"] for x in r), "wait": None}
    env = {"MCTS_PAR": "1"} if t == "1s" else {}
    return dict(one(cmd, {"2s": 2, "1s": 1}.get(t) or int(t), cpus(t), ms, hash_mb, env), threads=t)


def one(cmd, n, cpu_list, ms, hash_mb, env={}):
    p = subprocess.Popen(["taskset", "-c", os.environ.get("SPEED_CPUS", cpu_list)] + shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, bufsize=1, env=dict(os.environ, MCTS_PARSTAT="1", **env))
    def send(x):
        p.stdin.write(x + "\n"); p.stdin.flush()
    def wait(k):
        last = ""
        for line in p.stdout:
            if line.startswith(k):
                return last
            if line.startswith("info") and " nodes " in line:
                last = line
        raise RuntimeError("engine exited")
    send("uci"); wait("uciok")
    send(f"setoption name Hash value {hash_mb}"); send(f"setoption name Threads value {n}"); send("isready"); wait("readyok")
    nodes = secs = 0
    for f in FENS:
        send("ucinewgame"); send("isready"); wait("readyok")
        send("position fen " + f)
        t0 = time.perf_counter()
        send(f"go movetime {ms}")
        info = wait("bestmove")
        wall = time.perf_counter() - t0
        took = int(re.search(r" time (\d+)", info).group(1)) / 1000
        assert abs(took - wall) < 0.1 * wall + 0.005, f"the last info line covers {took} of {wall:.3f} s: {info}"
        secs += took
        nodes += int(re.search(r" nodes (\d+)", info).group(1))
    send("quit")
    err = p.stderr.read()
    p.wait()
    waits = [float(x) for x in re.findall(r"waiting ([\d.]+)%", err)]
    return {"nps": nodes / secs, "wait": sum(waits[-len(FENS):]) / len(FENS) if waits else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", required=True); ap.add_argument("--threads", default="1,2,4,6,8,12,2s,6p,12p")
    ap.add_argument("--ms", type=int, default=2000); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--hash", type=int, default=256); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ts = a.threads.split(",")
    rounds = []
    with open(a.out, "w") as out:
        for k in range(a.reps):
            random.Random(k).shuffle(o := ts[:])
            r = {t: run(a.cmd, t, a.ms, a.hash) for t in o}
            out.write(json.dumps({"cmd": a.cmd, "round": k, "order": o, "r": r}) + "\n"); out.flush()
            rounds.append(r)
    for t in ts:
        x = [r[t]["nps"] / r[ts[0]]["nps"] for r in rounds]
        m = sum(x) / len(x)
        q = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57}.get(len(x), 2.45)  # t, 95%, two-sided
        se = math.sqrt(sum((v - m) ** 2 for v in x) / max(1, len(x) - 1) / len(x))
        w = [r[t]["wait"] for r in rounds if r[t]["wait"] is not None]
        print(f"{t:>3} threads: {sum(r[t]['nps'] for r in rounds) / len(rounds):10.0f} /s  x{m:.2f} [{m - q * se:.2f}, {m + q * se:.2f}]"
              + (f"  waiting {sum(w) / len(w):.2f}% of thread time" if w else ""))


main()
