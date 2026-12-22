"""Nodes per second against threads, for any UCI engine with a Threads option.

usage: speed.py --cmd CMD --threads 1,2,4,6,8,12,2s --ms 2000 --reps 5 --out speed.jsonl
Up to 6 threads run on one hardware thread per core (Linux, cpus 0,2,4..), more on all
of them; "2s" is two threads on the two hardware threads of one core. Settings are
interleaved in a new random order every round, each search starts from an empty hash
or tree. Speed = summed nodes / summed time over the positions; ratios to 1 thread are
taken round by round, the interval is 1.96 standard errors over the rounds.
"""
import argparse, json, math, os, random, re, shlex, subprocess, time

FENS = [
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10",
    "2r2rk1/1bqnbppp/pp1ppn2/8/2PNP3/1PN1BP2/P2Q2PP/2RR1BK1 w - - 0 15",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "8/5pk1/6p1/3P4/1p3P2/1P4P1/5K2/8 w - - 0 40",
    "3r2k1/pp3ppp/2n1b3/8/4N3/2P1B3/PP3PPP/3R2K1 w - - 0 22",
]


def cpus(t):
    if "SPEED_CPUS" in os.environ:
        return os.environ["SPEED_CPUS"]  # to try the script out on a busy machine
    if t == "2s":
        return "0,1"
    n = int(t)
    return ",".join(str(2 * i) for i in range(6)) if n <= 6 else "0-11"


def run(cmd, t, ms, hash_mb):
    n = 2 if t == "2s" else int(t)
    p = subprocess.Popen(["taskset", "-c", cpus(t)] + shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, bufsize=1, env=dict(os.environ, MCTS_PROF="1"))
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
        secs += time.perf_counter() - t0
        nodes += int(re.search(r" nodes (\d+)", info).group(1))
    send("quit")
    err = p.stderr.read()
    p.wait()
    waits = [float(x) for x in re.findall(r"waiting ([\d.]+)%", err)]
    return {"threads": t, "nps": nodes / secs, "wait": sum(waits[-len(FENS):]) / len(FENS) if waits else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", required=True); ap.add_argument("--threads", default="1,2,4,6,8,12,2s")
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
        se = math.sqrt(sum((v - m) ** 2 for v in x) / max(1, len(x) - 1) / len(x))
        w = [r[t]["wait"] for r in rounds if r[t]["wait"] is not None]
        print(f"{t:>3} threads: {sum(r[t]['nps'] for r in rounds) / len(rounds):10.0f} /s  x{m:.2f} [{m - 1.96 * se:.2f}, {m + 1.96 * se:.2f}]"
              + (f"  waiting {sum(w) / len(w):.2f}% of thread time" if w else ""))


main()
