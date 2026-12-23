"""label.py ENGINE NODES SEED OUT LIST (a file with one dump file per line): labels search leaves for Rustduck's trainer.

Reads the leaves of `MCTS_DUMP` files (fen first, tab-separated), drops repeats (board, side, castling, en passant), and writes
`FEN | score, White's view | 0.5` lines (`nnue-trainer convert` turns them into records; the result is a placeholder, train with
--lambda 0). Score: that of a NODES-node search by ENGINE (Rustduck), one thread, 1 MB hash kept from leaf to leaf, in the units in
which our own net's value is tanh(score / 800): the label of the step 0 match was tanh(cp / 309), so score = cp x 800 / 309.
Repeats between workers and batches are dropped by merge.py. Files are read in an order fixed by SEED. Last line on stderr: counts and speed.
"""
import random, subprocess, sys, time

K = 800 / 309
eng, nodes, seed, out, files = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sorted(open(sys.argv[5]).read().split())
random.Random(seed).shuffle(files)
p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1 << 16)


def send(s):
    p.stdin.write(s + "\n")
    p.stdin.flush()


def score(fen, n):
    """Centipawns for the side to move; a mate counts 10,000. None: no score within n nodes."""
    send(f"position fen {fen}\ngo nodes {n}")
    cp = None
    for l in p.stdout:
        if l.startswith("bestmove"):
            return cp
        if " score " in l and "bound" not in l:
            kind, x = l.split(" score ")[1].split()[:2]
            cp = (10000 if int(x) > 0 else -10000) if kind == "mate" else int(x)
    sys.exit(f"the engine stopped at {fen}")


send("uci\nsetoption name Hash value 1\nsetoption name Threads value 1\nisready")
while not (l := p.stdout.readline()).startswith("readyok"):
    if not l:
        sys.exit("the engine does not start")
seen, n, again, t0 = set(), 0, 0, time.time()
with open(out + ".part", "w") as o:
    for f in files:
        for line in open(f):
            if line.count("\t") != 3 or not line.endswith("\n"):
                continue  # a line cut off at the end of a process
            fen = line.split("\t")[0]
            key = " ".join(fen.split()[:4])
            if key in seen:
                again += 1
                continue
            seen.add(key)
            for m in (nodes, 10 * nodes, 100 * nodes, 10000 * nodes):
                cp = score(fen, m)
                if cp is not None:
                    break
            else:
                sys.exit(f"no score: {fen}")
            if fen.split()[1] == "b":
                cp = -cp
            o.write(f"{fen} | {cp * K:.0f} | 0.5\n")
            n += 1
send("quit")
import os
os.rename(out + ".part", out)
print(f"{out}: {n} positions, {again} repeats dropped, {n / (time.time() - t0):.0f}/s", file=sys.stderr)
