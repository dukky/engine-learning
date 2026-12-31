"""Another kind of search as a judge: Rustduck, a fixed number of nodes, on part of the judged nodes. judge.py DIR ENGINE OUT WORKERS"""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from data import *

base, engine, out, workers = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
R, F = load(base, "rec", REC), fens(base)
assert len(R) == len(F)
pick = np.flatnonzero((R["tree"] // 2 % 8 == 3) & (R["level"] <= 256))


def work(w):
    p = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    p.stdin.write("setoption name Hash value 64\n")
    res = []
    for i in pick[w::workers]:
        p.stdin.write(f"ucinewgame\nposition fen {F[i]}\ngo nodes 100000\n")
        s = np.nan
        for l in p.stdout:
            t = l.split()
            if "score" in t:
                k = t.index("score")
                s = float(t[k + 2]) if t[k + 1] == "cp" else (30000.0 if int(t[k + 2]) > 0 else -30000.0)
            if l.startswith("bestmove"):
                break
        res.append((i, s))
    p.stdin.write("quit\n")
    return res


with ThreadPoolExecutor(workers) as ex:
    v = sorted(sum(ex.map(work, range(workers)), []))
np.save(out, np.array(v))
print(len(v), "judged")
