"""Weaker value help on the positions of misses.py (misses-RULES.md, "Afterwards"). misses_more.py O.jsonl ENGINE JUDGE OUT.jsonl"""
import json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.environ.get("UCI_DIR", "."))
from uci import RD
src, eng, judge, out = sys.argv[1:]
R = [r for r in map(json.loads, open(src)) if r["runs"] and (r["kind"] == "control" or (r["runs"]["base"]["cost"] or 0) >= 150)]
P = subprocess.Popen(["nice", "-n", "10", eng, "helped"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
J, modes, f = RD(judge), {"n500": "500:32", "n50": "50:32", "n1": "1:32", "fifth": "5000:32:0.2"}, open(out, "w")
for r in R:
    cost = {x["choice"]: x["cost"] for x in r["runs"].values()}; r["more"] = {}
    for name, m in modes.items():
        P.stdin.write(f"60000 {judge}:{m} - | {r['pos']}\n"); P.stdin.flush()
        c = P.stdout.readline().split("|")[0].strip()
        if not c: raise SystemExit("engine died")
        if c not in cost:
            x = J.ask(r["pos"] + " " + c, 400000)[0]
            cost[c] = None if x is None else r["top"] - max(-1000, min(1000, -x))
        r["more"][name] = cost[c] or 0
    f.write(json.dumps(r) + "\n"); f.flush()
M, C = [r for r in R if r["kind"] == "miss"], [r for r in R if r["kind"] == "control"]
B = np.random.default_rng(1).integers(0, len(M), (4000, len(M)))
for n in modes:
    x = np.array([r["more"][n] < 75 for r in M], float)
    print(f"{n}: repaired {x.mean():.0%} [{np.quantile(x[B].mean(1), .025):.0%}, {np.quantile(x[B].mean(1), .975):.0%}] of {len(M)}; controls wrong {sum(r['more'][n] >= 150 for r in C)} of {len(C)}")
print("OVER")
