"""The small search (MCTS_SUB) on the positions of misses.py: sub_screen.py O.jsonl ENGINE JUDGE OUT.json
The engine's settings come from the environment. Repeated misses: repaired if the choice costs under 75; controls:
wrong from 150. The judge is Rustduck at 400,000 nodes, as in misses-RULES.md."""
import json, subprocess, sys, time

from uci import RD

src, engine, judge, out = sys.argv[1:]
R = [json.loads(l) for l in open(src)]
S = [r for r in R if r["runs"] and (r["kind"] == "control" or (r["runs"]["base"]["cost"] or 0) >= 150)]
J = RD(judge)
P = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)


def until(cmd, end):
    P.stdin.write(cmd + "\n"); P.stdin.flush()
    for l in P.stdout:
        if l.startswith(end):
            return l
    raise SystemExit("engine died: " + cmd)


until("uci\nisready", "readyok")
res, ms = [], 0.0
for r in S:
    cost = {x["choice"]: x["cost"] for x in r["runs"].values()}
    until("ucinewgame\nisready", "readyok")
    t = time.time()
    move = until("position " + r["pos"] + "\ngo nodes 60000", "bestmove").split()[1]
    ms += 1000 * (time.time() - t)
    if move not in cost:
        x = J.ask(r["pos"] + (" " if " moves " in r["pos"] else " moves ") + move, 400000)[0]
        cost[move] = None if x is None else r["top"] - max(-1000, min(1000, -x))
    res.append(dict(id=r["id"], kind=r["kind"], move=move, cost=cost[move] or 0))
M = [x for x in res if x["kind"] == "miss"]; C = [x for x in res if x["kind"] == "control"]
s = dict(repaired=sum(x["cost"] < 75 for x in M), misses=len(M), wrong=sum(x["cost"] >= 150 for x in C), controls=len(C), ms=round(ms / len(S)))
json.dump(dict(summary=s, rows=res), open(out, "w"))
print(s)
