"""`MCTS_VETO` on the positions of misses-RULES.md, offline: veto_screen.py O.jsonl ENGINE RUSTDUCK OUT.jsonl PART PARTS
The engine (its settings from the environment, MCTS_ROOTLOG=1) searches 60,000 simulations; Rustduck scores its six
most visited moves at several node counts, and the judge (400,000 nodes) prices each. The rule is then applied to
these numbers by veto_rules.py. Repeated misses and controls as in sub_screen.py."""
import json, subprocess, sys

from uci import RD

src, engine, duck, out, part, parts = sys.argv[1:]
R = [json.loads(l) for l in open(src)]
S = [r for r in R if r["runs"] and (r["kind"] == "control" or (r["runs"]["base"]["cost"] or 0) >= 150)][int(part)::int(parts)]
J, D = RD(duck), RD(duck)
P = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)


def until(cmd, end):
    P.stdin.write(cmd + "\n"); P.stdin.flush()
    seen = []
    for l in P.stdout:
        seen.append(l)
        if l.startswith(end):
            return seen
    raise SystemExit("engine died: " + cmd)


until("uci\nisready", "readyok")
with open(out, "w") as f:
    for r in S:
        until("ucinewgame\nisready", "readyok")
        lines = until("position " + r["pos"] + "\ngo nodes 60000", "bestmove")
        choice = lines[-1].split()[1]
        root = next((l.split()[3:] for l in lines if l.startswith("info string root")), [])
        root = sorted(((m, int(n), float(q)) for m, n, q in (x.split(":") for x in root)), key=lambda x: -x[1])
        cand = [x for x in root if x[0] == choice] + [x for x in root if x[0] != choice][:5]
        glue = " " if " moves " in r["pos"] else " moves "
        known = {x["choice"]: x["cost"] for x in r["runs"].values()}
        row = dict(id=r["id"], kind=r["kind"], choice=choice, cand=[])
        for n in (2000, 5000, 20000, 80000):
            D.w("ucinewgame")
            for i, (m, v, q) in enumerate(cand):
                x = D.ask(r["pos"] + glue + m, n, fresh=False)[0]
                if n == 2000:
                    c = known.get(m)
                    if c is None:
                        y = J.ask(r["pos"] + glue + m, 400000)[0]
                        c = None if y is None else r["top"] - max(-1000, min(1000, -y))
                    row["cand"].append(dict(m=m, v=v, q=q, cost=c or 0, s={}))
                row["cand"][i]["s"][str(n)] = None if x is None else -x
        f.write(json.dumps(row) + "\n"); f.flush()
print("OVER")
