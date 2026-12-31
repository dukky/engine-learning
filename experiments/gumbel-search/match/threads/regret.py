#!/usr/bin/env python3
"""How good is a search with several threads at equal simulations? Not by games but by positions: how much worse, by long one-thread
searches, are the moves it chooses than those of the other settings?

usage: regret.py gen ENGINE OPENINGS SKIP COUNT > positions
       regret.py run POSITIONS OUT.json NAME=ENGINE:THREADS:SIMS[k][:ENV=V,..] ...    (adds to OUT.json; one search at a time per 4 CPUs)
       regret.py judge POSITIONS OUT.json ENGINE SIMS                              (long searches after each move that some setting chose)
       regret.py show POSITIONS OUT.json BASE                                      (mean loss against BASE, 95% interval)
"""
import sys, os, json, subprocess, random, re
from concurrent.futures import ThreadPoolExecutor
CPUS = os.cpu_count()
class E:
    def __init__(s, cmd, cpus, env={}):
        s.p = subprocess.Popen(["taskset", "-c", cpus, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env={**os.environ, "MCTS_CONVERT": "0", **env})
        s.ask("uci\nisready", "readyok")
    def ask(s, x, w):
        s.p.stdin.write(x + "\n"); s.p.stdin.flush(); o = []
        for l in s.p.stdout:
            o.append(l)
            if l.startswith(w): return "".join(o)
        raise SystemExit("engine died")
    def go(s, pos, n, new=True):
        o = s.ask(("ucinewgame\n" if new else "") + f"{pos}\ngo nodes {n}", "bestmove")
        cp = re.findall(r"score cp (-?\d+)", o)
        return o.split("bestmove")[1].split()[0], int(cp[-1]) if cp else None
def load(f): return [(l if l.startswith("position") else "position " + l).strip() for l in open(f) if l.startswith(("position", "fen", "startpos"))]
def move(e, p, sims):
    """`60000k`: with the tree kept from a search of as many simulations two plies before."""
    n = int(sims.rstrip("k")); t = p.split(" moves ")
    if sims.endswith("k") and len(t) > 1 and len(t[1].split()) > 1:
        before = " ".join(t[1].split()[:-2]); e.go(t[0] + (" moves " + before if before else ""), n)
        return e.go(p, n, False)[0]
    return e.go(p, n)[0]
cmd = sys.argv[1]
if cmd == "gen":
    import chess
    eng, ops, skip, count = sys.argv[2], load(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    def games(k):
        e, out, rng = E(eng, str(k), {"MCTS_THREADS": "1"}), [], random.Random(k)
        for l in ops[skip:skip + count][k::CPUS]:
            f = l.split(); i = f.index("moves") if "moves" in f else len(f)
            b = chess.Board() if f[1] == "startpos" else chess.Board(" ".join(f[2:i])); mv = f[i + 1:]
            for m in mv: b.push_uci(m)
            e.ask("ucinewgame\nisready", "readyok"); want = {rng.randrange(4, 24), rng.randrange(24, 50), rng.randrange(50, 80)}
            for ply in range(80):
                if b.is_game_over(claim_draw=True): break
                p = " ".join(f[:i]) + (" moves " + " ".join(mv) if mv else "")
                m, cp = e.go(p, 3000, False)
                if ply in want and cp is not None and abs(cp) < 250 and b.legal_moves.count() > 2: out.append(p)
                b.push_uci(m); mv.append(m)
        e.p.kill(); e.p.wait(); return out
    with ThreadPoolExecutor(CPUS) as x: print("\n".join(l for g in x.map(games, range(CPUS)) for l in g))
    sys.exit()
P, F = load(sys.argv[2]), sys.argv[3]
D = json.load(open(F)) if os.path.exists(F) else {"moves": {}, "judge": {}}
def save(): json.dump(D, open(F + ".tmp", "w")); os.rename(F + ".tmp", F)
if cmd == "run":
    for a in sys.argv[4:]:
        name, s = a.split("=", 1); f = s.split(":", 3); t = int(f[1]); env = dict(x.split("=") for x in f[3].split(",")) if len(f) > 3 else {}
        env = {"MCTS_EARLYSTOP": "0", "MCTS_QUICK": "0", **env, "MCTS_THREADS": str(t)}
        lanes = CPUS // t
        def part(k):
            e = E(f[0], ",".join(map(str, range(k * t, k * t + t))), env); r = [move(e, p, f[2]) for p in P[k::lanes]]; e.p.kill(); e.p.wait(); return r
        with ThreadPoolExecutor(lanes) as x: r = list(x.map(part, range(lanes)))
        D["moves"][name] = [r[i % lanes][i // lanes] for i in range(len(P))]; save(); print(name, "done", flush=True)
elif cmd == "judge":
    todo = [(p, m) for i, p in enumerate(P) if len({v[i] for v in D["moves"].values()}) > 1 for m in sorted({v[i] for v in D["moves"].values()}) if p + "|" + m not in D["judge"]]
    print(len(todo), "searches", flush=True)
    def part(k):
        e = E(sys.argv[4], str(k), {"MCTS_THREADS": "1", "MCTS_EARLYSTOP": "0", "MCTS_EDGES": "1"}); out = []
        for p, m in todo[k::CPUS]:
            o = e.ask(f"ucinewgame\n{p}{' ' if ' moves ' in p else ' moves '}{m}\ngo nodes {sys.argv[5]}", "bestmove")
            ed = re.findall(r":(\d+):(-?[\d.]+)", o.split("string edges")[-1].split("\n")[0]) if "string edges" in o else []
            n = sum(int(a) for a, _ in ed)
            # the value of the most visited answer; a finished game: mate or draw
            v = -float(max(ed, key=lambda x: int(x[0]))[1]) if n else (1.0 if "score mate" in o else 0.0)
            out.append((p + "|" + m, v))
        e.p.kill(); e.p.wait(); return out
    with ThreadPoolExecutor(CPUS) as x:
        for r in x.map(part, range(CPUS)): D["judge"].update(r)
    save()
else:
    base = sys.argv[4]; J = D["judge"]; bv = D["moves"][base]
    def val(i, m): return J.get(P[i] + "|" + m)
    ok = [i for i in range(len(P)) if len({v[i] for v in D["moves"].values()}) == 1 or all(val(i, v[i]) is not None for v in D["moves"].values())]
    top = {i: max((val(i, v[i]) or 0) for v in D["moves"].values()) for i in ok}
    print(f"{len(ok)} positions; loss in expected score per move, in thousandths (value difference / 2)")
    for n, v in D["moves"].items():
        d = [((val(i, bv[i]) or 0) - (val(i, v[i]) or 0)) * 500 for i in ok]
        b = sorted(sum(random.choices(d, k=len(d))) / len(d) for _ in range(2000))
        reg = sum((top[i] - (val(i, v[i]) or 0)) * 500 for i in ok) / len(ok)
        print(f"{n:14s} other move than {base} {sum(a != c for a, c in zip(v, bv)) / len(P):5.1%}  below the best {reg:6.2f}  worse than {base} by {sum(d) / len(d):+6.2f} [{b[50]:+.2f}, {b[1949]:+.2f}]")
