#!/usr/bin/env python3
"""Which settings choose better moves with many simulations? Positions, not games; the judge is Rustduck, an engine of another kind.

usage: settle.py gen OUT SKIP COUNT              positions from our own quick games after openings SKIP.. of openings-n.txt (three a game)
       settle.py run POSITIONS DB NAME=SIMS[@THREADS][#ENGINE][:ENV=V,..] ...     moves chosen from an empty tree (SIMS, or 250ms: by the clock);
                                                one thread and a search on each of CPUS, or THREADS on as many CPUs
       settle.py judge POSITIONS DB NODES        Rustduck after every move some setting chose, where they differ
       settle.py show POSITIONS DB BASE          mean loss against BASE in thousandths of a point a move, 95% by position
Environment: CPUS "3 4 5"; OURS, RD: commands.
"""
import json, math, os, random, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
CPUS = os.environ.get("CPUS", "0 1 2 3 4 5 6 7").split()


class E:
    def __init__(s, cmd, cpu, env={}):
        s.p = subprocess.Popen(["taskset", "-c", cpu, *cmd.split()], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env={**os.environ, **env})
        s.ask("uci", "uciok"); s.ask("isready", "readyok")
    def ask(s, x, w):
        s.p.stdin.write(x + "\n"); s.p.stdin.flush(); o = []
        for l in s.p.stdout:
            o.append(l)
            if l.startswith(w): return "".join(o)
        raise SystemExit("engine died")
    def go(s, pos, n, new=True):
        how = f"movetime {n[:-2]}" if str(n).endswith("ms") else f"nodes {n}"
        if new: s.ask("ucinewgame\nisready", "readyok")
        o = s.ask(f"{pos}\ngo {how}", "bestmove"); cp = re.findall(r"score (cp|mate) (-?\d+)", o)
        v = 0 if not cp else int(cp[-1][1]) if cp[-1][0] == "cp" else (30000 if int(cp[-1][1]) > 0 else -30000)
        return o.rsplit("bestmove", 1)[1].split()[0], v
    def end(s): s.p.kill(); s.p.wait()


def over(todo, make, one, t=1):
    """`one(engine, item)` for all items, an engine on each CPU, the next free one takes the next item."""
    it, out = iter(list(enumerate(todo))), {}
    def lane(c):
        e = make(c)
        while True:
            try: i, x = next(it)
            except StopIteration: break
            out[i] = one(e, x)
        e.end()
    sets = [",".join(CPUS[k:k + t]) for k in range(0, len(CPUS) - t + 1, t)]
    with ThreadPoolExecutor(len(sets)) as x: list(x.map(lane, sets))
    return [out[i] for i in range(len(todo))]


def main():
    global P, DB, D
    cmd, F = sys.argv[1], sys.argv[2]; here = os.path.dirname(os.path.abspath(__file__))
    ours = lambda env={}, exe=None: (lambda c: E(exe or os.environ["OURS"], c, {"MCTS_THREADS": "1", "MCTS_CONVERT": "0", "MCTS_EARLYSTOP": "0", **env}))
    if cmd == "gen":
        import chess
        L = [l.strip() for l in open(os.environ["OP"]) if l.startswith("fen")][int(sys.argv[3]):][:int(sys.argv[4])]
        def game(e, l):
            rng, b, mv, out = random.Random(l), chess.Board(l[4:]), [], []; want = {rng.randrange(2, 20), rng.randrange(20, 45), rng.randrange(45, 75)}
            for ply in range(76):
                if b.is_game_over(claim_draw=True): break
                p = f"position {l}" + (" moves " + " ".join(mv) if mv else ""); m, v = e.go(p, 3000, ply == 0)
                if ply in want and abs(v) < 250 and b.legal_moves.count() > 2: out.append(p)
                b.push_uci(m); mv.append(m)
            return out
        open(F, "w").write("".join(p + "\n" for g in over(L, ours(), game) for p in g)); sys.exit()
    P, DB = [l.strip() for l in open(F)], sys.argv[3]
    D = json.load(open(DB)) if os.path.exists(DB) else {"moves": {}, "judge": {}}
    def save(): json.dump(D, open(DB + ".tmp", "w")); os.rename(DB + ".tmp", DB)
    if cmd == "run":
        for a in sys.argv[4:]:
            name, s = a.split("=", 1); f = s.split(":", 1); env = dict(x.split("=") for x in f[1].split(",")) if len(f) > 1 else {}
            if name in D["moves"]: continue
            what, _, exe = f[0].partition("#"); what, _, t = what.partition("@"); t = int(t or 1); env["MCTS_THREADS"] = str(t)
            D["moves"][name] = over(P, ours(env, exe), lambda e, p: e.go(p, what)[0], t); save(); print(name, "done", flush=True)
    elif cmd == "judge":
        todo = [(p, m) for i, p in enumerate(P) for m in sorted({v[i] for v in D["moves"].values()}) if len({v[i] for v in D["moves"].values()}) > 1 and p + "|" + m not in D["judge"]]
        print(len(todo), "searches", flush=True)
        r = over(todo, lambda c: E(os.environ["RD"], c), lambda e, x: -e.go(x[0] + ("" if " moves " in x[0] else " moves") + " " + x[1], int(sys.argv[4]))[1])
        for (p, m), v in zip(todo, r): D["judge"][p + "|" + m] = v
        save()
    else:
        base = sys.argv[4]; pts = lambda i, m: 500 * (1 + math.tanh(D["judge"][P[i] + "|" + m] / 297)); random.seed(1)
        picks = [random.choices(range(len(P)), k=len(P)) for _ in range(1000)]
        for n, v in D["moves"].items():
            d = [0.0 if v[i] == D["moves"][base][i] else pts(i, D["moves"][base][i]) - pts(i, v[i]) for i in range(len(P))]
            q = sorted(sum(d[i] for i in p) / len(P) for p in picks); print(f"{n:14s} other move in {100 * sum(v[i] != D['moves'][base][i] for i in range(len(P))) / len(P):4.1f}%  loss against {base} {sum(d) / len(P):+.2f} [{q[25]:+.2f}, {q[974]:+.2f}] thousandths of a point a move")


if __name__ == "__main__":
    main()
