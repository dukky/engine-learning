"""Why the search missed the moves that lost games; rules: misses-RULES.md. misses.py TURNS.jsonl ENGINE JUDGE OUT.jsonl (goes on where OUT ends);
misses.py OUT.jsonl prints the tables. TURNS: a game a line, our turns as [ply, score, best, played, ms, men, pieces] (Rustduck, 100,000 nodes)."""
import collections, json, os, random, subprocess, sys
CAP, N1 = 1000, 60000
cut = lambda x: max(-CAP, min(CAP, x))


def pick(games):
    phase = lambda n: 2 if n >= 9 else 1 if n >= 5 else 0
    for g in games:
        t = g["turns"]; s = [cut(r[1]) for r in t] + [-CAP]
        ok = [i for i, x in enumerate(s) if x >= -60]
        if not ok: continue
        t0 = ok[-1]; t1 = next(i for i in range(t0 + 1, len(s)) if all(x <= -200 for x in s[i:]))
        d, i = max((s[i] - s[i + 1], i) for i in range(t0, t1))
        if d < 150: continue
        c = [(phase(t[j][6]) != phase(t[i][6]), abs(s[j] - s[i]), j) for j in range(len(t)) if j != i and s[j] - s[j + 1] < 30 and s[j] > -200]
        yield g, i, [j for *_, j in sorted(c)]


def main(turns, engine, judge, out):
    sys.path.insert(0, os.environ.get("UCI_DIR", "."))
    from uci import RD
    J = RD(judge)
    P = subprocess.Popen(["nice", "-n", "10", engine, "helped"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    seen = {(r["id"], r["kind"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    f = open(out, "a")

    def look(pos, sims=N1, mode="-", show="-", raises=()):
        P.stdin.write(f"{sims} {mode} {show} {' '.join(raises)} | {pos}\n"); P.stdin.flush()
        l = P.stdout.readline()
        if not l: raise SystemExit("engine died: " + pos)
        a, b, c = l.rstrip("\n").split("|")
        rows = lambda x: {m: (float(p), int(v), float(q)) for m, p, v, q in (y.split(":") for y in x.split())}
        return a.strip(), rows(b), rows(c)

    for g, i, controls in pick([json.loads(l) for l in open(turns)]):
        rng = random.Random(g["id"])
        for kind, tries in (("miss", [i]), ("control", controls[:6])):
            if (g["id"], kind) in seen: continue
            for k in tries:
                ply, s100, _, played, ms, men, pieces = g["turns"][k]
                pos = f"{g['start']} moves {' '.join(g['moves'][:ply])}".rstrip(); costs = {}
                top, _, best = J.ask(pos, 400000)
                sep = " " if ply else " "
                def after(m):
                    if m not in costs:
                        x, _, r = J.ask(pos + (" " if ply else " ") + m, 400000)
                        costs[m] = [None if x is None else cut(top) - cut(-x), r]
                    return costs[m]
                after(played); after(best)
                if costs[played][0] is None: continue  # ends the game
                if kind == "miss" or costs[played][0] < 30: break
            else:
                k = None
            if k is None: continue
            near = [t[4] for t in g["turns"][max(0, k - 5):k + 6] if t is not g["turns"][k]]
            r = dict(id=g["id"], kind=kind, ply=ply, pieces=pieces, top=cut(top), good=best, played=played, played_cost=costs[played][0], ms=ms, near=sum(near) / max(1, len(near)), pos=pos, runs={})
            if kind == "control" or r["played_cost"] >= 150:
                def run(name, *a, **kw):
                    c, root, rep = look(pos, *a, **kw)
                    after(c); r["runs"][name] = dict(choice=c, cost=costs[c][0]); return c, root, rep
                c, root, rep = run("base")
                r["reply"] = R = costs[c][1]
                r["root"] = {m: root.get(m) for m in (best, c, played)}; r["seen"] = sum(x[1] for x in root.values())
                r["rep"] = rep.get(R); r["rep_seen"] = sum(x[1] for x in rep.values())
                for n in (4, 16): run(f"x{n}", N1 * n)
                if (kind == "miss" and (r["runs"]["x16"]["cost"] or 0) >= 75): run("x64", N1 * 64)
                if kind == "control" or (r["runs"]["base"]["cost"] or 0) >= 150:
                    fair = [best] + ([f"{c},{R}"] if R and R not in ("0000", "(none)") else [])
                    run("policy", raises=fair)
                    others = [m for m in root if m not in (best, c)] or [c]; ro = [m for m in rep if m != R]
                    run("placebo", raises=[rng.choice(others)] + ([f"{c},{rng.choice(ro)}"] if ro else []))
                    run("value", mode=f"{judge}:5000:32")
            f.write(json.dumps(r) + "\n"); f.flush()


def tables(out):
    import numpy as np
    R = [json.loads(l) for l in open(out)]; M = [r for r in R if r["kind"] == "miss"]; C = [r for r in R if r["kind"] == "control"]
    K = [r for r in M if r["runs"]]; cost = lambda r, n: r["runs"][n]["cost"] or 0
    pct = lambda a, b: f"{a}/{b} ({a / max(1, b):.0%})"
    print(f"misses {len(M)}, confirmed at 400,000 nodes {len(K)}; controls {len(C)}, median score miss {np.median([r['top'] for r in K]):.0f} control {np.median([r['top'] for r in C]):.0f}")
    for name, S in (("misses", K), ("controls", C)):
        for n in ("base", "x4", "x16"): print(f"  {name} {n}: right {pct(sum(cost(r, n) < 75 for r in S), len(S))}, wrong {pct(sum(cost(r, n) >= 150 for r in S), len(S))}, same move as in the game {pct(sum(r['runs'][n]['choice'] == r['played'] for r in S), len(S))}")
    X = [r for r in K if cost(r, "x16") >= 75]; print("  not right at x16, right at x64:", pct(sum(cost(r, "x64") < 75 for r in X), len(X)))

    def cause(r):
        if cost(r, "base") < 75: return "d not repeated"
        if cost(r, "base") < 150: return "- half wrong (75-150)"
        g, p = r["root"][r["good"]], r["rep"]
        a1 = g is None or g[0] < .02 and g[1] < .01 * r["seen"]; a2 = p is not None and p[0] < .03 and p[1] < .05 * r["rep_seen"]
        if a1 or a2: return "a policy: " + ("both" if a1 and a2 else "our move" if a1 else "their reply")
        return "c too few visits" if cost(r, "x4") < 75 else "b value"
    W = [r for r in K if cost(r, "base") >= 150]
    n = collections.Counter(map(cause, K)); print("causes:"); [print("  ", k, pct(v, len(K))) for k, v in sorted(n.items())]
    print("time for the move / its neighbours: " + ", ".join(f"{t} {np.median([r['ms'] / max(1, r['near']) for r in S]):.2f}" for t, S in (("not repeated", [r for r in K if cost(r, "base") < 75]), ("repeated", W), ("controls", C)) if S))
    rng = np.random.default_rng(1); fix = {h: np.array([cost(r, h) < 75 for r in W], float) for h in ("policy", "placebo", "value", "x4", "x16")}
    B = rng.integers(0, len(W), (4000, len(W))); ci = lambda x: "[%.0f%%, %.0f%%]" % tuple(100 * np.quantile(x[B].mean(1), [.025, .975]))
    print(f"repaired of {len(W)} repeated misses:"); [print(f"   {h}: {x.mean():.0%} {ci(x)}") for h, x in fix.items()]
    for a, b in (("policy", "value"), ("policy", "placebo"), ("policy", "x4"), ("value", "x4")): print(f"   {a} - {b}: {(fix[a] - fix[b]).mean():+.0%} {ci(fix[a] - fix[b])}")
    for k in sorted(set(map(cause, W))): S = [i for i, r in enumerate(W) if cause(r) == k]; print(f"   {k} ({len(S)}): " + ", ".join(f"{h} {x[S].mean():.0%}" for h, x in fix.items()))
    print("controls, wrong choices:", ", ".join(f"{h} {sum(cost(r, h) >= 150 for r in C)}" for h in ("base", "policy", "placebo", "value", "x4", "x16")), "of", len(C))


if __name__ == "__main__":
    main(*sys.argv[1:]) if len(sys.argv) > 2 else tables(sys.argv[1])
