"""speed3.py THREADS SIMS GAMES SECONDS NAME=BINARY...: searches of SIMS simulations along recorded games, every second ply (so the tree is kept),
the engines in turns, the order changing. Prints for each pair of engines the time of the second over the first: mean of the logarithms by
game, with a 95% interval over games; and the parts that `crew:` names (ms before the threads, to find and keep, forget, make room, start)."""
import json, math, os, re, subprocess, sys, time, statistics as st
T, SIMS, GAMES, SECS = (int(x) for x in sys.argv[1:5]); E = dict(a.split("=", 1) for a in sys.argv[5:]); N = list(E); games = json.load(open("games100.json"))
end = time.time() + SECS; rows = []; parts = {n: [] for n in N}
def play(exe, g, n):
    p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=dict(os.environ, MCTS_PARSTAT="1", MCTS_EARLYSTOP="0"))
    put = lambda x: (p.stdin.write(x + "\n"), p.stdin.flush()); out = []
    put(f"uci\nsetoption name Threads value {T}\nisready")
    for k in range(10, 42, 2):
        m = " ".join(g["moves"][:k]); put(f"position {'fen ' + g['fen'] if g['fen'] else 'startpos'} moves {m}"); put(f"go nodes {SIMS}")
        for l in p.stdout:
            if l.startswith("bestmove"): break
        l = p.stderr.readline()
        while not l.startswith("crew:"): l = p.stderr.readline()
        out.append(float(re.search(r" ms ([\d.]+)", l)[1])); x = re.search(r"start \[(.*?)\]", l)
        parts[n].append([float(re.search(r", ([\d.]+) of them", l)[1]), float(re.search(r"waiting ([\d.]+)%", l)[1])] + ([float(v) for v in x[1].split(",")] if x else []))
    put("quit"); p.wait(); return sum(out[1:])  # (the first search has memory to touch)
for i in range(GAMES):
    if time.time() > end: break
    g = [g for g in games if len(g["moves"]) >= 42][i * 7]; t = {n: 0 for n in N}
    for r in range(2):
        for n in (N[(i + r) % len(N):] + N[:(i + r) % len(N)])[::1 if r == 0 else -1]: t[n] += play(E[n], g, n)
    rows.append(t); print(i, {n: round(v) for n, v in t.items()}, flush=True)
for a in range(len(N)):
    for b in range(a + 1, len(N)):
        d = [math.log(r[N[b]] / r[N[a]]) for r in rows]; m = st.mean(d); e = 2.1 * st.stdev(d) / math.sqrt(len(d))
        print(f"{T} threads, {N[b]} over {N[a]}: {math.exp(m):.4f} [{math.exp(m - e):.4f}, {math.exp(m + e):.4f}] over {len(d)} games")
old, new = [r for r in N if r[0] == "o"], [r for r in N if r[0] == "n"]
d = [st.mean(math.log(r[n]) for n in new) - st.mean(math.log(r[n]) for n in old) for r in rows]; m = st.mean(d); e = 2.1 * st.stdev(d) / math.sqrt(len(d))
print(f"{T} threads, NEW OVER OLD: {math.exp(m):.4f} [{math.exp(m - e):.4f}, {math.exp(m + e):.4f}]")
for n in N: print("  ", n, "ms before the threads, waiting %, stages:", [round(st.mean(x), 2) for x in zip(*parts[n])])
