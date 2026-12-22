"""uci.py search ENGINE NODES IN OUT : IN lines from roots.tsv; writes id, best move (engine settings from the environment).
uci.py label STOCKFISH NODES IN OUT: IN lines are FENs; writes fen, expected score of the side to move, cp or mate.
Appends and skips what OUT already holds."""
import subprocess, sys, os
mode, eng, nodes, inp, out = sys.argv[1:6]
done = {l.split("\t")[0] for l in open(out) if l.endswith("\n")} if os.path.exists(out) else set()
p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
def send(s): p.stdin.write(s + "\n"); p.stdin.flush()
send("uci")
if mode == "label":
    for o in ("Threads value 1", "Hash value 16" if int(nodes) < 500000 else "Hash value 64", "UCI_ShowWDL value true"): send("setoption name " + o)
send("isready")
while p.stdout.readline().strip() != "readyok": pass
with open(inp) as f, open(out, "a", buffering=1) as o:
    for l in f:
        l = l.rstrip("\n"); c = l.split("\t")
        if c[0] in done: continue
        done.add(c[0]); send("ucinewgame"); send(c[4] if mode == "search" else "position fen " + c[0]); send("isready"); send("go nodes " + nodes); es = sc = None
        while True:
            r = p.stdout.readline()
            if not r: sys.exit("engine died at " + l)
            if " wdl " in r and "bound" not in r:
                t = r.split(); i = t.index("wdl"); es = (int(t[i + 1]) + int(t[i + 2]) / 2) / 1000; j = t.index("score"); sc = t[j + 1] + " " + t[j + 2]
            if r.startswith("bestmove"): break
        o.write(f"{c[0]}\t{r.split()[1]}\n" if mode == "search" else f"{c[0]}\t{es}\t{sc}\n")
send("quit")
