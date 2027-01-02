"""sweeps.py ENGINE SIMS MB...: for each limit and 1 (MCTS_CREW), 2, 4, 8 threads: four positions, each from an empty tree: sweeps, nodes of the tree at the end, visits a node."""
import os, re, subprocess, sys
P = ["startpos moves e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6", "startpos moves d2d4 g8f6 c2c4 e7e6 g1f3 d7d5 b1c3 f8e7 c1g5 e8g8", "fen r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10", "fen 8/5pk1/3p2p1/1p1Pp2p/1Pr1P2P/3R1PP1/5K2/8 w - - 0 40"]
for mb in sys.argv[3:]:
    for t in (1, 2, 4, 8):
        out = []
        for p in P:
            e = subprocess.Popen([sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=dict(os.environ, MCTS_CREW="1", MCTS_PARSTAT="1", MCTS_MEMSTAT="1", MCTS_EARLYSTOP="0"))
            e.stdin.write(f"uci\nsetoption name Threads value {t}\nsetoption name Hash value {mb}\nisready\nposition {p}\ngo nodes {sys.argv[2]}\n"); e.stdin.flush()
            for l in e.stdout:  # (`quit` would end the search)
                if l.startswith("bestmove"): break
            r = e.communicate("quit\n")[1]
            f = lambda x: int(re.findall(x, r)[-1]); out.append((f(r"sweeps: (\d+)"), f(r"mem: kept \d+ nodes (\d+)"), f(r"sims: (\d+)"), f(r"full: (\d+)")))
        print(f"{mb} MB, {t} threads: sweeps {[o[0] for o in out]}, nodes left {[o[1] for o in out]}, simulations {sorted({o[2] for o in out})}, ended early {sum(o[3] for o in out)}", flush=True)
