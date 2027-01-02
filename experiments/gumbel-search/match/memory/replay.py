#!/usr/bin/env python3
"""Memory over whole games: our turns of recorded games again, on a clock of our own.

usage: replay.py OUT.jsonl BASE+INC GAMES.json FROM COUNT ENGINE [OPTION=VALUE ...]      (settings and MCTS_THREADS from the environment; MCTS_MEMSTAT is set)
       replay.py pack GAMES.json FILE.pgn ...                                           (python-chess; ours is the side named mcts*)
The moves are those of the game whatever the engine now answers; its clock runs by what it uses, the opponent answers at once. One engine process a game.
"""
import json, re, subprocess, sys, time, os
if sys.argv[1] == "pack":
    import chess.pgn
    G = []
    for f in sys.argv[3:]:
        with open(f) as h:
            while g := chess.pgn.read_game(h):
                mv = [m.uci() for m in g.mainline_moves()]; book = sum("book" in str(getattr(n, "comments", None) or n.comment) for n in g.mainline())
                G.append({"white": g.headers["White"].startswith("mcts"), "fen": g.headers.get("FEN"), "moves": mv, "book": book, "file": os.path.basename(f), "round": g.headers.get("Round")})
    json.dump(G, open(sys.argv[2], "w")); print(len(G), "games"); sys.exit()
out, tc, games, a, n, exe, *opts = sys.argv[1:]; base, inc = (float(x) * 1000 for x in tc.split("+")); G = json.load(open(games))[int(a):int(a) + int(n)]
for k, g in enumerate(G):
    p = subprocess.Popen(exe.split(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "MCTS_MEMSTAT": "1"})
    put = lambda s: (p.stdin.write(s + "\n"), p.stdin.flush())
    def until(w):
        o = []
        for l in p.stdout:
            o.append(l)
            if l.startswith(w): return "".join(o)
        raise SystemExit("engine gone:\n" + "".join(o)[-1500:])
    put("uci"); until("uciok"); [put("setoption name %s value %s" % tuple(o.split("=", 1))) for o in opts]; put("isready"); until("readyok"); put("ucinewgame")
    start = "fen " + g["fen"] if g["fen"] else "startpos"; first = (g["fen"] or "x w").split()[1] == "w"; left, M, same = base, [], 0
    for i in range(g["book"], len(g["moves"])):
        if ((i % 2 == 0) == first) != g["white"]: continue
        put(f"position {start} moves " + " ".join(g["moves"][:i]) if i else f"position {start}"); t = time.perf_counter(); c = int(max(left, 1))
        put(f"go wtime {c} btime {c} winc {int(inc)} binc {int(inc)}"); o = until("bestmove"); dt = (time.perf_counter() - t) * 1000; left += inc - dt; same += o.rsplit("bestmove", 1)[1].split()[0] == g["moves"][i]
        m = re.findall(r"^mem: .*", o, re.M); nd = re.findall(r" nodes (\d+) time", o); M.append([i, round(dt), int(nd[-1]) if nd else 0] + ([int(x) for x in re.findall(r"\d+", m[-1])] if m else []))
    try: hwm = next(int(l.split()[1]) >> 10 for l in open(f"/proc/{p.pid}/status") if l.startswith("VmHWM"))  # (also for engines without MCTS_MEMSTAT)
    except OSError: hwm = 0
    put("quit"); p.wait(); open(out, "a").write(json.dumps({"game": int(a) + k, "tc": tc, "threads": os.environ.get("MCTS_THREADS", "1"), "opts": opts, "left": round(left), "same": same, "turns": len(M), "peak": hwm, "mem": M}) + "\n"); print(k, len(M), "turns, peak MB", hwm, "left ms", round(left), flush=True)
