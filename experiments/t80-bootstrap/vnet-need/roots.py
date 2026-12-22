"""roots.py GAMES.jsonl... > roots.tsv: two random plies per game with our engine to move.
Columns: id, opening, half (A choose, B report), result for us, uci position command, fen."""
import sys, json, random, hashlib, chess
rng = random.Random(22); n = 0
for f in sorted(sys.argv[1:]):
    for l in open(f):
        g = json.loads(l); st = g["start"]; b = chess.Board(st[4:] if st.startswith("fen ") else chess.STARTING_FEN)
        fens = []
        for i, m in enumerate(g["moves"]):
            if (b.turn == chess.WHITE) == g["a_white"]: fens.append((i, b.fen()))
            b.push_uci(m)
        half = "AB"[hashlib.md5(st.encode()).digest()[0] & 1]
        for i, fen in rng.sample(fens, min(2, len(fens))):
            print(n, hashlib.md5(st.encode()).hexdigest()[:8], half, g["res_a"], f"position {st} moves {' '.join(g['moves'][:i])}".removesuffix(" moves "), fen, sep="\t"); n += 1
