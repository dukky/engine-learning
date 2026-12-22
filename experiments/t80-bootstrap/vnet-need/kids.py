"""kids.py DATA: from roots.tsv and set.* (id, move) write kids.map (id, move, fen or mate/draw) and kids.in (FENs to label)."""
import sys, glob, chess
D = sys.argv[1]; fen = {l.split("\t")[0]: l.rstrip("\n").split("\t")[5] for l in open(f"{D}/roots.tsv")}
mv = sorted({tuple(l.split()) for f in glob.glob(f"{D}/set.*") if not f.endswith(".in") for l in open(f)}); out = set()
with open(f"{D}/kids.map", "w") as o:
    for i, m in mv:
        b = chess.Board(fen[i]); b.push_uci(m); k = "mate" if b.is_checkmate() else "draw" if b.is_game_over() else b.fen()
        print(i, m, k, sep="\t", file=o)
        if len(k) > 5: out.add(k)
open(f"{D}/kids.in", "w").write("\n".join(sorted(out)) + "\n"); print(len(mv), "moves,", len(out), "to label")
