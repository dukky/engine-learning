"""merge.py OUT VAL [LIMIT] BATCH...: one training text from labelled batches, without repeats and without any position of VAL.

VAL and BATCH are gen.sh's text files; LIMIT (a number) shuffles and keeps that many positions; without it the
order stays (20 million do not fit in memory; the trainer shuffles). Same position: board, side, castling, en passant.
"""
import hashlib, os, random, sys

args = sys.argv[1:]
out, val = args[:2]
limit = int(args.pop(2)) if args[2].isdigit() else None
key = lambda l: hashlib.blake2b(" ".join(l.split()[:4]).encode(), digest_size=8).digest()
held = {key(l) for l in open(val)}
seen, lines, n, rep, inval = set(), [], 0, 0, 0
with open(out + ".part", "w") as o:
    for f in args[2:]:
        for l in open(f):
            k = key(l)
            if k in held:
                inval += 1
            elif k in seen:
                rep += 1
            else:
                seen.add(k)
                n += 1
                lines.append(l) if limit else o.write(l)
    if limit:
        random.Random(1).shuffle(lines)
        o.writelines(lines[:limit])
os.rename(out + ".part", out)
print(f"{out}: {min(n, limit or n)} of {n} positions; dropped {rep} repeats, {inval} that are in {val}")
