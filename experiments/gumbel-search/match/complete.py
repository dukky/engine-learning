"""Is a match whole?  complete.py OPENINGS GAMES.jsonl ..   Every opening of the file must have exactly two games, one with each colour, and nothing else may be there: so a
shard that was played again counts once. Also counts what ended by a fault, for each side. Ends with 1 if the match is not whole or a side has more than 1% faults."""
import collections, json, sys

ops = [l.strip().split(" moves ")[0] for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
games = [json.loads(l) for f in sys.argv[2:] for l in open(f) if l.strip()]
by = collections.defaultdict(list)
for g in games:
    by[g["start"]].append(g["a_white"])
bad = {o: by.get(o, []) for o in ops if sorted(by.get(o, [])) != [False, True]}
strange = [s for s in by if s not in set(ops)]
faults = collections.Counter()
for g in games:
    if g["reason"] not in ("checkmate", "draw", "ply cap"):
        faults["A" if g["res_a"] == 0 else "B", g["reason"].split()[0]] += 1
side = {s: sum(n for (x, _), n in faults.items() if x == s) for s in "AB"}
print(f"{len(games)} games, {len(ops)} openings asked for; not played exactly twice with colours exchanged: {len(bad)}; openings that do not belong here: {len(strange)}")
for o, v in list(bad.items())[:5]:
    print(f"  {len(v)} games: {o}")
print("faults:", dict(side), {f"{s} {r}": n for (s, r), n in faults.items()})
whole = not bad and not strange and len(games) == 2 * len(ops) and len(set(ops)) == len(ops)
clean = max(side.values()) * 100 <= len(games)
print("WHOLE" if whole else "NOT WHOLE", "and", "CLEAN" if clean else "VOID: more than 1% faults on a side")
sys.exit(not (whole and clean))
