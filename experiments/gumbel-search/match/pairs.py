"""Score matches by opening pair (each opening is played twice, colours swapped).

usage: pairs.py games-NAME-SHARD.jsonl ...
The two games of a pair are not independent, so the interval comes from the spread of
the pair scores (0, 1/4, 1/2, 3/4, 1: the pentanomial counts), not from single games.
"""
import collections, json, math, os, sys


def elo(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return -400 * math.log10(1 / p - 1)


def stats(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, n - 1) / n)


def main():
    pairs, games = collections.defaultdict(lambda: collections.defaultdict(list)), collections.defaultdict(list)
    for f in sys.argv[1:]:
        name = os.path.basename(f)[len("games-"):].rsplit("-", 1)[0]
        for line in open(f):
            r = json.loads(line)
            pairs[name][r["start"]].append(r["res_a"])
            games[name].append(r)
    for name in sorted(pairs):
        full = [sum(v) / 2 for v in pairs[name].values() if len(v) == 2]
        g = games[name]
        res = [r["res_a"] for r in g]
        m, se = stats(full)
        lo, hi = m - 1.96 * se, m + 1.96 * se
        penta = [sum(x == k / 4 for x in full) for k in range(5)]
        bad = collections.Counter(r["reason"].split()[0] for r in g if r["reason"].split()[0] in ("time", "illegal", "hung", "crashed"))
        print(f"- {name}: {len(full)} pairs ({len(g)} games, +{res.count(1.0)} ={res.count(0.5)} -{res.count(0.0)}), "
              f"score {m:.4f} [{lo:.4f}, {hi:.4f}], Elo {elo(m):+.0f} [{elo(lo):+.0f}, {elo(hi):+.0f}], "
              f"pairs 0..1 {penta}, time/illegal/hung losses {dict(bad)}")
        n = [r["nodes"] for r in g if "nodes" in r]
        if n:
            mean = [sum(x[k] for x in n) / max(1, sum(x["moves_" + k] for x in n)) for k in "ab"]
            print(f"  nodes a move, as each engine reports them: {mean[0]:.0f} against {mean[1]:.0f}")


if __name__ == "__main__":
    main()
