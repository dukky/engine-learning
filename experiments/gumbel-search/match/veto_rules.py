"""The rule of `MCTS_VETO` on the numbers of veto_screen.py: veto_rules.py FILE..."""
import json, sys

R = [r for r in (json.loads(l) for f in sys.argv[1:] for l in open(f)) if r["cand"]]  # (endgame conversion has no tree)
M, C = [r for r in R if r["kind"] == "miss"], [r for r in R if r["kind"] == "control"]


def pick(r, n, k, t, frac=0.02):
    """The move's index among the candidates (0: the tree's choice) after the check."""
    c = r["cand"]
    if not c:
        return 0
    others = [i for i in range(1, len(c)) if c[i]["v"] >= max(1, int(frac * c[0]["v"]))][: k - 1]
    s = [c[i]["s"][str(n)] for i in [0] + others]
    if not others or None in s or s[0] >= max(s) - t:
        return 0
    return next(i for i, x in zip(others, s[1:]) if x >= max(s) - t)


base = sum(r["cand"][0]["cost"] < 75 for r in M), sum(r["cand"][0]["cost"] >= 150 for r in C)
print(f"tree alone: right on {base[0]} of {len(M)} misses, wrong on {base[1]} of {len(C)} controls")
print("nodes  k  margin | misses right  controls wrong | fired  better  worse (by 75 cp) | mean cost cut, cp")
for n in (2000, 5000, 20000, 80000):
    for k in (2, 4, 6):
        for t in (50, 100, 150, 200, 300):
            a = [(r, pick(r, n, k, t)) for r in R]
            right = sum(r["cand"][i]["cost"] < 75 for r, i in a if r["kind"] == "miss")
            wrong = sum(r["cand"][i]["cost"] >= 150 for r, i in a if r["kind"] == "control")
            d = [r["cand"][0]["cost"] - r["cand"][i]["cost"] for r, i in a if i]
            print(f"{n:5} {k:2} {t:6} | {right:12} {wrong:15} | {len(d):5} {sum(x >= 75 for x in d):7} {sum(x <= -75 for x in d):6} | {sum(d) / len(R):6.1f}")
