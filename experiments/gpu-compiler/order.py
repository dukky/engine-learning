#!/usr/bin/env python3
"""The order of the steps in a pass, from how often each follows each (check --count): a game does all steps it can in one pass as long as each stands
behind the one before, so the counts that lead backwards are to be few. order.py COUNTS.json ORDER.json"""
import json, sys
d = json.load(open(sys.argv[1])); went = [(a, b, n) for a, b, n in d['went'] if a != b and b != 'S_WAIT']  # who waits for the net begins the next launch, whose first step that is
names = sorted({x for a, b, _ in went for x in (a, b)}); w = {}
for a, b, n in went: w[a, b] = n
def back(o): at = {n: i for i, n in enumerate(o)}; return sum(n for (a, b), n in w.items() if at[a] > at[b])
def cost_of(a, b): return w.get((b, a), 0)  # a before b
import random
best = None
for seed in range(40):
    r = random.Random(seed); o = [n for n in names if n != 'S_WAIT']; r.shuffle(o); o.insert(0, 'S_WAIT'); change = True
    while change:  # each step to its best place while the others stand
        change = False
        for n in r.sample(names, len(names)):
            if n == 'S_WAIT': continue
            i = o.index(n); rest = o[:i] + o[i + 1:]
            c = sum(cost_of(n, x) for x in rest); costs = [c]
            for x in rest: c += cost_of(x, n) - cost_of(n, x); costs.append(c)
            k = min(range(1, len(costs)), key=lambda k: (costs[k], abs(k - i)))
            if costs[k] < costs[i]: rest.insert(k, n); o = rest; change = True
    if best is None or back(o) < back(best): best = o
total = sum(w.values()); print(f'{len(names)} steps; {total / d["nodes"]:.2f} changes of step a node, backwards {back(best) / d["nodes"]:.3f} a node')
at = {n: i for i, n in enumerate(best)}
if len(sys.argv) > 3:
    print(' '.join(n[2:] for n in best))
    for (a, b), n in sorted(w.items(), key=lambda x: -x[1]):
        if at[a] > at[b] and n / d['nodes'] > 0.02: print(f'  back {a[2:]} -> {b[2:]} {n / d["nodes"]:.3f}')
json.dump(best, open(sys.argv[2], 'w'), indent=0)
