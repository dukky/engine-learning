#!/usr/bin/env python3
"""moves_order.py WALKERS.json STAGED.h WENT.json OUT.json: puts the makers' of moves steps behind the walkers' order: the shared steps as they are listed here, each piece of the rules behind the
shared step most of its games come from. (order2 needs hours for so few steps that take so long, and gave nothing better.)"""
import json, re, sys
walk, went = json.load(open(sys.argv[1])), json.load(open(sys.argv[3]))['went']; t = open(sys.argv[2]).read()
names = re.search(r'GEN_NAMES \{([^}]*)\}', t)[1].replace('"', '').replace(' ', '').split(','); parts = re.search(r'GEN_PARTS \{([^}]*)\}', t)[1].replace(' ', '').split(',')
mine = ['S_' + n for n, p in zip(names, parts) if p == 'W_MOVES']; ops = ['S_op_' + x for x in ('gives_check', 'retain', 'any_special', 'score', 'gen', 'two_knights', 'order_root')]
out = [x for x in ops if x in mine] + [x for x in mine if x.startswith('S_op_') and x not in ops]
for x in (x for x in mine if x not in out):
    came = {}
    for a, b, n in went:
        if b == x and a in out: came[a] = came.get(a, 0) + n
    out.insert(out.index(max(came, key=came.get)) + 1 if came else len(out), x)
json.dump([x for x in walk if x not in mine] + out, open(sys.argv[4], 'w')); print('moves:', ' '.join(out))
