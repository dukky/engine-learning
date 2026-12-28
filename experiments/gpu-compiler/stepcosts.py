#!/usr/bin/env python3
"""A guess at what each step costs, for order2: pieces of the rules by the length of their code, shared steps by what they wait for. stepcosts.py STAGED.h [SCALE] > costs.txt"""
import re, sys
t = open(sys.argv[1]).read(); t = t[t.index('#ifdef GEN_STEPS'):]; k = float(sys.argv[2]) if len(sys.argv) > 2 else 1
ops = {'op_enter': 700, 'op_probe': 2600, 'op_static_eval': 500, 'op_pick': 1300, 'op_make': 1500, 'op_see_ge': 1600, 'RET': 1300}
for b in re.split(r'(?=if \(W_AT\()', t)[1:]:
    n = re.match(r'if \(W_AT\(S_(\w+)', b)[1]
    print(n, int(ops[n] * k) if n in ops else 60 + len(b.split('GEN_MEET')[0]) // 6)
