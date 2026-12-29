#!/usr/bin/env python3
"""netcount.py LINES SOURCE: instructions of each section of evaluate_warp (between its W_SUB marks) in the compiled kernel, by kind.
LINES: nvcc -cubin -lineinfo ... ; nvdisasm -gi X.cubin"""
import collections, re, sys
src = open(sys.argv[2]).read().split('\n'); tag = sys.argv[2].split('/')[-1]; at = {}; cur = None
for i, l in reversed(list(enumerate(src, 1))):
    m = re.match(r'\s*W_SUB\((\d+)\)', l)
    if m: cur = int(m[1])
    if 'inline int evaluate_warp(' in l: at[i] = cur; break
    at[i] = cur
n = collections.defaultdict(collections.Counter); pend = []; fresh = True; fn = ''
for l in open(sys.argv[1]):
    if l.startswith('.text.') or '.section' in l and '.text' in l: fn = l
    if '//## File' in l:
        if not fresh: pend = []; fresh = True
        pend += re.findall(r'File "([^"]*)", line (\d+)', l); pend += [('in', x) for x in []]; continue
    m = re.match(r'\s+/\*[0-9a-f]+\*/\s+(?:\{\s*)?(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)', l)
    if not m or 'warp_k' not in fn: continue
    fresh = False
    where = [at[int(k)] for f, k in pend if f.endswith(tag) and int(k) in at]
    if where: n[where[-1]][m[1]] += 1; n[where[-1]]['all'] += 1
for k in n: print(k, n[k]['all'], ' '.join(f'{a}:{b}' for a, b in n[k].most_common(26) if a != 'all'))
if len(sys.argv) > 3:  # and of each line of the source
    c = collections.Counter(); pend = []; fresh = True; fn = ''
    for l in open(sys.argv[1]):
        if l.startswith('.text.') or '.section' in l and '.text' in l: fn = l
        if '//## File' in l:
            if not fresh: pend = []; fresh = True
            pend += re.findall(r'File "([^"]*)", line (\d+)', l); continue
        m = re.match(r'\s+/\*[0-9a-f]+\*/\s+(?:\{\s*)?(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)', l)
        if not m or 'warp_k' not in fn: continue
        fresh = False
        mine = [int(k) for f, k in pend if f.endswith(tag)]
        if mine: c[mine[0]] += 1
    for k in sorted(c): print(f'{c[k]:4} {k:4} {src[k - 1].strip()[:150]}')
