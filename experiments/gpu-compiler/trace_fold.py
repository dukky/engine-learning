#!/usr/bin/env python3
"""trace_fold.py TRACE FOLDS OUT: a recorded search (check --trace) as it runs when steps are folded into others (rulec.py --folds): such a step is no longer one of its own."""
import json, sys
head, body = open(sys.argv[1], 'rb').read(3000000).split(b'\n', 1); names = head.decode().split(); f = json.load(open(sys.argv[2])); at = {n: i for i, n in enumerate(names)}
follow = {(at[a[2:]], at[b[2:]]) for a, b in f['after'] if a[2:] in at and b[2:] in at}; out, last, cut = bytearray(), -1, 0
for c in body:
    if (last, c) in follow: cut += 1; last = c; continue  # what is folded into the folded one follows as well
    out.append(c); last = c
open(sys.argv[3], 'wb').write(head + b'\n' + bytes(out)); print(f'{len(body)} steps, {cut} of them folded into the one before')
