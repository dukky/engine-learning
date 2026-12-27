#!/usr/bin/env python3
"""The rules and the values of their options, taken from a checkout of the engine: sync.py ENGINE_DIR [--check]
Copies src/shared/rules.rs to rules/rustduck.rs and writes rules/options.txt from src/tunables.rs and the defaults of SearchParams in src/main.rs.
rules/card.txt names the options every game on the card may have its own value of. With --check nothing is written: exit code 1 if anything is not up to date."""
import os, re, sys
here = os.path.dirname(os.path.abspath(__file__)); engine = sys.argv[1]
read = lambda p: open(p).read()
rules = read(os.path.join(engine, 'src/shared/rules.rs'))
values = {n: v for n, v in re.findall(r'^    (\w+), "\w+", (-?\d+), -?\d+, -?\d+;', read(os.path.join(engine, 'src/tunables.rs')), re.M)}
main = read(os.path.join(engine, 'src/main.rs')); block = main[main.index('impl Default for SearchParams'):]; block = block[:block.index('\n}\n')]
values.update({n: v for n, v in re.findall(r'^            (\w+): (-?[\d_]+),', block, re.M)})
own = dict(l.split()[:2] for l in read(os.path.join(here, 'rules/card.txt')).splitlines() if l.strip() and l[0] != '#')
used = {n for n in values if re.search(rf'\b{n}\(\)|\.{n}\b', rules)} | {'rule50_div', 'threat_escape_bonus', 'capture_history_div'}  # the last three are read by rt.h
gone = set(own) - used - {'lmr_table_div', 'lmr_table_base'}
if gone: sys.exit(f'rules/card.txt names options the rules do not use: {sorted(gone)}')
text = '# Made by sync.py from the engine: every option the rules read, its value on the card, or its place in a game\'s own list and the default.\n'
text += ''.join(f'{n} {own.get(n, values[n])}{"  # " + values[n] if n in own else ""}\n' for n in sorted(used))
bad = 0
parser = os.path.join(engine, 'scripts/diag/rules_subset.py')
if os.path.exists(parser) and read(parser) != read(os.path.join(here, 'rules_subset.py')): bad = 1; print('rules_subset.py is not the one in the engine: copy the newer one to the other place')
for name, new in (('rules/rustduck.rs', rules), ('rules/options.txt', text)):
    p = os.path.join(here, name); same = os.path.exists(p) and read(p) == new
    if '--check' in sys.argv: bad += not same; print(f'{name}: {"up to date" if same else "NOT the engine\'s"}')
    elif not same: open(p, 'w').write(new); print(name, 'written')
# the defaults of the card's list (rd_lane.h) against the engine's
lane = read(os.path.join(here, '../gpu-search/port/rd_lane.h'))
places = re.search(r'enum \{ (TP_ASP[^}]*), TP_COUNT \}', lane)[1].split(', '); there = re.search(r'#define TP_VALUES \{([^}]*)\}', lane)[1].split(', ')
for n, tp in own.items():
    if there[places.index(tp)] != values[n]: bad += 1; print(f'{tp} is {there[places.index(tp)]} in rd_lane.h, {n} is {values[n]} in the engine')
sys.exit(bad != 0)
