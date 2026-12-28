#!/usr/bin/env python3
"""rulec: from search rules written once, as ordinary recursive functions in a subset of Rust, to
  OUT/rules_cpu.h  the same search as recursive C++ (the reference on a CPU), and
  OUT/rules_sm.h   the same search as a state machine without recursion that can stop at every net evaluation, for a graphics card.
usage: rulec.py RULES.rs OUT [--order FILE] [--dup N] [--report]      Only Python's standard library.
staged form: --staged --went COUNTS --order2 ORDER [--dear X] [--fold X] [--land X] [--folds OUT]"""
import copy, json, os, re, sys
from rules_subset import N, Parser, walk, parts

# ---------------------------------------------------------------- what the runtime offers
class Sig:
    """One thing the runtime offers."""
    def __init__(s, **a): s.__dict__.update(a)
class Runtime:
    def __init__(s, path, staged=False):
        s.types, s.ops, s.enums = {}, {}, {}
        for line in open(path):
            w = line.split('#')[0].split()
            if not w: continue
            if w[0] == 'type': s.types[w[1]] = (int(w[2]), w[3]); continue
            if w[0] == 'enum': s.enums.update({f'{w[1]}::{a}': b for a, b in (x.split('=') for x in w[2:])}); s.types[w[1]] = (1, 'u8'); continue
            m = re.match(r'(\w+) (\w+)\(([^)]*)\)(?: -> (\w+))?(.*)', ' '.join(w))
            o = Sig(kind=m.group(1), name=m.group(2), args=[a.strip() for a in m.group(3).split(',') if a.strip()], ret=m.group(4), state=m.group(2), gate=None, stops=None, **{'as': None, 'staged': None, 'part': 'walk', 'each': None, 'with': ''})
            for x in m.group(5).split(): setattr(o, *x.split('='))
            if staged and o.staged: o.kind = o.staged
            o.extra = [x for x in getattr(o, 'with').split(',') if x]
            o.full, o.given = o.args, o.ret  # as written; below without what takes no room
            none = lambda ty: s.types.get(ty.lstrip('&'), (1, ''))[0] == 0
            o.keep = [not none(x) for x in o.args]; o.args = [x for x in o.args if not none(x)]; o.ret = None if o.ret and none(o.ret) else o.ret
            s.ops[o.name] = o

class Program:
    """The rules, with what the card leaves out left out: OPTIONS gives each option its value or, if every game may have its own, a place in the game's list."""
    def __init__(s, text, rt, options):
        s.rt, s.options = rt, options; q = Parser(text); fns = q.file(); s.consts = q.consts
        s.fns = {f.name: f for f in fns}; s.records(q.structs)
        for f in s.fns.values(): s.names(f)
        for f in s.fns.values(): f.body = s.split(f.body)
        s.uses = set()  # functions of numbers that read a game's own options
        change = True
        while change:
            n = len(s.uses)
            s.uses |= {f.name for f in s.fns.values() if not f.search and any(e.k == 'opt' or e.k == 'call' and e.name[2:] in s.uses for x in f.body for e in walk(x))}
            change = len(s.uses) > n
        for f in s.fns.values(): f.body = s.tidy(f.body)
    def records(s, structs):
        """A record handed to a function of numbers becomes its fields, one after the other."""
        for f in s.fns.values():
            mine = {p: structs[ty] for p, ty in f.given if ty in structs}
            f.given = [z for p, ty in f.given for z in ([(f'{p}_{a}', t) for a, t in structs[ty]] if ty in structs else [(p, ty)])]
            f.params = [(p, ty) for p, ty in f.given if ty not in ('Searcher', 'SearchParams')]
            for x in f.body:
                for y in walk(x):
                    if y.k == 'field' and y.on.k == 'name' and y.on.v in mine: y.__dict__ = N('name', v=f'{y.on.v}_{y.name}').__dict__
                    if y.k == 'call' and any(a.k == 'record' for a in y.args): y.args = [z for a in y.args for z in (a.given if a.k == 'record' else [a])]
    def split(s, ss):
        """`return f(search(..), flag)` where f gives its first value back unless the flag is set: a call in the last position then, and only else one that comes back."""
        out = []
        for x in ss:
            for a in ('a', 'b', 'body'):
                if isinstance(getattr(x, a, None), list): setattr(x, a, s.split(getattr(x, a)))
            e = getattr(x, 'e', None)
            if x.k == 'return' and e.k == 'call' and e.name[2:] in s.fns and len(e.args) == 2 and e.args[0].k == 'rec' and e.args[1].k == 'var':
                f = s.fns[e.name[2:]]; (v, _), (flag, _) = f.params
                off = flat([fold(put_in(copy.deepcopy(y), {flag: N('bool', v=False)})) for y in f.body])
                if len(off) == 1 and off[0].k == 'return' and off[0].e.k == 'var' and off[0].e.v == v:
                    out.append(N('if', c=copy.deepcopy(e.args[1]), a=[copy.deepcopy(x)], b=[], line=x.line)); x.e = e.args[0]
            out.append(x)
        return out
    def option(s, name, line=0):
        if name not in s.options: sys.exit(f'the option {name} is unknown')
        v = s.options[name]
        return N('opt', v=v) if v.startswith('TP_') else N('num', v=v) if not v.startswith('-') else N('un', op='-', a=N('num', v=v[1:]))
    def tidy(s, body, never=()):
        """Numbers worked out, dead branches and variables with one known value gone. never: more questions whose answer is no."""
        while True:
            before = repr(body); body = flat([fold(x, never) for x in body])
            known = {}; sets = {}
            for x in body:
                for y in walk(x):
                    if y.k == 'assign' and y.to.k == 'var': sets[y.to.v] = sets.get(y.to.v, 0) + 1
                    if y.k == 'let' and y.e and all(z.k in ('num', 'bool', 'opt', 'un', 'bin') for z in walk(y.e)): known[y.name] = y.e
                    if y.k == 'for': known.pop(y.name, None)
            known = {v: e for v, e in known.items() if v not in sets}
            body = [put_in(x, known) for x in body]
            read = {y.v for x in body for y in walk(x) if y.k == 'var'}
            body = drop(body, read)
            if repr(body) == before: return body
    def inline(s, name):
        """A function of the search that is called from one place only, as `x = f(..)`, with its one return at its end: into that place."""
        f = s.fns[name]; f.body = s.tidy(f.body, ('stopped',))
        if sum(y.k == 'return' for x in f.body for y in walk(x)) != 1 or f.body[-1].k != 'return': sys.exit(f'{name} returns from more than its end')
        ren = {v: v if v == 'ply' else f'{v}_{name[0]}' for v in f.types}
        for x in f.body:
            for y in walk(x):
                if y.k == 'var': y.v = ren[y.v]
                elif y.k in ('let', 'for'): y.name = ren[y.name]
        changed = {y.to.v for x in f.body for y in walk(x) if y.k == 'assign' and y.to.k == 'var'}
        for g in s.fns.values():
            def into(ss):
                out = []
                for x in ss:
                    for a in ('a', 'b', 'body'):
                        if isinstance(getattr(x, a, None), list): setattr(x, a, into(getattr(x, a)))
                    if x.k in ('let', 'assign') and x.e and x.e.k == 'rec' and x.e.name == name:
                        given = [(p, ty, a) for (p, ty), a in zip(f.params, x.e.args) if p != 'ply']
                        plain = {ren[p]: a for p, ty, a in given if a.k == 'var' and ren[p] not in changed}  # one variable, not two
                        inner = [put_in(y, plain) for y in f.body]
                        out += [N('let', name=ren[p], type=ty, e=a, line=x.line) for p, ty, a in given if ren[p] not in plain]
                        out += inner[:-1]; x.e = inner[-1].e; g.types.update({ren[v]: ty for v, ty in f.types.items() if v != 'ply'})
                    out.append(x)
                return out
            if g is not f and g.search: g.body = into(g.body)
        del s.fns[name]
    def names(s, f):
        """Gives each variable a name of its own, finds out what each `s.x()` and `f()` is, and every variable's type."""
        f.types = {}; count = {}
        def new(n, ty):
            count[n] = count.get(n, 0) + 1
            u = n if count[n] == 1 else f'{n}_{count[n]}'
            f.types[u] = ty; return u
        given = {p for p, ty in f.given if ty == 'SearchParams'}
        def ex(e, env):
            if e.k == 'name' and e.v in env: e.v = env[e.v]; e.k = 'var'
            elif e.k == 'name' and '::' in e.v: e.v = s.rt.enums.get(e.v) or sys.exit(f'ops.txt has no {e.v}')
            elif e.k == 'name' and e.v in s.consts: c = copy.deepcopy(s.consts[e.v]); e.__dict__ = c.__dict__; ex(e, env); return
            elif e.k == 'field' and (e.on.k == 'name' and e.on.v in given or e.on.k == 'method' and e.on.name == 'params'): e.__dict__ = s.option(e.name).__dict__; return
            elif e.k == 'method' and e.on.k == 'name' and e.on.v == 's' and f.search:
                o = s.rt.ops.get(e.name) or sys.exit(f'the runtime has no {e.name}')
                if len(o.full) - len(o.extra) != len(e.args): sys.exit(f'{e.name} takes {len(o.full) - len(o.extra)} values')
                e.args += [N('name', v=x) if x in env else N('num', v='0') for x in o.extra]  # what only the card wants to know, by its name in the rules
                e.args = [a for a, k in zip(e.args, o.keep) if k]
                e.k = 'op'; e.o = o; e.on = None
            elif e.k == 'call' and e.name in s.fns:
                g = s.fns[e.name]
                if g.search: e.k = 'rec'; e.args = e.args[1:]; e.open = env.get(' picker', False)
                else: e.args = [a for a, (_, ty) in zip(e.args, g.given) if ty != 'SearchParams']; e.name = 'r_' + e.name; e.ret = g.ret  # a name of its own beside the runtime's
            elif e.k == 'call' and e.name in s.rt.types and len(e.args) == 1: ex(e.args[0], env); e.__dict__ = e.args[0].__dict__; return  # Depth(1)
            elif e.k == 'call' and not e.args: e.__dict__ = s.option(e.name).__dict__; return
            for y in parts(e): ex(y, env)
        def body(ss, env):
            env = dict(env)
            # a variable without room: only what is done for it stays
            void = {x.name for x in ss if x.k == 'let' and s.rt.types.get(x.type, (1, ''))[0] == 0} | env.get(' void', set()); env[' void'] = void
            for i, x in enumerate(ss):
                if x.k == 'let' and x.name in void or x.k == 'assign' and x.to.k == 'name' and x.to.v in void: ss[i] = N('do', e=x.e or N('num', v='0'), line=x.line)
            for x in ss:
                if x.k == 'let':
                    if x.e: ex(x.e, env)
                    if x.type == 'Picker': env[' picker'] = x.name if x.name not in count else f'{x.name}_{count[x.name] + 1}'
                    env[x.name] = x.name = new(x.name, x.type or (s.type_of(x.e, f) if x.e else sys.exit(f'line {x.line}: which type has {x.name}?')))
                elif x.k == 'for': ex(x.a, env); ex(x.b, env); u = new(x.name, 'i32'); e2 = dict(env); e2[x.name] = u; x.name = u; body(x.body, e2)
                elif x.k == 'if': ex(x.c, env); body(x.a, env); body(x.b, env)
                elif x.k == 'loop': body(x.body, env)
                elif x.k == 'assign': ex(x.to, env); ex(x.e, env)
                elif x.k in ('return', 'do'): ex(x.e, env)
        env = {}
        for p, ty in f.params: env[p] = new(p, ty)
        body(f.body, env)
    def type_of(s, e, f):
        if e.k == 'var': return f.types[e.v]
        if e.k == 'op': return e.o.ret
        if e.k == 'rec': return s.fns[e.name].ret
        if e.k == 'bool' or (e.k == 'bin' and e.op in ('==', '!=', '<', '>', '<=', '>=', '&&', '||')) or (e.k == 'un' and e.op == '!'): return 'bool'
        if e.k == 'method': return 'bool'
        if e.k == 'field': return 'Count'
        if e.k == 'cond': return s.type_of(e.a, f)
        if e.k == 'un': return 'i32' if s.type_of(e.a, f) != 'Score' else 'Score'
        if e.k == 'call' and (e.name in ('tt_was_pv', 'is_queening') or getattr(e, 'ret', '') == 'bool'): return 'bool'
        return 'i32'

# ---------------------------------------------------------------- writing C++
GIVEN = [set(), 'X.par']  # functions that read a game's own options, and where these stand
def cxx(e, var, op=None, rec=None):
    r = lambda x: cxx(x, var, op, rec)
    if e.k == 'opt': return f'PAR_({GIVEN[1]}, {e.v})'
    if e.k == 'num': return e.v
    if e.k == 'bool': return 'true' if e.v else 'false'
    if e.k == 'name': return e.v
    if e.k == 'var': return var(e.v)
    if e.k == 'text': return e.v
    if e.k == 'un': return f'{e.op}{r(e.a)}' if e.a.k in ('var', 'num', 'name', 'op', 'call', 'method') else f'{e.op}({strip(r(e.a))})'
    if e.k == 'bin': return f'({r(e.a)} {e.op} {r(e.b)})'
    if e.k == 'cast': return f'({"int" if e.type == "i32" else e.type})({strip(r(e.a))})'
    if e.k == 'cond': return f'({strip(r(e.c))} ? {r(e.a)} : {r(e.b)})'
    if e.k == 'call': return f'{e.name}({", ".join([GIVEN[1]] * (e.name[2:] in GIVEN[0]) + [strip(r(a)) for a in e.args])})'
    if e.k == 'method': return f'{r(e.on)}.{e.name}({", ".join(strip(r(a)) for a in e.args)})'
    if e.k == 'field': return f'{r(e.on)}.{e.name}'
    if e.k == 'op': return op(e, [strip(r(a)) for a in e.args])
    if e.k == 'rec': return rec(e, [strip(r(a)) for a in e.args])
    raise Exception(e)
def strip(t):
    if not (t.startswith('(') and t.endswith(')')): return t
    d = 0
    for i, c in enumerate(t):
        d += (c == '(') - (c == ')')
        if d == 0 and i < len(t) - 1: return t
    return t[1:-1]
EACH = [False]  # the staged form shares the work of a `for` out to the threads of a game
def each_of(x):
    """`for i in a..b { s.OP(..) }` whose OP can be done by a thread each."""
    b = x.body[0] if len(x.body) == 1 else None
    return b.e if EACH[0] and b and b.k == 'do' and b.e.k == 'op' and b.e.o.each else None
WIDE = lambda ty: {'Entry': 'u64', 'Board': 'u64', 'u64': 'u64', 'bool': 'bool', 'Picker': 'Picker', 'Move': 'u32'}.get(ty, 'int')

def write(ss, ind, var, op, rec, types, ret=None, declare=True):
    """Statements that never stop, as they are."""
    out = []; pad = '    ' * ind
    e_ = lambda e: strip(cxx(e, var, op, rec))
    for x in ss:
        if x.k == 'let':
            d = WIDE(types[x.name]) + ' ' if declare else ''
            if x.e: out.append(f'{pad}{d}{var(x.name)} = {e_(x.e)};')
            elif declare: out.append(f'{pad}{d}{var(x.name)};')
        elif x.k == 'assign': out.append(f'{pad}{e_(x.to)} {x.op} {e_(x.e)};')
        elif x.k == 'do':
            t = e_(x.e)
            if t: out.append(f'{pad}{t};')
        elif x.k == 'return': out.append(pad + (ret(x) if ret else f'return {e_(x.e)};'))
        elif x.k in ('break', 'continue'): out.append(f'{pad}{x.k};')
        elif x.k == 'loop': out.append(f'{pad}for (;;) {{'); out += write(x.body, ind + 1, var, op, rec, types, ret, declare); out.append(pad + '}')
        elif x.k == 'for':
            one = each_of(x)
            if one:
                i = var(x.name); n = e_(x.b); text = strip(cxx(one, var, lambda e, a: f'X.{e.o.name}_each(on_, imin(n_ - r_, N), {", ".join(a)})' if e is one else f'(on_ ? {op(e, a)} : 0)', rec))
                out.append(f'{pad}for (int r_ = 0, n_ = {n}; r_ < n_; r_ += N) {{ const int {i} = r_ + (int)lane; const bool on_ = {i} < n_; {text}; }}'); continue
            i = var(x.name); out.append(f'{pad}for (int {i} = {e_(x.a)}, {i}_end = {e_(x.b)}; {i} < {i}_end; {i}++) {{')
            out += write(x.body, ind + 1, var, op, rec, types, ret, declare); out.append(pad + '}')
        elif x.k == 'if':
            a, b, c = x.a, x.b, e_(x.c)
            if not a: a, b, c = b, [], f'!({c})'
            out.append(f'{pad}if ({c}) {{'); out += write(a, ind + 1, var, op, rec, types, ret, declare)
            if b: out.append(pad + '} else {'); out += write(b, ind + 1, var, op, rec, types, ret, declare)
            out.append(pad + '}')
    return out

def helpers(prog):
    out = []; GIVEN[0] = prog.uses; GIVEN[1] = 'par'
    done = []
    def first(f):  # what it calls stands before it
        if f in done: return
        for x in f.body:
            for e in walk(x):
                if e.k == 'call' and e.name[2:] in prog.fns and e.name.startswith('r_'): first(prog.fns[e.name[2:]])
        done.append(f)
    for f in prog.fns.values():
        if not f.search: first(f)
    for f in done:
        ps = ', '.join(['const Params* par'] * (f.name in prog.uses) + [f'{WIDE(t)} {p}' for p, t in f.params])
        out.append(f'INL {"bool" if f.ret == "bool" else "int"} r_{f.name}({ps}) {{')
        out += write(f.body, 1, lambda v: v, None, None, f.types); out.append('}')
    GIVEN[1] = 'X.par'
    return out

def cpu(prog):
    """The recursive form."""
    GIVEN[0] = prog.uses; out = ['// Made by rulec.py: the recursive form.', '#pragma once', 'namespace rg { namespace rules_cpu {']
    out += ['template <class G> struct Recursive {', '    Rt<G>& X;']
    op = lambda e, a: '' if e.o.kind == 'never' and e.o.name != 'stopped' else f'X.{e.o.name}({", ".join(a)})' if e.o.name != 'stopped' else 'X.stop'
    for f in prog.fns.values():
        if not f.search: continue
        def rec(e, a):
            ply = strip(cxx(e.args[0], lambda v: v))
            return f'{e.name}_from<{1 if e.open else 0}, {1 if ply == "ply" else 0}>(ply, {"&pk" if e.open else "nullptr"}, {", ".join(a)})'
        def rec_(e, a): return rec(e, a).replace('&pk', '&' + e.open) if e.open else rec(e, a)
        ps = ', '.join(f'{WIDE(t)} {p}' for p, t in f.params); us = ', '.join(p for p, _ in f.params)
        out.append(f'    int {f.name}({ps}) {{')
        out.append('        X.ply = (u8)ply;')
        def ret(x):
            if x.e.k == 'rec': return f'return {x.e.name}({", ".join(strip(cxx(a, lambda v: v)) for a in x.e.args)});'
            return f'return {strip(cxx(x.e, lambda v: v, op, rec_))};'
        out += write(f.body, 2, lambda v: v, op, rec_, f.types, ret); out.append('    }')
        out.append(f'    template <int OPEN, int SAME> int {f.name}_from(int from, const Picker* pk, {ps}) {{')
        out.append('        const short base = X.base, tbase = X.tbase;')
        out.append('        if (OPEN) X.open_lists(*pk);')
        out.append(f'        X.fp++; const int v = {f.name}({us}); X.fp--;')
        out.append('        X.base = base; X.tbase = tbase; X.ply = (u8)from; X.cur = X.L->P[from];')
        out.append('        return v;'); out.append('    }')
    out += ['};', '}}  // namespace rg::rules_cpu']
    return '\n'.join(out) + '\n'

# ---------------------------------------------------------------- the state machine
class Block:
    def __init__(s, i): s.i = i; s.stmts = []; s.term = None  # term: ('jump', b) ('if', e, b, b) ('op', e, to, neg, b) ('rec', e, to, neg, b) ('tail', e) ('return', e)
    def next(s):
        t = s.term
        return [t[1]] if t[0] == 'jump' else [t[2], t[3]] if t[0] == 'if' else [t[4]] if t[0] in ('op', 'rec') else []

def value(e):
    return int(e.v, 0) if e.k == 'num' else -int(e.a.v, 0) if e.k == 'un' and e.op == '-' and e.a.k == 'num' else None
def number(v): return N('num', v=str(v)) if v >= 0 else N('un', op='-', a=N('num', v=str(-v)))
def fold(e, never=()):
    """Works out what is known: numbers, what is never so on the card, and what follows from them."""
    for a, b in list(e.__dict__.items()):
        if isinstance(b, N): setattr(e, a, fold(b, never))
        elif isinstance(b, list): setattr(e, a, [fold(y, never) if isinstance(y, N) else y for y in b])
    if e.k == 'op' and e.o.kind == 'never' and e.o.ret and (e.o.name != 'stopped' or 'stopped' in never): return N('bool', v=False)
    if e.k == 'un' and e.op == '!' and e.a.k == 'bool': return N('bool', v=not e.a.v)
    if e.k == 'cond' and e.c.k == 'bool': return e.a if e.c.v else e.b
    if e.k == 'bin' and e.op in ('&&', '||'):
        for x, y in ((e.a, e.b), (e.b, e.a)):
            if x.k == 'bool': return y if x.v == (e.op == '&&') else x
    elif e.k == 'bin':
        a, b = value(e.a), value(e.b); o = e.op
        if a is not None and b is not None:
            if o == '/': q = abs(a) // abs(b); return number(q if (a < 0) == (b < 0) else -q)  # towards 0, as Rust and C do
            if o in ('+', '-', '*', '|', '&', '^', '<<', '>>'): return number(eval(f'({a}) {o} ({b})'))
            if o in ('==', '!=', '<', '>', '<=', '>='): return N('bool', v=eval(f'({a}) {o} ({b})'))
        pure = lambda x: all(y.k != 'op' or y.o.kind == 'now' for y in walk(x))
        if o in ('+', '-', '|') and b == 0 or o in ('*', '/') and b == 1: return e.a
        if o in ('+', '|') and a == 0 or o == '*' and a == 1: return e.b
        if o == '*' and (a == 0 and pure(e.b) or b == 0 and pure(e.a)) or o == '/' and a == 0: return number(0)
        if o == '/' and b and e.a.k == 'bin' and e.a.op == '*' and value(e.a.b) == b: return e.a.a  # x * 100 / 100
    return e
def flat(ss):
    """`if` with a known answer: only what is done; nothing after a return."""
    out = []
    for x in ss:
        for a in ('a', 'b', 'body'):
            if isinstance(getattr(x, a, None), list): setattr(x, a, flat(getattr(x, a)))
        if x.k == 'if' and x.c.k == 'bool': out += x.a if x.c.v else x.b
        elif x.k == 'if' and not x.a and not x.b and all(y.k not in ('op', 'rec') for y in walk(x.c)): pass
        else: out.append(x)
        if out and out[-1].k in ('return', 'break', 'continue'): break
    return out
def put_in(e, known):
    if e.k == 'var' and e.v in known: return copy.deepcopy(known[e.v])
    for a, b in list(e.__dict__.items()):
        if a == 'to' and b.k == 'var': continue
        if isinstance(b, N): setattr(e, a, put_in(b, known))
        elif isinstance(b, list): setattr(e, a, [put_in(y, known) if isinstance(y, N) else y for y in b])
    return e
def drop(ss, read):
    """Variables nobody reads."""
    out = []
    for x in ss:
        for a in ('a', 'b', 'body'):
            if isinstance(getattr(x, a, None), list): setattr(x, a, drop(getattr(x, a), read))
        name = x.name if x.k == 'let' else x.to.v if x.k == 'assign' and x.to.k == 'var' else None
        if name and name not in read and (not x.e or all(y.k not in ('op', 'rec') or y.k == 'op' and y.o.kind == 'now' for y in walk(x.e))): continue
        out.append(x)
    return out

class Lower:
    """One function as blocks without structure, each ending where a game may have to wait or the way parts."""
    def __init__(s, prog, f):
        s.p, s.f, s.blocks, s.temps = prog, f, [], 0
        s.at = s.new(); s.entry = s.at; s.loops = []
        s.run(f.body)
        if s.at: s.at.term = ('return', N('num', v='0'))
        s.clean()
    def new(s): b = Block(len(s.blocks)); s.blocks.append(b); return b
    def end(s, *t):
        if s.at: s.at.term = t
        s.at = None
    def cuts(s, x): return any(y.k == 'rec' or (y.k == 'op' and y.o.kind in ('meet', 'wide', 'wait')) for y in walk(x))
    def leaves(s, x, inner=False):
        if x.k == 'return' or (x.k in ('break', 'continue') and not inner): return True
        if x.k == 'if': return any(s.leaves(y, inner) for y in x.a + x.b)
        if x.k in ('loop', 'for'): return any(s.leaves(y, True) for y in x.body)
        return False
    def temp(s, ty): s.temps += 1; n = f't{s.temps}_'; s.f.types[n] = ty; return n
    def hoist(s, e):
        """Takes what may stop out of an expression, in order; what is left is computed on the spot."""
        if not s.cuts(e): return e
        if e.k in ('op', 'rec'): t = s.temp(s.p.type_of(e, s.f)); s.stop(e, t, False); return N('var', v=t)
        if e.k in ('cond',) or (e.k == 'bin' and e.op in ('&&', '||') and s.cuts(e.b)):
            t = s.temp(s.p.type_of(e, s.f)); s.choose(e, t); return N('var', v=t)
        for a, b in list(e.__dict__.items()):
            if isinstance(b, N): setattr(e, a, s.hoist(b))
            elif isinstance(b, list): setattr(e, a, [s.hoist(y) for y in b])
        return e
    def choose(s, e, to):
        a, b, j = s.new(), s.new(), s.new()
        s.cond(e.c if e.k == 'cond' else e, a, b)
        for blk, v in ((a, e.a if e.k == 'cond' else N('bool', v=True)), (b, e.b if e.k == 'cond' else N('bool', v=False))):
            s.at = blk; s.put(to, v); s.end('jump', j)
        s.at = j
    def stop(s, e, to, neg):
        e.args = [s.hoist(a) for a in e.args]; b = s.new()
        s.end('op' if e.k == 'op' else 'rec', e, to, neg, b); s.at = b
    def put(s, to, e, line=0):  # to = e
        if e.k in ('op', 'rec') and s.cuts(e): return s.stop(e, to, False)
        if e.k == 'un' and e.op == '-' and e.a.k in ('op', 'rec') and s.cuts(e.a): return s.stop(e.a, to, True)
        if e.k == 'cond' and s.cuts(e): return s.choose(e, to)
        e = s.hoist(e); s.at.stmts.append(N('assign', to=N('var', v=to), op='=', e=e, line=line))
    def cond(s, e, a, b):
        if e.k == 'bool': return s.end('jump', a if e.v else b)
        if s.cuts(e):
            if e.k == 'un' and e.op == '!': return s.cond(e.a, b, a)
            if e.k == 'bin' and e.op in ('&&', '||'):
                m = s.new(); s.cond(e.a, *((m, b) if e.op == '&&' else (a, m))); s.at = m; return s.cond(e.b, a, b)
            e = s.hoist(e)
        s.end('if', e, a, b)
    def run(s, ss):
        for x in ss:
            if not s.at: return
            s.one(x)
    def one(s, x):
        if x.k == 'let' and not x.e: return
        if x.k in ('let', 'assign') and s.cuts(x):
            if x.k == 'assign' and (x.op != '=' or x.to.k != 'var'): sys.exit(f'line {x.line}: only plain = with a call')
            return s.put(x.name if x.k == 'let' else x.to.v, x.e, x.line)
        if x.k == 'let': s.at.stmts.append(N('assign', to=N('var', v=x.name), op='=', e=x.e, line=x.line)); return
        if x.k == 'if' and x.c.k == 'bool': return s.run(x.a if x.c.v else x.b)
        if x.k == 'do' and x.e.k == 'op' and x.e.o.kind == 'never': return
        if x.k == 'do' and s.cuts(x):
            if x.e.k not in ('op', 'rec'): sys.exit(f'line {x.line}: a bare call only')
            return s.stop(x.e, None, False)
        if x.k == 'return':
            if x.e.k == 'rec': x.e.args = [s.hoist(a) for a in x.e.args]; return s.end('tail', x.e)
            if x.e.k == 'cond' and s.cuts(x.e):
                a, b = s.new(), s.new(); s.cond(x.e.c, a, b)
                s.at = a; s.one(N('return', e=x.e.a, line=x.line)); s.at = b; s.one(N('return', e=x.e.b, line=x.line)); return
            return s.end('return', s.hoist(x.e))
        if x.k == 'break': return s.end('jump', s.loops[-1][1])
        if x.k == 'continue': return s.end('jump', s.loops[-1][0])
        if not s.cuts(x) and not s.leaves(x): s.at.stmts.append(x); return
        if x.k == 'if':
            a, b, j = s.new(), s.new(), s.new(); s.cond(x.c, a, b)
            s.at = a; s.run(x.a); s.end('jump', j); s.at = b; s.run(x.b); s.end('jump', j); s.at = j; return
        if x.k == 'loop':
            h, j = s.new(), s.new(); s.end('jump', h); s.loops.append((h, j)); s.at = h; s.run(x.body); s.end('jump', h); s.loops.pop(); s.at = j; return
        sys.exit(f'line {x.line}: a `for` whose body calls the search is not allowed: write `loop`')
    def clean(s):
        """Empty blocks and chains of blocks go."""
        def last(b):
            seen = set()
            while b.term and b.term[0] == 'jump' and not b.stmts and b.i not in seen: seen.add(b.i); b = b.term[1]
            return b
        change = True
        while change:
            change = False
            live, todo = {s.entry.i: s.entry}, [s.entry]
            while todo:
                b = todo.pop(); t = b.term
                if t is None: b.term = t = ('return', N('num', v='0'))
                if t[0] == 'jump': b.term = ('jump', last(t[1]))
                elif t[0] == 'if': b.term = ('if', t[1], last(t[2]), last(t[3]))
                elif t[0] in ('op', 'rec') and not t[2]: b.term = t[:4] + (last(t[4]),)
                for n in b.next():
                    if n.i not in live: live[n.i] = n; todo.append(n)
            s.blocks = [live[i] for i in sorted(live)]
            before = {b.i: [] for b in s.blocks}
            for b in s.blocks:
                for n in b.next(): before[n.i].append(b)
            for b in s.blocks:
                if b.term[0] == 'jump' and len(before[b.term[1].i]) == 1 and b.term[1] is not s.entry and b.term[1] is not b:
                    n = b.term[1]; b.stmts += n.stmts; b.term = n.term; change = True; break

def reads(x, out=None):
    out = set() if out is None else out
    if x.k == 'assign':
        if x.to.k != 'var': reads(x.to, out)
        elif x.op != '=': out.add(x.to.v)
        reads(x.e, out)
    elif x.k == 'var': out.add(x.v)
    else:
        for y in parts(x): reads(y, out)
        out -= {y.name for y in walk(x) if y.k in ('let', 'for')}  # variables that live and die inside
    return out
def writes(x):
    return {y.to.v for y in walk(x) if y.k == 'assign' and y.to.k == 'var'} | {y.name for y in walk(x) if y.k == 'let'}
def size(x): return sum(1 for _ in walk(x))

class Machine:
    END = 'stop'  # what the root sets when a search is over
    def __init__(s, prog, order, dup, group=5):
        s.p, s.dup, s.group = prog, dup, group
        s.fns = {f.name: f for f in prog.fns.values() if f.search}
        s.low = {}
        for f in s.fns.values(): f.body = prog.tidy(f.body, ('stopped',)); s.low[f.name] = Lower(prog, f)
        s.heads(); s.liveness(); s.sites(); s.slots(); s.arrange(order)
    # --- which blocks become states
    def heads(s):
        s.head, s.name, s.cost = {}, {}, {}
        for fn, L in s.low.items():
            heads = {L.entry.i} | {b.term[4].i for b in L.blocks if b.term[0] in ('op', 'rec')}
            by = {b.i: b for b in L.blocks}
            cost = {b.i: sum(size(x) for x in b.stmts) + (size(b.term[1]) if b.term[0] in ('if', 'return', 'tail', 'rec', 'op') else 0) + (40 if b.term[0] in ('rec', 'tail') else 0) for b in L.blocks}
            while True:
                owner, bad = {}, None
                for h in sorted(heads):
                    todo, path = [(by[h], (h,))], None
                    seen = set()
                    while todo and bad is None:
                        b, path = todo.pop()
                        for n in b.next():
                            if n.i in heads: continue
                            if n.i in path: bad = n.i; break
                            owner.setdefault(n.i, set()).add(h)
                            if (n.i, b.i) not in seen: seen.add((n.i, b.i)); todo.append((n, path + (n.i,)))
                    if bad is not None: break
                if bad is None:
                    shared = [i for i, o in owner.items() if len(o) > 1 and cost[i] > s.dup]
                    if shared: bad = min(shared)
                if bad is None: break
                heads.add(bad)
            s.head[fn] = heads; s.cost[fn] = cost
            for h in heads: s.name[fn, h] = f'S_{fn}_{h}'
    # --- which variables are still needed where
    def liveness(s):
        s.live, s.after = {}, {}
        for fn, L in s.low.items():
            live = {b.i: set() for b in L.blocks}
            change = True
            while change:
                change = False
                for b in reversed(L.blocks):
                    v = s.back(b, live)[0]
                    if v != live[b.i]: live[b.i] = v; change = True
            s.live[fn] = live
    def back(s, b, live, clash=None):
        t = b.term; now = set().union(*[live[n.i] for n in b.next()]) if b.next() else set()
        def defined(d, now):
            if clash is not None:
                for x in d:
                    for y in now | d:
                        if x != y: clash.add(frozenset((x, y)))
        if t[0] in ('op', 'rec'):
            d = {t[2]} if t[2] else set()
            if t[0] == 'op' and t[1].o.state in ('gen',) and t[1].args and t[1].args[0].k == 'var': d.add(t[1].args[0].v)
            defined(d, now); now = now - d
            u = reads(t[1])
            if t[0] == 'op' and t[1].o.state == 'gen': u -= d
            now = now | u
        elif t[0] in ('if', 'return', 'tail'): now = now | reads(t[1])
        for x in reversed(b.stmts):
            w = writes(x); defined(w, now | (reads(x) if x.k != 'assign' else set()))
            if x.k == 'assign' and x.op == '=' and x.to.k == 'var': now = now - w
            now = now | reads(x)
        return now, None
    # --- the places that ask for each shared step
    def sites(s):
        s.ops, s.calls = {}, []
        for fn, L in s.low.items():
            for b in L.blocks:
                if b.term[0] == 'op': s.ops.setdefault(b.term[1].o.state, []).append((fn, b))
                if b.term[0] == 'rec':
                    s.calls.append((fn, b)); e = b.term[1]
                    pk = [v for v in s.live[fn][b.term[4].i] if s.fns[fn].types[v] == 'Picker']
                    e.open = pk[0] if pk else False
    # --- registers and the frame
    def slots(s):
        s.cross, clash, s.saved = {}, set(), {}
        for fn, L in s.low.items():
            by = {b.i: b for b in L.blocks}; c = set()
            given = {b.term[4].i: b.term[2] for b in L.blocks if b.term[0] in ('op', 'rec') and b.term[2]}
            for h in s.head[fn]: c |= s.live[fn][h] - {given.get(h)}  # what a stop gives is put away by the state after it
            for b in L.blocks:
                if b.term[0] == 'op' and b.term[1].o.kind != 'wait':
                    c |= reads(b.term[1])
            c |= {v for v, t in s.fns[fn].types.items() if t == 'Picker'}
            s.cross[fn] = {v for v in c if v in s.fns[fn].types}
            mine = set(); ps = [p for p, _ in s.fns[fn].params]
            for b in L.blocks: s.back(b, s.live[fn], mine)
            for a in ps:
                for b in s.live[fn][L.entry.i] | set(ps):
                    if a != b: mine.add(frozenset((a, b)))
            clash |= {frozenset((fn, v) for v in p) for p in mine}
            for fn_, b in s.calls:
                if fn_ == fn: s.saved.setdefault(fn, set()); s.saved[fn] |= s.live[fn][b.term[4].i] - {b.term[2]}
        # first the function with the most variables; a variable takes the place of its namesake, else any free one of its type
        s.slot, places = {}, {}
        order = sorted(s.cross, key=lambda fn: -len(s.cross[fn]))
        base = lambda v: re.sub(r'_\d+$', '', v)
        saved = {(fn, v) for fn in s.saved for v in s.saved[fn]}
        for fn in order:
            for v in sorted(s.cross[fn], key=lambda v: ((fn, v) not in saved, -sum(v in s.live[fn][h] for h in s.head[fn]), v)):  # the longest needed first
                ty = s.fns[fn].types[v]; free = []
                for name, (t, users) in places.items():
                    if (name == 'ply') != (v == 'ply'): continue  # kept by the runtime in every function
                    if WIDE(t) == WIDE(ty) and s.p.rt.types[t] == s.p.rt.types[ty] and not any(frozenset(((fn, v), u)) in clash for u in users if u[0] == fn): free.append(name)
                same = [n for n in free if n == base(v)]
                keep = [n for n in free if any(u in saved for u in places[n][1]) == ((fn, v) in saved)]
                if same: name = same[0]
                elif keep and (fn, v) not in saved: name = keep[0]
                elif keep and any(u[0] != fn for u in places[keep[0]][1]) : name = keep[0]
                elif keep: name = keep[0]
                elif free and (fn, v) not in saved: name = free[0]
                else:
                    name = base(v)
                    while name in places: name += 'x'
                    places[name] = (ty, [])
                places[name][1].append((fn, v)); s.slot[fn, v] = name
        s.places = places
        s.frame = sorted((n for n, (t, u) in places.items() if any(x in saved for x in u) and n != 'ply'), key=lambda n: -min(8, s.bytes(n)) if places[n][0] != 'Picker' else -3)
        pks = [n for n, (t, u) in places.items() if t == 'Picker']
        if len(pks) > 1: sys.exit('two move lists open at once in one node')
    def bytes(s, n): return s.p.rt.types[s.places[n][0]][0]
    # --- the order of the steps in a pass
    def arrange(s, order):
        names = ['S_WAIT', 'S_RET'] + [n for n in s.name.values()] + ['S_op_' + o for o in s.ops if s.kind(o) != 'wait']
        s.all = names
        if order and os.path.exists(order):
            o = [n for n in json.load(open(order)) if n in names]; names = o + [n for n in names if n not in o]  # an order may hold a step more than once
        s.order = names
    def kind(s, o): return s.p.rt.ops[o].kind if o in s.p.rt.ops else 'meet'
    # --- writing
    def var(s, fn): return lambda v: ('v.' + s.slot[fn, v]) if (fn, v) in s.slot else 'l_' + v
    def op(s, e, a): return f'X.{e.o.name}({", ".join(a)})' if e.o.kind == 'now' else ''
    def text(s, e, fn): return strip(cxx(e, s.var(fn), s.op))
    def small(s, fn, b): return b.term[0] == 'op' and s.cost[fn][b.i] <= s.dup and not any(b.i == c.term[4].i and c.term[2] for c in s.low[fn].blocks if c.term[0] in ('op', 'rec'))
    def jump(s, fn, b, ind):
        """To another state, or, if that one only asks for a shared step, to that step at once."""
        if not s.small(fn, b): return [s.go(fn, b, ind)]
        if any((fn, v) not in s.slot for x in b.stmts for v in writes(x) | reads(x)): return [s.go(fn, b, ind)]
        return write(b.stmts, ind, s.var(fn), s.op, None, s.fns[fn].types, None, False) + s.request(fn, b, ind)
    def go(s, fn, b, ind): return '    ' * ind + f'phase = {s.name[fn, b.i]}; break;'
    def region(s, fn, h):
        """A state: everything from block h to the next stops."""
        L = s.low[fn]; heads = s.head[fn] - s.folded(fn, h); by = {b.i: b for b in L.blocks}
        count, seen, todo = {}, {h}, [h]
        while todo:
            for n in by[todo.pop()].next():
                if n.i in heads: continue
                count[n.i] = count.get(n.i, 0) + 1
                if n.i not in seen: seen.add(n.i); todo.append(n.i)
        labels, done = [], set(); local = set()
        for i in seen:
            for x in by[i].stmts:
                local |= {v for v in writes(x) | reads(x) if (fn, v) not in s.slot and v in s.fns[fn].types}
            if by[i].term[0] in ('if', 'return', 'tail', 'rec', 'op'): local |= {v for v in reads(by[i].term[1]) if (fn, v) not in s.slot and v in s.fns[fn].types}
        def emit(b, ind):
            pad = '    ' * ind
            out = write(b.stmts, ind, s.var(fn), s.op, None, s.fns[fn].types, None, False) if b.stmts else []
            t = b.term
            def to(n, ind):
                if n.i in heads: return s.jump(fn, n, ind)
                if count[n.i] > 1:
                    if n.i not in labels: labels.append(n.i)
                    return ['    ' * ind + f'goto L{h}_{n.i};']
                return emit(n, ind)
            if t[0] == 'jump': out += to(t[1], ind)
            elif t[0] == 'if':
                out.append(f'{pad}if ({s.text(t[1], fn)}) {{'); out += to(t[2], ind + 1); out.append(pad + '}'); out += to(t[3], ind)
            elif t[0] == 'return': out.append(f'{pad}ret = {s.text(t[1], fn)};'); out.append(pad + (f'{s.END} = true; break;' if fn == 'root' else 'phase = S_RET; break;'))
            elif t[0] == 'op': out += s.request(fn, b, ind)
            else: out += s.call(fn, b, ind)
            return out
        out = emit(by[h], 2)
        while [i for i in labels if i not in done]:  # the furthest from the end first
            rest = [i for i in labels if i not in done]
            i = next(i for i in rest if not any(j != i and s.reaches(by[j], i, heads) for j in rest))
            done.add(i); out.append(f'    L{h}_{i}:;'); out += emit(by[i], 2)
        first = []
        for fn_, L_ in ((fn, L),):  # what the stop before this state gives
            for b in L.blocks:
                if b.term[0] in ('op', 'rec') and b.term[4].i == h and b.term[2]:
                    ty = s.fns[fn].types[b.term[2]]; r = 'ret64' if WIDE(ty) == 'u64' else 'ret'
                    if b.term[2] in s.live_at(fn, h): first = [f'        {s.var(fn)(b.term[2])} = {"-" if b.term[3] else ""}{r}{" != 0" if ty == "bool" else ""};']
                    if (fn, b.term[2]) not in s.slot: local.add(b.term[2])
        decl = [f'        {WIDE(s.fns[fn].types[v])} l_{v};' for v in sorted(local)]
        return decl + first + out
    def folded(s, fn, h): return set()  # steps whose work is done at the end of this one
    def live_at(s, fn, h): return s.live[fn][h]
    def reaches(s, b, i, heads, seen=None):
        seen = set() if seen is None else seen
        for n in b.next():
            if n.i in heads or n.i in seen: continue
            seen.add(n.i)
            if n.i == i or s.reaches(n, i, heads, seen): return True
        return False
    def request(s, fn, b, ind):
        pad = '    ' * ind; e = b.term[1]; o = e.o; nxt = s.name[fn, b.term[4].i]
        if o.kind == 'wait':
            at = 1 if o.name == 'eval_child' else 0
            return [f'{pad}if (X.remembered({", ".join([str(at), "ret"] + [s.text(a, fn) for a in e.args])})) {{ phase = {nxt}; break; }}', f'{pad}X.want({at}); next = {nxt}; at = {at}; phase = S_WAIT; waiting = true; break;']
        out = []
        for i, a in enumerate(s.args[o.state]):
            if a == 'reg': out.append(f'{pad}a{i} = {s.value(o.state, e, i, fn)};')
        if len(s.ops[o.state]) > 1: out.append(f'{pad}next = {nxt};')
        return out + [f'{pad}phase = S_op_{o.state}; break;']
    def value(s, o, e, i, fn):
        """What the place e hands to step o as its i-th value; any_move, say, is generation (gen) of the kind ANY."""
        if e.o.name == o: return s.text(e.args[i], fn)
        v = getattr(e.o, 'as').split(',')[i]; return s.text(e.args[int(v[1:])], fn) if v[0] == '$' else v
    def plan_args(s):
        """How a shared step gets its values: read where they stand if few places ask for it, else by registers."""
        s.args = {}
        for o, sites in s.ops.items():
            if s.kind(o) == 'wait': continue
            sig = s.p.rt.ops[o].args; plan = []
            for i in range(len(sig)):
                if sig[i].startswith('&'): plan.append('pk'); continue
                texts = {}
                for fn, b in sites:
                    e = b.term[1]
                    t = s.value(o, e, i, fn)
                    texts.setdefault(t, []).append(s.name[fn, b.term[4].i])
                if len(texts) <= 2:
                    (big, _), *rest = sorted(texts.items(), key=lambda x: -len(x[1]))
                    t = big
                    for r, where in rest: t = f'({" || ".join("next == " + w for w in where)} ? {r} : {big})'
                    plan.append(t)
                else: plan.append('reg')
            s.args[o] = plan
    def call(s, fn, b, ind):
        pad = '    ' * ind; e = b.term[1]; f = s.fns[e.name]; tail = b.term[0] == 'tail'; out = [pad + '{']
        ply = strip(cxx(e.args[0], lambda v: v)); up = {'ply': 0, 'ply + 1': 1}[ply]
        used = s.live[e.name][s.low[e.name].entry.i]
        give = [(p, a) for (p, _), a in zip(f.params, e.args) if p in used and p != 'ply']
        same = [(p, a) for p, a in give if tail and s.text(a, fn) == 'v.' + s.slot[e.name, p]]
        give = [x for x in give if x not in same]
        for i, (p, a) in enumerate(give): out.append(f'{pad}    const {WIDE(f.types[p])} p{i} = {s.text(a, fn)};')
        if not tail:
            out.append(f'{pad}    push(L, fp, v, {s.name[fn, b.term[4].i]});')
            if e.open: out.append(f'{pad}    X.open_lists(v.pk);')
            out.append(f'{pad}    v.up = {up};' + (' v.ply++;' if up else ''))
        for i, (p, a) in enumerate(give): out.append(f'{pad}    v.{s.slot[e.name, p]} = p{i};')
        known = {p: a.v for (p, _), a in zip(f.params, e.args) if a.k == 'bool'}
        return out + s.enter(e.name, s.low[e.name].entry, known, ind + 1) + [pad + '}']
    def enter(s, fn, b, known, ind):
        """Into a function some of whose arguments are plainly true or false: questions about them are answered here."""
        ahead, at = [], b
        for _ in range(4):
            t = at.term
            if t[0] != 'if' or any((fn, v) not in s.slot for x in at.stmts for v in writes(x) | reads(x)): break
            c, no = t[1], False
            while c.k == 'un' and c.op == '!': c, no = c.a, not no
            if c.k != 'var' or c.v not in known or any(c.v in writes(x) for x in at.stmts): break
            ahead += at.stmts; at = t[2] if known[c.v] != no else t[3]
        if at is not b and s.small(fn, at) and all((fn, v) in s.slot for x in at.stmts for v in writes(x) | reads(x)):
            return write(ahead + at.stmts, ind, s.var(fn), s.op, None, s.fns[fn].types, None, False) + s.request(fn, at, ind)
        if at is not b and at.i in s.head[fn]: return write(ahead, ind, s.var(fn), s.op, None, s.fns[fn].types, None, False) + s.jump(fn, at, ind)
        return s.jump(fn, b, ind)
    def cxx(s):
        s.plan_args()
        s.all = list(dict.fromkeys(s.order)) + [n for n in s.all if n not in s.order]
        out = ['namespace rg {', 'enum GenPhase { ' + ', '.join(s.all) + ', S_DONE, S_IDLE };']
        out.append('#define GEN_NAMES {' + ', '.join(f'"{n[2:]}"' for n in s.all) + '}')
        if s.slot.get(('root', 'n')) is None: sys.exit('root has to use n')
        ctype = lambda n: s.p.rt.types[s.places[n][0]][1] if n == 'ply' or s.bytes(n) >= 4 else f'NARROW({s.p.rt.types[s.places[n][0]][1]})'
        s.places.setdefault('ply', ('Ply', []))
        rest = [n for n in s.places if n not in s.frame and n != 'ply']
        regs = sorted(s.places, key=lambda n: -min(8, s.bytes(n)) if s.places[n][0] != 'Picker' else -3)
        out.append('struct alignas(16) Regs {  // what a game has at hand')
        big = [n for n in regs if s.bytes(n) == 8]
        for n in big: out.append(f'    {ctype(n)} {n};')
        regargs = max([i + 1 for a in s.args.values() for i, x in enumerate(a) if x == 'reg'] or [0])
        s.regargs = sorted({i for a in s.args.values() for i, x in enumerate(a) if x == 'reg'})
        out.append('    u64 ret64;')
        for n in regs:
            if s.bytes(n) == 4: out.append(f'    {ctype(n)} {n};')
        for i in s.regargs: out.append(f'    int a{i};')
        for n in regs:
            if s.places[n][0] == 'Picker': out.append(f'    {ctype(n)} {n};')
        out.append('    short base, tbase;')
        for n in regs:
            if s.bytes(n) < 4: out.append(f'    {ctype(n)} {n};')
        out += ['    u8 up, next, at;  // up: 1 if this node is a ply below its caller', '};']
        fr = s.frame
        bools = [n for n in fr if s.places[n][0] == 'bool']
        out.append('struct alignas(8) GenFrame {  // what a waiting node keeps')
        for n in fr:
            if n not in bools: out.append(f'    {ctype(n)} {n};')
        words = (len(bools) + 1 + 7) // 8
        out += ['    short base, tbase;', '    u8 resume;', f'    u8 flags[{words}];  // up and ' + ', '.join(bools), '};']
        out.append('INL void push(Lane* L, int& fp, const Regs& v, int resume) {'); out.append('    GenFrame f;')
        for n in fr:
            if n not in bools: out.append(f'    f.{n} = v.{n};')
        out.append('    f.base = v.base; f.tbase = v.tbase; f.resume = (u8)resume;')
        bits = ['up'] + bools
        for w in range(words): out.append(f'    f.flags[{w}] = (u8)(' + ' | '.join(f'v.{n} << {i}' if i else f'v.{n}' for i, n in enumerate(bits[8 * w:8 * w + 8])) + ');')
        out += ['    ((GenFrame*)L->F)[fp++] = f;', '}']
        out.append('INL int pop(const Lane* L, int& fp, Regs& v) {'); out.append('    const GenFrame f = ((const GenFrame*)L->F)[--fp];')
        for n in fr:
            if n not in bools: out.append(f'    v.{n} = f.{n};')
        for i, n in enumerate(bits): out.append(f'    v.{n} = f.flags[{i // 8}] >> {i % 8} & 1;')
        out += ['    v.base = f.base; v.tbase = f.tbase;', '    return f.resume;', '}']
        out.append('INL int begin(Regs& v, int n, bool check) {'); out.append('    memset(&v, 0, sizeof v);')
        for p, x in (('n', 'n'), ('check', 'check')):
            if ('root', p) in s.slot: out.append(f'    v.{s.slot["root", p]} = {x};')
        out += [f'    return {s.name["root", s.low["root"].entry.i]};', '}', '}  // namespace rg', '#endif']
        out.append('#define GEN_ARGS_IN ' + ' '.join(f'a{i} = v.a{i};' for i in s.regargs)); out.append('#define GEN_ARGS_OUT ' + ' '.join(f'v.a{i} = a{i};' for i in s.regargs))
        # the steps
        out += ['#ifdef GEN_STEPS', '#undef GEN_STEPS']; text = {}
        for st in s.order:
            if st.startswith('S_op_'): text[st] = s.shared(st[5:])
            elif st not in ('S_WAIT', 'S_RET'):
                fn, h = next(k for k, n in s.name.items() if n == st); text[st] = [f'if (phase == {st}) do {{'] + s.region(fn, h) + ['} while (0);']
        root = s.name['root', s.low['root'].entry.i]
        while True:
            all_ = '\n'.join('\n'.join(b) for b in text.values())
            gone = [st for st in text if st != root and len(re.findall(st + r'\b', all_)) == len(re.findall(st + r'\b', '\n'.join(text[st])))]
            if not gone: break
            for st in gone: del text[st]
        s.order = [st for st in s.order if st in text or st in ('S_WAIT', 'S_RET')]
        # Groups of steps: a game that is in none of a group's steps passes them all with one question. Steps in which the whole warp helps stand alone.
        wide = lambda st: st.startswith('S_op_') and s.kind(st[5:]) == 'wide'
        groups, now = [], []
        for k, st in enumerate(s.order):
            if wide(st):
                if now: groups.append(now); now = []
                groups.append([(k, st)]); continue
            now.append((k, st))
            if len(now) == s.group: groups.append(now); now = []
        if now: groups.append(now)
        for g in groups:
            ids = [s.all.index(st) for _, st in g]; lo = s.all.index(g[0][1]); runs, rest = [], []
            for i in sorted(set(ids)): (runs if runs and i == runs[-1] + 1 or not runs else rest).append(i)
            ask = f'(unsigned)(phase - {runs[0]}) < {len(runs)}u' + ''.join(f' || phase == {i}' for i in rest)
            out.append('GEN_GROUP' if wide(g[0][1]) else f'GEN_GROUP_IF({ask})')
            for k, st in g:
                out.append(f'GEN_MEET(phase) GEN_MARK({k})')
                if st == 'S_WAIT': out.append('if (phase == S_WAIT && !waiting) { ret = X.arrived(v.at); phase = next; }')
                elif st == 'S_RET':
                    out += ['if (phase == S_RET) {', '    const int back = v.ply - v.up;', '    const BPos q = L->P[back];', '    phase = pop(L, fp, v); v.ply = (u8)back; cur = q;', '}']
                else: out += [re.sub(r'\bL(\d+_\d+)', rf'L{k}_\1', l) for l in text[st]]  # labels of its own at each place
                out.append('GEN_COUNT')
            out.append('GEN_GROUP_END')
        out.append('#endif')
        return '\n'.join(['// Made by rulec.py: the state machine.', '#ifndef GEN_RULES_H', '#define GEN_RULES_H'] + out) + '\n'
    def shared(s, o):
        R = s.p.rt.ops[o]; sites = s.ops[o]; a = [('v.pk' if x == 'pk' else f'a{i}' if x == 'reg' else x) for i, x in enumerate(s.args[o])]
        nxt = 'next' if len(sites) > 1 else s.name[sites[0][0], sites[0][1].term[4].i]
        on = f'phase == S_op_{o}' + (f' && (allow & ALLOW_{R.gate})' if R.gate else '')
        res = '' if not R.ret else 'ret64 = ' if WIDE(R.ret) == 'u64' else 'ret = '
        done = ' if (stop) phase = S_DONE;' if R.stops else ''
        if R.kind == 'wide':
            sink = 'ret, ret64, ' if o == 'gen' else ''
            return [f'{{ const bool on = {on};', f'    GEN_WIDE(wide_{o})(on, X, GEN_TEAM {sink}{", ".join(a)});', f'    if (on) {{ phase = {nxt};{done} }}', '}']
        return [f'if ({on}) {{ {res}X.{o}({", ".join(a)}); phase = {nxt};{done} }}']
    def report(s):
        fb = sum(s.bytes(n) for n in s.frame if s.places[n][0] != 'bool') + 5 + (sum(1 for n in s.frame if s.places[n][0] == 'bool') + 8) // 8
        ops = sum(1 for st in s.order if st.startswith('S_op_'))
        once = set(s.order); ops = sum(1 for st in once if st.startswith('S_op_'))
        print(f'states: {len(once)}, places in a pass: {len(s.order)} ({len(once) - ops - 2} pieces of the rules, {ops} shared steps, waiting, returning)')
        for fn, L in s.low.items(): print(f'  {fn}: {len(L.blocks)} blocks, {len(s.head[fn])} states, {sum(1 for f, _ in s.calls if f == fn)} calls that come back, {len(s.cross[fn])} of {len(s.fns[fn].types)} variables outlive a stop, {len(s.saved.get(fn, ()))} a call')
        print(f'frame: {fb} bytes of content; registers: {len(s.places)} variables')
def helpers_in(prog): return ['namespace rg {'] + helpers(prog) + ['}']

class Staged(Machine):
    """The same states for a program whose processors have a part each: some evaluate, some make lists (`part=moves` in ops.txt), the rest walk the trees.
    N threads work on one game; the open node stands in shared memory (`V`). A step reads what it needs, waits for the others and writes what is
    still wanted behind it."""
    END = 'finished'  # there `stop` is only the end of a launch
    def __init__(s, prog, order, dup, group, went, nodes=1, dear=0.2, fold=0.0, land=0.0, rare=0.0):
        s.nodes = max(nodes, 1); s.fold, s.land = fold, land; s.deep = 0; s.changed = set(); s.rare_at = rare
        s.dear = dear; s.went = went; s.direct = False; EACH[0] = True
        super().__init__(prog, order, dup, group); s.divide(); s.fresh(); s.folds()
    def divide(s):
        """Which part each step belongs to: the shared steps as ops.txt says, the pieces of the rules so that games change hands as seldom as possible.
        A place at a maker of moves is dear: a piece stays there only if that saves more than `dear` changes of hands a visit."""
        s.part = {n: 'walk' for n in s.all}; s.part['S_WAIT'] = 'net'; free = [n for n in s.name.values()]
        for o in s.ops:
            if s.kind(o) != 'wait': s.part['S_op_' + o] = s.p.rt.ops[o].part
        w = [(a, b, n) for a, b, n in s.went if a in s.part and b in s.part and a != b]
        near = {}
        for a, b, n in w: near.setdefault(a, []).append((b, n)); near.setdefault(b, []).append((a, n))
        change = True
        while change:
            change = False
            for x in free:
                cost = {p: sum(n for y, n in near.get(x, []) if s.part[y] != p) for p in ('walk', 'moves')}
                cost['moves'] += s.dear * sum(n for a, b, n in w if b == x)
                best = 'moves' if cost['moves'] < cost['walk'] else 'walk'
                if best != s.part[x] and cost[best] < cost[s.part[x]]: s.part[x] = best; change = True
        s.handed = sum(n for a, b, n in w if s.part[a] != s.part[b])
    # --- fewer, larger steps. A stop is worth its price only where games from different places meet
    def folds(s):
        """By the recorded searches. fold: a step that gets at least this part of its games from one other is done at the end of that one as well (its own step stays for the
        rest). land: what follows a shared step (or a return) is done with it if that happens at least so often a node; nobody else can come there."""
        flow, inn = {}, {}
        for a, b, n in s.went: flow[a, b] = flow.get((a, b), 0) + n; inn[b] = inn.get(b, 0) + n
        s.of = {n: k for k, n in s.name.items()}; s.into, s.lands, s.tails = {}, {}, {}
        landing = {s.name[fn, b.term[4].i] for fn, L in s.low.items() for b in L.blocks if b.term[0] in ('op', 'rec')}
        joined = {s.name[fn, n.i] for fn, L in s.low.items() for b in L.blocks if b.term[0] not in ('op', 'rec') for n in b.next() if n.i in s.head[fn]}
        entries = {s.name[fn, L.entry.i] for fn, L in s.low.items()}
        for (a, b), n in sorted(flow.items(), key=lambda x: -x[1]):
            if a == b or b not in s.of or s.part.get(a) != s.part.get(b): continue
            if s.fold and a in s.of and b not in landing and n >= s.fold * inn[b] and n >= 0.05 * s.nodes:
                if b in entries and s.of[a][0] != s.of[b][0]: s.tails[a] = b
                elif s.of[a][0] == s.of[b][0] and not s.leads(b, a): s.into.setdefault(a, set()).add(s.of[b][1])
            if s.land and a.startswith(('S_op_', 'S_RET')) and b in landing and b not in joined and n >= s.land * s.nodes: s.lands.setdefault(a, []).append(b)
        s.inside = {b for v in s.lands.values() for b in v}  # they have no step of their own
    def leads(s, a, b):
        """Does a, with what is folded into it, come to b without a stop?"""
        todo, seen = [a], set()
        while todo:
            x = todo.pop()
            if x == b: return True
            if x in seen: continue
            seen.add(x); todo += [s.name[s.of[x][0], i] for i in s.into.get(x, ())]
        return False
    def folded(s, fn, h):
        out, todo = set(), [h]
        while todo:
            for i in s.into.get(s.name[fn, todo.pop()], ()):
                if i not in out and i != h: out.add(i); todo.append(i)
        return out
    def nested(s, st, ind):
        """The step st inside another: it reads what it needs from the open node, as if it had its turn now."""
        kept = s.changed, s.direct; s.direct = False; s.deep += 1; k = s.deep; fn, h = s.of[st]
        out = [re.sub(r'\bL(\d+)_(\d+)\b', rf'L\1_\2_{k}', l) for l in s.region(fn, h)]
        s.changed, s.direct = kept
        return ['    ' * ind + '{ w_apart<N>();'] + out + ['    ' * ind + '}']
    def fresh(s):
        """Where the position after the move is still at hand (`R.next`): from the making of the move to the first call."""
        s.near = {}
        for fn, L in s.low.items():
            at = {b.i: True for b in L.blocks}; at[L.entry.i] = False; change = True
            while change:
                change = False
                for b in L.blocks:
                    made = b.term[0] == 'op' and b.term[1].o.state == 'make' or any(y.k == 'op' and y.o.name == 'make_null' for x in b.stmts for y in walk(x))
                    out = True if made else False if b.term[0] == 'rec' else at[b.i]
                    for n in b.next():
                        if at[n.i] and not out: at[n.i] = False; change = True
            for b in L.blocks: s.near[fn, b.i] = at[b.i] or any(y.k == 'op' and y.o.name == 'make_null' for x in b.stmts for y in walk(x))
    # --- names: a register's copy in the step, or the register itself
    def var(s, fn):
        def f(v):
            if (fn, v) not in s.slot: return 'l_' + v
            n = s.slot[fn, v]
            return 'V.' + n if s.direct or s.places[n][0] == 'Picker' or n == 'ply' and v == 'ply' and False else 'x_' + n
        return f
    def slots_of(s, fn, vs): return {s.slot[fn, v] for v in vs if (fn, v) in s.slot and s.places.get(s.slot[fn, v], ('',))[0] != 'Picker'}
    def back(s, *a, **k): return super().back(*a, **k)
    def keep(s, fn, wanted, ind):
        """Changed registers that are wanted behind this step."""
        return [f'{"    " * ind}V.{n} = x_{n};' for n in sorted(s.changed & s.slots_of(fn, wanted))]
    def go(s, fn, b, ind): return s.keep(fn, s.live[fn][b.i], ind) + ['    ' * ind + f'phase = {s.name[fn, b.i]}; break;']
    def jump(s, fn, b, ind):
        if s.direct or not s.small(fn, b) or b.stmts: return s.go(fn, b, ind) if not s.direct else ['    ' * ind + f'phase = {s.name[fn, b.i]}; break;']
        return s.request(fn, b, ind)
    def request(s, fn, b, ind):
        pad = '    ' * ind; e = b.term[1]; o = e.o; nxt = s.name[fn, b.term[4].i]; live = s.live[fn][b.term[4].i]
        if o.kind == 'wait':
            at = 1 if o.name == 'eval_child' else 0
            kept = s.keep(fn, live, ind)
            return [f'{pad}{{ const bool had_ = X.remembered({", ".join([str(at), "ret"] + [s.text(a, fn) for a in e.args])});', f'{pad}if (!had_) {{ X.want({at}); room.after = {nxt}; }}'] + kept + [f'{pad}phase = had_ ? {nxt} : S_WAIT; }} break;']
        out = []
        for i, a in enumerate(s.args[o.state]):
            if a == 'reg': out.append(f'{pad}V.a{i} = {s.value(o.state, e, i, fn)};')
        if len(s.ops[o.state]) > 1: out.append(f'{pad}V.next = {nxt};')
        return out + s.keep(fn, live | reads(e), ind) + [f'{pad}phase = S_op_{o.state}; break;']
    def plan_args(s):
        s.direct = True; super().plan_args(); s.direct = False
    def call(s, fn, b, ind):
        pad = '    ' * ind; e = b.term[1]; f = s.fns[e.name]; tail = b.term[0] == 'tail'; out = [pad + '{']
        ply = strip(cxx(e.args[0], lambda v: v)); up = {'ply': 0, 'ply + 1': 1}[ply]
        used = s.live[e.name][s.low[e.name].entry.i]
        give = [(p, a) for (p, _), a in zip(f.params, e.args) if p in used and p != 'ply']
        same = [p for p, a in give if s.text(a, fn) == 'x_' + s.slot[e.name, p] and s.slot[e.name, p] not in s.changed]
        give = [x for x in give if x[0] not in same]
        for i, (p, a) in enumerate(give): out.append(f'{pad}    const {WIDE(f.types[p])} p{i} = {s.text(a, fn)};')
        if not tail:
            out += s.keep(fn, s.live[fn][b.term[4].i], ind + 1)
            out.append(f'{pad}    V.resume = {s.name[fn, b.term[4].i]}; w_sync<N>(); gen_push<N>(L, fp++, V, lane); w_sync<N>();')
            if e.open: out.append(f'{pad}    X.open_lists(); w_sync<N>();')
            out.append(f'{pad}    V.up = {up};')
            if up: out.append(f'{pad}    V.ply = x_ply + 1; w_sync<N>(); cur = {"room.next" if s.near[fn, b.i] else "L->P[x_ply + 1]"};')
        for i, (p, a) in enumerate(give): out.append(f'{pad}    V.{s.slot[e.name, p]} = p{i};')
        out.append(pad + '    w_sync<N>();')
        s.tail = tail; s.direct = True; known = {p: a.v for (p, _), a in zip(f.params, e.args) if a.k == 'bool'}
        kept, s.changed = s.changed, set(); out += s.enter(e.name, s.low[e.name].entry, known, ind + 1); s.changed = kept; s.direct = False
        return out + [pad + '}']
    def enter(s, fn, b, known, ind):
        """The callee's first pieces as far as they are only constants put away and a shared step asked for."""
        ahead, at = [], b
        for _ in range(4):
            t = at.term
            if t[0] != 'if' or any(x.k != 'assign' or x.op != '=' or reads(x.e) for x in at.stmts): break
            c, no = t[1], False
            while c.k == 'un' and c.op == '!': c, no = c.a, not no
            if c.k != 'var' or c.v not in known or any(c.v in writes(x) for x in at.stmts): break
            ahead += at.stmts; at = t[2] if known[c.v] != no else t[3]
        plain = all(x.k == 'assign' and x.op == '=' and not reads(x.e) for x in at.stmts) and all((fn, v) in s.slot for x in ahead + at.stmts for v in writes(x))
        if plain and at.term[0] == 'op' and at.term[1].o.kind != 'wait': return write(ahead + at.stmts, ind, s.var(fn), s.op, None, s.fns[fn].types, None, False) + s.request(fn, at, ind)
        if s.tails.get(s.at) == s.name[fn, b.i] and s.tail: return s.nested(s.name[fn, b.i], ind) + ['    ' * ind + 'break;']
        return ['    ' * ind + f'phase = {s.name[fn, b.i]}; break;']
    def region(s, fn, h):
        by = {b.i: b for b in s.low[fn].blocks}; seen, todo = {h}, [h]; folded = s.folded(fn, h)
        while todo:
            for n in by[todo.pop()].next():
                if (n.i not in s.head[fn] or n.i in folded) and n.i not in seen: seen.add(n.i); todo.append(n.i)
        w, r = set(), {'ply'}
        for i in seen:
            for x in by[i].stmts: w |= writes(x); r |= reads(x)
            if by[i].term[0] in ('if', 'return', 'tail', 'rec', 'op'): r |= reads(by[i].term[1])
        given = {b.term[2] for b in s.low[fn].blocks if b.term[0] in ('op', 'rec') and b.term[4].i == h and b.term[2] and b.term[2] in s.live[fn][h]}
        s.changed = s.slots_of(fn, w | given)
        # what may be kept although this way through the step did not change it has to be read as well
        load = s.slots_of(fn, r | w | given | s.fns[fn].types.keys() & set())
        decl = [f'        {WIDE(s.places[n][0]) if n != "ply" else "int"} x_{n} = V.{n};' for n in sorted(load | {'ply'})]
        if given: decl += [f'        const u64 ret64 = V.ret64;']
        outer = getattr(s, 'at', None); s.at = s.name[fn, h]; body = super().region(fn, h); s.at = outer
        return decl + ['        (void)x_ply; w_apart<N>();'] + body
    def shared(s, o):
        R = s.p.rt.ops[o]; sites = s.ops[o]; a = [('V.pk' if x == 'pk' else f'V.a{i}' if x == 'reg' else x) for i, x in enumerate(s.args[o])]
        nxt = 'V.next' if len(sites) > 1 else s.name[sites[0][0], sites[0][1].term[4].i]
        nm = [f'g{i}' if x != 'V.pk' else x for i, x in enumerate(a)]
        out = [f'if (W_AT(S_op_{o})) {{ W_PASS(phase)'] + (['    if (w_from<N>(W_NOW() - begun, 0) >= budget) stop = true; else {'] if o == 'enter' else ['    {'])
        out += [f'    const {WIDE(R.args[i].lstrip("&"))} g{i} = {re.sub(r"(?<![_a-z])next ==", "V.next ==", x)};' for i, x in enumerate(a) if x != 'V.pk'] + [f'    const int next_ = {nxt};', '    w_apart<N>();']
        call = f'X.{o}({", ".join(nm)}' + (', n_)' if o == 'gen' else ')')
        if o == 'gen': out += [f'    int n_ = 0; const u64 r_ = {call}; w_apart<N>(); V.ret64 = r_; ret = n_;']
        elif not R.ret: out += [f'    {call};']
        elif WIDE(R.ret) == 'u64': out += [f'    const u64 r_ = {call}; w_apart<N>(); V.ret64 = r_;']
        else: out += [f'    ret = {call};']
        return out + s.landed('S_op_' + o, 'next_') + ['    }', '}']
    def landed(s, a, nxt):
        here = s.lands.get(a, [])
        if not here: return [f'    phase = {nxt};']
        out = []
        for b in here: out += [f'    if ({nxt} == {b}) do {{'] + s.nested(b, 1) + ['    } while (0); else']
        return out + [f'    phase = {nxt};']
    def cxx(s):
        s.plan_args(); s.places.setdefault('ply', ('Ply', []))
        came = {}
        for a, b, n in s.went: came[b] = came.get(b, 0) + n
        s.rare = {x for x in s.order if s.rare_at and came.get(x, 0) < s.rare_at * s.nodes and x not in ('S_WAIT', 'S_RET') and s.part.get(x) != 'net'}
        s.order = [x for x in s.order if x not in s.rare] + [x for p in ('walk', 'moves') for x in s.order if x in s.rare and s.part[x] == p]
        once = list(dict.fromkeys(s.order)); s.all = once + [n for n in s.all if n not in s.order]
        ctype = lambda n: s.p.rt.types[s.places[n][0]][1]; fr = [n for n in s.frame if n != 'ply']; rest = [n for n in s.places if n not in fr and n != 'ply']
        size = lambda n: -min(8, s.bytes(n)) if s.places[n][0] != 'Picker' else -3
        regs = sorted({i for a in s.args.values() for i, x in enumerate(a) if x == 'reg'})
        out = ['namespace rg {', 'enum GenPhase { ' + ', '.join(s.all) + ', GEN_STATES };', '#define GEN_NAMES {' + ', '.join(f'"{n[2:]}"' for n in s.all) + '}']
        for d in ('struct alignas(16) GenFrame {  // what a waiting node keeps',): out.append(d)
        out += [f'    {ctype(n)} {n};' for n in sorted(fr, key=size)] + ['    short base, tbase;', '    u8 ply, up, resume;  // up: 1 if this node is a ply below its caller', '};']
        out += ['struct alignas(16) Regs : GenFrame {', '    u64 ret64;'] + [f'    {ctype(n)} {n};' for n in sorted(rest, key=size)] + [f'    int a{i};' for i in regs] + ['    u8 next;', '};']
        out += ['struct alignas(16) Room {  // a game that is being searched', '    Regs v;', '    BPos cur, next;  // the open position, and the one after the move just made', '    CorrAt c;', '    int corr, had, se2;  // what `probe` found besides the entry',
                '    int at, after, value;  // the ply whose position the net evaluates, the step after that', '    int put_score; u16 put_move; short put_depth, put_raw; u8 put, put_eval, put_bound, put_pv;  // the entry the node leaves when it returns',
                '    int live, fp, phase, ret;', '    u32 nodes;', '    int ngame, null_idx, age, max_fp, max_arena, evals;', '};']
        begin = [f'    V.{s.slot["root", p]} = L->F[0].{f};' for p, f in (('n', 'n'), ('check', 'known')) if ('root', p) in s.slot]
        out += ['#define GEN_BEGIN(V, L) { ' + ' '.join(x.strip() for x in begin) + ' }', f'#define GEN_FIRST {s.name["root", s.low["root"].entry.i]}']
        for p in ('moves', 'net'): out.append(f'#define GEN_IS_{p.upper()}(p) (' + (' || '.join(f'(p) == {n}' for n in s.all if s.part.get(n) == p) or 'false') + ')')
        out.append('#define GEN_PARTS {' + ', '.join({'walk': 'W_WALK', 'moves': 'W_MOVES', 'net': 'W_NET'}[s.part.get(n, 'walk')] for n in s.all) + '}')
        out += ['}  // namespace rg', '#endif', '#ifdef GEN_STEPS', '#undef GEN_STEPS']; text = {}
        for st in s.order:
            if st.startswith('S_op_'): text[st] = s.shared(st[5:])
            elif st == 'S_RET': text[st] = ['if (W_AT(S_RET)) { W_PASS(phase)', '    gen_return<N>(L, g, w, room, fp, lane); const int next_ = V.resume;'] + s.landed('S_RET', 'next_') + ['}']
            elif st != 'S_WAIT' and st not in s.inside: fn, h = next(k for k, n in s.name.items() if n == st); text[st] = [f'if (W_AT({st})) {{ W_PASS(phase) do {{'] + s.region(fn, h) + ['} while (0); }']
        root = s.name['root', s.low['root'].entry.i]
        while True:
            all_ = '\n'.join('\n'.join(b) for b in text.values())
            gone = [st for st in text if st != root and len(re.findall(st + r'\b', all_)) == len(re.findall(st + r'\b', '\n'.join(text[st])))]
            if not gone: break
            for st in gone: del text[st]
        rare = []
        for part in ('walk', 'moves'):
            mine = [st for st in s.order if st in text and s.part[st] == part and st not in s.rare]
            out.append(f'if (PART == {"W_WALK" if part == "walk" else "W_MOVES"}) {{')
            for g in range(0, len(mine), s.group):
                few = mine[g:g + s.group]; ids = sorted({s.all.index(x) for x in few}); runs = [ids[0]]
                for i in ids[1:]:
                    if i == runs[-1] + 1: runs.append(i)
                more = [i for i in ids if i not in runs]
                out.append(f'GEN_GROUP_IF((unsigned)(phase - {runs[0]}) < {len(runs)}u' + ''.join(f' || phase == {i}' for i in more) + ')')
                for k, st in enumerate(few): out += ['GEN_MEET(phase)'] + [re.sub(r'\bL(\d+_\d+)', rf'L{part}{g + k}_\1', l) for l in text[st]]
                out.append('GEN_GROUP_END')
            seldom = [st for st in s.order if st in text and s.part[st] == part and st in s.rare]
            if seldom:
                ids = [s.all.index(x) for x in seldom]
                out += [f'if ((unsigned)(phase - {min(ids)}) < {max(ids) - min(ids) + 1}u && !finished && !stop) {{', '    GenState now_ = {phase, ret, fp, nodes, finished, stop};',
                        f'    gen_rare_{part}<N>(now_, L, g, w, par, &room, moves, lane, begun, budget);', '    phase = now_.phase; ret = now_.ret; fp = now_.fp; nodes = now_.nodes; finished = now_.finished; stop = now_.stop;', '}']
                rare += ['template <int N, class G>', f'W_RARE void gen_rare_{part}(GenState& now_, Lane* L, G g, short* w, const Params* par, Room* room_, u16* moves, u32 lane, u32 begun, u32 budget) {{',
                         '    Room& room = *room_; Regs& V = room.v; BPos& cur = room.cur; int phase = now_.phase, ret = now_.ret, fp = now_.fp; u32 nodes = now_.nodes; bool finished = now_.finished, stop = now_.stop;',
                         '    Wt<N, G> X = {L, g, w, par, room, fp, nodes, finished, moves, lane}; (void)X; (void)cur;']
                for k, st in enumerate(seldom): rare += ['GEN_MEET(phase)'] + [re.sub(r'\bL(\d+_\d+)', rf'Lrare{k}_\1', l).replace('W_PASS(phase)', 'w_apart<N>();') for l in text[st]]
                rare += ['    now_.phase = phase; now_.ret = ret; now_.fp = fp; now_.nodes = nodes; now_.finished = finished; now_.stop = stop;', '}']
            out.append('}')
        out.append('#endif')
        out += ['#ifdef GEN_RARE', '#undef GEN_RARE', '// Steps that are taken seldom (--rare) have a function of their own: the loop stays small, for the instruction cache and for the registers.',
                'struct GenState { int phase, ret, fp; u32 nodes; bool finished, stop; };'] + rare + ['#endif']
        return '\n'.join(['// Made by rulec.py: the staged form.', '#ifndef GEN_RULES_H', '#define GEN_RULES_H'] + out) + '\n'
    def report(s):
        n = {p: sum(1 for x in set(s.order) if s.part[x] == p) for p in ('walk', 'moves', 'net')}
        print(f'staged: {n["walk"]} steps for the walkers, {n["moves"]} for the makers of moves; frame {[x for x in s.frame]}, {len(s.places)} registers; games change hands {s.handed} times in the recorded searches')

def read_options(path):
    out = {}
    for line in open(path):
        w = line.split('#')[0].split()
        if w: out[w[0]] = w[1]
    return out

if __name__ == '__main__':
    a = sys.argv[1:]; take = lambda n, d=None: a[a.index(n) + 1] if n in a else d
    here = os.path.dirname(os.path.abspath(__file__)); text = open(a[0]).read(); out = a[1]; os.makedirs(out, exist_ok=True)
    staged = '--staged' in a; rt = Runtime(take('--ops', os.path.join(here, 'ops.txt')), staged); options = read_options(take('--options', os.path.join(here, 'rules/options.txt')))
    plain = Program(text, rt, options)
    def fresh():
        q = Program(text, rt, options)
        for n in take('--inline', 'search_window,aspiration').split(','):
            if n in q.fns: q.inline(n)
        return q
    prog = fresh(); GIVEN[0] = prog.uses; order, dup, group = take('--order'), int(take('--dup', 14)), int(take('--group', 5))
    m = Machine(prog, order, dup, group); sm = m.cxx()
    open(os.path.join(out, 'rules_sm.h'), 'w').write(sm); open(os.path.join(out, 'rules_cpu.h'), 'w').write(cpu(plain))
    if staged:
        seen = json.load(open(take('--went'))) if take('--went') else {'went': [], 'nodes': 1}; went, nodes = seen['went'], seen['nodes']
        q = Staged(fresh(), take('--order2'), dup, group, went, nodes, float(take('--dear', 0.2)), float(take('--fold', 0)), float(take('--land', 0)), float(take('--rare', 0))); open(os.path.join(out, 'rules_staged.h'), 'w').write(q.cxx()); q.report(); EACH[0] = False
        if take('--folds'): json.dump({'inside': sorted(q.inside), 'after': [[a, b] for a, v in q.lands.items() for b in v] + [[a, q.name[q.of[a][0], i]] for a, v in q.into.items() for i in v] + [[a, b] for a, b in q.tails.items()]}, open(take('--folds'), 'w'))
    numbers = plain
    if 'aged' not in plain.fns:  # the runtime's scores and histories are Rustduck's: other rules get those functions from its file
        numbers = Program(open(os.path.join(here, 'rules/rustduck.rs')).read(), rt, options); numbers.fns.update({n: f for n, f in plain.fns.items() if not f.search}); numbers.uses |= plain.uses
    open(os.path.join(out, 'rules_fns.h'), 'w').write('\n'.join(['// Made by rulec.py: the functions of numbers.', '#pragma once', 'namespace rg { constexpr int RULE50_DIV = %s, ESCAPE_BONUS = %s, CORR_LIMIT = %s, CAPTURE_DIV = %s; }' % tuple(options[n] for n in ('rule50_div', 'threat_escape_bonus', 'corr_limit', 'capture_history_div'))] + helpers_in(numbers)) + '\n')
    names = ', '.join(f'"{n[2:]}"' for n in m.order)
    open(os.path.join(out, 'rules_names.h'), 'w').write(f'#define GEN_MARKS {len(m.order)}\n#define GEN_ORDER {names}\n')
    if '--report' in a: m.report()
