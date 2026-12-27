#!/usr/bin/env python3
"""Does the file of search rules stay inside the subset of Rust that the compiler for the graphics card reads?  rules_subset.py RULES.rs
rustc accepts far more than that; this says so at once, in the engine's own tests, with the line. It is also that compiler's parser: the same file stands in rustduck
(scripts/diag/) and in engine-learning (experiments/gpu-compiler), and sync.py there compares the two. Python's standard library only, some milliseconds.

The subset: functions, records of plain values, constants; `let`, `let Some(x) = .. else { .. }`, `if`, `loop`, `while`, `for i in a..b`, `return`, `break`, `continue`, assignments;
numbers, `A::B`, `Some`, `None`, casts, plain functions, `s.something(..)`. The search calls itself only as `x = f(..)`, `x = -f(..)` or `return f(..)`, and never inside a `for`."""
import re, sys

class N:
    """A piece of the program: kind k and whatever belongs to it."""
    def __init__(s, k, **a): s.k = k; s.__dict__.update(a)
    def __repr__(s): return s.k + str({a: b for a, b in s.__dict__.items() if a != 'k'})

TOKEN = re.compile(r'\s+|//[^\n]*|#\[[^\]]*\]|(0x[0-9a-fA-F_]+|\d[\d_]*)|([A-Za-z_]\w*)|(->|=>|::|\.\.|&&|\|\||==|!=|<=|>=|<<=|>>=|<<|>>|[-+*/%&|^]=|[-+*/%&|^!<>=(){}\[\],;:.#])')
def tokens(text):
    out, at, line = [], 0, 1
    while at < len(text):
        m = TOKEN.match(text, at)
        if not m: sys.exit(f'line {line}: what is {text[at:at+20]!r}?')
        for kind, g in (('num', 1), ('id', 2), ('op', 3)):
            if m.group(g) is not None: out.append((kind, m.group(g), line))
        line += m.group(0).count('\n'); at = m.end()
    return out + [('end', '', line)]

LEVELS = [['||'], ['&&'], ['==', '!=', '<', '>', '<=', '>='], ['|'], ['^'], ['&'], ['<<', '>>'], ['+', '-'], ['*', '/', '%']]
class Parser:
    def __init__(s, text): s.t = tokens(text); s.i = 0
    def peek(s, v): return s.t[s.i][1] == v and s.t[s.i][0] != 'end'
    def take(s, v):
        if s.peek(v): s.i += 1; return True
        return False
    def need(s, v):
        if not s.take(v): s.fail(f'{v!r} expected')
    def fail(s, what): sys.exit(f'line {s.t[s.i][2]}: {what}, not {s.t[s.i][1]!r}')
    def name(s):
        if s.t[s.i][0] != 'id': s.fail('a name expected')
        s.i += 1; return s.t[s.i - 1][1]
    def file(s):
        fns = []; s.consts = {}; s.structs = {}
        while s.t[s.i][0] != 'end':
            if s.take('use'):
                while not s.take(';'): s.i += 1
                continue
            if s.take('pub') and s.take('('):
                while not s.take(')'): s.i += 1
            if s.take('struct'):  # a record of plain values, for functions of numbers
                n = s.name(); fields = []; s.need('{')
                while not s.take('}'):
                    if s.take('pub') and s.take('('):
                        while not s.take(')'): s.i += 1
                    f = s.name(); s.need(':'); fields.append((f, s.type())); s.take(',')
                s.structs[n] = fields; continue
            if s.take('const'): n = s.name(); s.need(':'); s.type(); s.need('='); s.consts[n] = s.expr(); s.need(';')
            else: s.need('fn'); fns.append(s.fn())
        return fns
    def type(s):
        s.take('&'); s.take('mut'); n = s.name()
        if n == 'Option': s.need('<'); n = s.type(); s.need('>')  # a move that may be missing is 0 on the card
        return n
    def fn(s):
        name, params = s.name(), []
        s.need('(')
        while not s.take(')'):
            mut = s.take('mut'); p = s.name(); s.need(':'); params.append((p, s.type())); s.take(',')
        ret = s.type() if s.take('->') else None
        return N('fn', name=name, given=params, params=[p for p in params if p[1] not in ('Searcher', 'SearchParams')], search=any(p[1] == 'Searcher' for p in params), ret=ret, body=s.block())
    def block(s):
        s.need('{'); out = []
        while not s.take('}'):
            x = s.stmt(); out += x if isinstance(x, list) else [x]
        return out
    def stmt(s):
        line = s.t[s.i][2]; r = s.stmt_()
        for x in r if isinstance(r, list) else [r]: x.line = line
        return r
    def stmt_(s):
        if s.take('let'):
            if s.take('Some'):  # let Some(x) = .. else { .. };
                s.need('('); n = s.name(); s.need(')'); s.need('='); e = s.expr(); s.need('else'); away = s.block(); s.need(';')
                if not away or away[-1].k not in ('return', 'break', 'continue'): s.fail('the way out has to leave')
                return [N('let', name=n, type='Move', e=e), N('if', c=N('bin', op='==', a=N('name', v=n), b=N('num', v='0')), a=away, b=[])]
            s.take('mut'); n = s.name(); ty = s.type() if s.take(':') else None
            e = s.expr() if s.take('=') else None
            if e and e.k == 'call' and e.name in ('lists', 'no_corr'): e = None  # empty until gen or corrections fill it
            s.need(';'); return N('let', name=n, type=ty, e=e)
        if s.peek('if'): return s.if_()
        if s.take('while'): c = s.expr(); return N('loop', body=[N('if', c=c, a=[], b=[N('break', line=0)], line=0)] + s.block())
        if s.take('loop'): return N('loop', body=s.block())
        if s.take('for'):
            n = s.name(); s.need('in'); a = s.expr(); s.need('..'); b = s.expr(); return N('for', name=n, a=a, b=b, body=s.block())
        if s.take('return'): e = s.expr(); s.need(';'); return N('return', e=e)
        if s.take('break'): s.need(';'); return N('break')
        if s.take('continue'): s.need(';'); return N('continue')
        e = s.expr()
        if s.peek('}'): return N('return', e=e)  # a function's last expression
        for o in ('=', '+=', '-=', '*=', '/='):
            if s.take(o): v = s.expr(); s.need(';'); return N('assign', to=e, op=o, e=v)
        s.need(';'); return N('do', e=e)
    def if_(s):
        s.need('if'); c = s.expr(); a = s.block(); b = []
        if s.take('else'): b = [s.if_()] if s.peek('if') else s.block()
        # Rust's `if` as the value of a function
        return N('if', c=c, a=a, b=b)
    def expr(s, level=0):
        if level == len(LEVELS): return s.unary()
        a = s.expr(level + 1)
        while s.t[s.i][1] in LEVELS[level] and s.t[s.i][0] == 'op':
            o = s.t[s.i][1]; s.i += 1; a = N('bin', op=o, a=a, b=s.expr(level + 1))
        return a
    def unary(s):
        for o in ('-', '!'):
            if s.take(o): return N('un', op=o, a=s.unary())
        if s.take('&'): s.take('mut'); return s.unary()
        e = s.primary()
        while True:
            if s.take('.'):
                n = s.name()
                if n in ('is_some', 'is_none') and s.take('('): s.need(')'); e = N('bin', op='!=' if n == 'is_some' else '==', a=e, b=N('num', v='0'))
                elif s.take('('): e = N('method', on=e, name=n, args=s.args())
                else: e = N('field', on=e, name=n)
            elif s.take('as'): e = N('cast', a=e, type=s.type())
            else: return e
    def args(s):
        out = []
        while not s.take(')'): out.append(s.expr()); s.take(',')
        return out
    def primary(s):
        kind, v, _ = s.t[s.i]
        if s.take('('): e = s.expr(); s.need(')'); return e
        if s.take('if'):
            c = s.expr(); s.need('{'); a = s.expr(); s.need('}'); s.need('else')
            if s.peek('if'): b = s.primary()
            else: s.need('{'); b = s.expr(); s.need('}')
            return N('cond', c=c, a=a, b=b)
        s.i += 1
        if kind == 'num': return N('num', v=v.replace('_', ''))
        if v in ('true', 'false'): return N('bool', v=v == 'true')
        if kind != 'id': s.i -= 1; s.fail('a value expected')
        if v == 'None': return N('num', v='0')
        if v == 'Some': s.need('('); e = s.expr(); s.need(')'); return e
        if s.take('::'): return N('name', v=v + '::' + s.name())
        if v in s.structs and s.take('{'):
            given = {}
            while not s.take('}'): f = s.name(); given[f] = s.expr() if s.take(':') else N('name', v=f); s.take(',')
            if set(given) != {f for f, _ in s.structs[v]}: s.fail(f'{v} has the fields {[f for f, _ in s.structs[v]]}')
            return N('record', name=v, given=[given[f] for f, _ in s.structs[v]])
        if s.take('('): return N('call', name=v, args=s.args())
        return N('name', v=v)

def parts(x):
    """The program pieces directly inside x."""
    for a, b in x.__dict__.items():
        if isinstance(b, N): yield b
        elif isinstance(b, list):
            for y in b:
                if isinstance(y, N): yield y
def walk(x):
    yield x
    for y in parts(x): yield from walk(y)

def check(text):
    """What the compiler cannot do although it can be read; a list of complaints."""
    q = Parser(text); fns = q.file(); bad = []; search = {f.name for f in fns if f.search}; own = {f.name for f in fns}
    calls = lambda x: [y for y in walk(x) if y.k == 'call' and y.name in search]
    def statements(ss, where, inside):
        for x in ss:
            e = getattr(x, 'e', None)
            if x.k == 'for':
                if any(calls(y) for y in x.body): bad.append(f'line {x.line}: a `for` whose body calls the search; write `loop`')
                continue
            for b in ('a', 'b', 'body'):
                if isinstance(getattr(x, b, None), list): statements(getattr(x, b), where, inside)
            if x.k in ('let', 'assign', 'return', 'do') and isinstance(e, N):
                plain = e.a if e.k == 'un' and e.op == '-' else e
                if x.k == 'return' and plain.k == 'call' and plain.name in own and plain.name not in search: plain = next((a for a in plain.args if calls(a)), plain)  # return lift(node(..), floor)
                found = calls(e)
                if found and (len(found) > 1 or plain is not found[0] or x.k == 'do'): bad.append(f'line {x.line}: the search may be called only as `x = f(..)`, `x = -f(..)` or `return f(..)`')
            if x.k == 'if' and calls(x.c): bad.append(f'line {x.line}: a call of the search in a condition')
    for f in fns:
        statements(f.body, f.name, False)
        if not f.search:
            for x in f.body:
                for y in walk(x):
                    if y.k == 'method': bad.append(f'{f.name}: a function of numbers may not ask the runtime ({y.name})')
    return bad

if __name__ == '__main__':
    text = open(sys.argv[1]).read(); bad = check(text)
    # it has to notice something, or it says nothing
    for wrong in ('fn f(s: &mut Searcher) -> i32 { for i in 0..3 { f(s); } return 0; }', 'fn f(s: &mut Searcher) -> i32 { let x = 1 + f(s); return x; }'):
        if not check(wrong): bad.append('this check does not work')
    print('\n'.join(bad) if bad else f'{sys.argv[1]}: inside the subset'); sys.exit(bool(bad))
