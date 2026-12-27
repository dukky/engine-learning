#!/usr/bin/env python3
"""Does rustc accept the rules as they stand? Writes a crate from ops.txt whose runtime is only signatures: stubs.py RULES.rs OUT.rs, then
rustc --crate-type lib OUT.rs. In an engine the same names would be its own board, tables and picker."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rulec
rt = rulec.Runtime(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ops.txt'))
alias = {'Move': 'u32', 'Entry': 'u64', 'Board': 'u64'}
out = ['#![allow(unused, dead_code)]', 'pub mod runtime {'] + [f'    pub type {t} = {alias.get(t, "i32")};' for t in rt.types if t not in ('bool', 'i32', 'Picker', 'Corr')]
names = 'n nt nu pending np nq ng nb stage'.split()
out += ['    pub struct Picker { ' + ', '.join(f'pub {n}: i32' for n in names) + ' }', '    impl Picker { pub fn quiets_wait(&self) -> bool { unimplemented!() } pub fn drop_waiting(&mut self) {} pub fn drop_quiets(&mut self) {} }',
        '    pub struct Corr;', '    pub fn no_corr() -> Corr { unimplemented!() }', '    pub fn lists() -> Picker { unimplemented!() }', '    pub struct Search;', '    impl Search {']
for o in rt.ops.values():
    a = ', '.join(f'a{i}: ' + ('&mut ' + x[1:] if x == '&Picker' and o.name != 'tried' or x == '&Corr' and o.name == 'corrected' else x) for i, x in enumerate(o.full))
    out.append(f'        pub fn {o.name}(&{"" if o.kind in ("now", "never") and o.given and o.name not in ("make_null", "next_depth", "corrected") else "mut "}self{", " + a if a else ""}){" -> " + o.given if o.given else ""} {{ unimplemented!() }}')
out += ['    }', '    pub use std::cmp::{max, min};', '    pub fn abs(v: i32) -> i32 { v.abs() }', '    pub fn clamp(v: i32, a: i32, b: i32) -> i32 { v.clamp(a, b) }',
        '    pub fn from_tt(s: i32, ply: i32) -> i32 { unimplemented!() }', '    pub fn refine(e: u64, v: i32, ply: i32) -> i32 { unimplemented!() }', '    pub fn tt_best(e: u64) -> Move { unimplemented!() }',
        '    pub fn tt_was_pv(e: u64) -> bool { unimplemented!() }', '    pub fn is_queening(m: Move) -> bool { unimplemented!() }']
out += [f'    pub fn {n}(e: u64) -> i32 {{ unimplemented!() }}' for n in ('tt_score', 'tt_bound', 'tt_depth', 'tt_eval')]
consts = 'MATE INF NO_EVAL NONE EXACT LOWER UPPER DRAW UPCOMING FIFTY KNIGHTS CAPTURES EVASIONS PROBCUT ALL TT GOOD PRIORITY QUIET BAD ASP CUT PRIO NMP RFP2 RFP3 FUT SEEQ SEM TTPV CHILD EXTRA SEDBL FULLPCT'.split()
out += [f'    pub const {c}: i32 = {i};' for i, c in enumerate(consts)] + ['}']
open(sys.argv[2], 'w').write('\n'.join(out) + '\npub mod rules {\n' + open(sys.argv[1]).read() + '\n}\n')
