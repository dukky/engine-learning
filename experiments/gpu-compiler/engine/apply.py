#!/usr/bin/env python3
"""Puts the shared rules into a checkout of the engine (release 1.1): apply.py ENGINE_DIR. With the cargo feature `shared` the root calls them instead of
the engine's own negamax; without it the engine is as it was, so that one tree gives both programs."""
import os, shutil, sys
here = os.path.dirname(os.path.abspath(__file__)); e = sys.argv[1]
def edit(name, pairs):
    p = os.path.join(e, name); t = open(p).read()
    for a, b in pairs:
        if t.count(a) != 1: sys.exit(f'{name}: {t.count(a)} times instead of once: {a[:80]}')
        t = t.replace(a, b)
    open(p, 'w').write(t)
rules = open(os.path.join(here, '../rules/rustduck.rs')).read()
rules = rules.replace('use crate::runtime::*;', 'use super::runtime::*;').replace('\nfn ', '\npub(super) fn ')
os.makedirs(os.path.join(e, 'src/shared'), exist_ok=True)
open(os.path.join(e, 'src/shared/rules.rs'), 'w').write('#![allow(warnings)]\n' + rules)
shutil.copy(os.path.join(here, 'runtime.rs'), os.path.join(e, 'src/shared/runtime.rs'))
edit('Cargo.toml', [('[features]\n', '[features]\nshared = []\n')])
edit('src/tt.rs', [('    #[inline(always)]\n    pub(crate) fn probe(&self, key: u64) -> Option<TTEntry> {', '''    /// `probe`, but the entry as it stands in the table; 0 for none.
    #[inline(always)]
    pub(crate) fn probe_word(&self, key: u64) -> u64 {
        for slot in self.bucket(key).slots.iter() {
            let data = slot.data.load(Ordering::Relaxed);
            let check = slot.key.load(Ordering::Relaxed);
            if check ^ data == key && data_depth(data) >= 0 {
                return data;
            }
        }
        0
    }

    #[inline(always)]
    pub(crate) fn probe(&self, key: u64) -> Option<TTEntry> {''')])
edit('src/search.rs', [
    ('fn corr_weights() -> [i32; CK_COUNT] {', 'fn corr_weights() -> [i32; CK_COUNT] {'),
    ('use std::sync::Arc;\n', 'use std::sync::Arc;\n#[cfg(feature = "shared")]\n#[path = "shared/runtime.rs"]\nmod runtime;\n#[cfg(feature = "shared")]\n#[path = "shared/rules.rs"]\nmod shared;\n'),
    ('    null_idx: usize,\n    /// Lazy SMP', '    null_idx: usize,\n    #[cfg(feature = "shared")]\n    null_undo: [(u64, Option<u8>, u32, u32); MAX_PLY],\n    /// Lazy SMP'),
    ('            null_idx: 0,\n', '            null_idx: 0,\n            #[cfg(feature = "shared")]\n            null_undo: [(0, None, 0, 0); MAX_PLY],\n'),
])
p = os.path.join(e, 'src/search.rs'); t = open(p).read()  # the root's calls
i = t.index('fn search_root('); j = t.index('pub(crate) fn print_info')
t = t[:i] + t[i:j].replace('-negamax(', '-root_child(') + t[j:]
t += '\n#[cfg(feature = "shared")]\nuse runtime::negamax as root_child;\n#[cfg(not(feature = "shared"))]\nuse negamax as root_child;\n'
open(p, 'w').write(t)
