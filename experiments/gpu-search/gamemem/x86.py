"""gamemem/lab.patch is written for the Mac. Run this in the patched engine source for x86-64: the helpers (assembly for the Mac) go, and the vector
code that orders quiet moves is left to the full continuation history: it read that instead of the small table, and searches differed."""
import re
p='src/coro.rs'; s=open(p).read()
a=s.index('std::arch::global_asm!('); b=s.index('extern "C" { fn lab_switch'); e=s.index('\n',b)
s=s[:a]+'unsafe fn lab_switch(_: *mut *mut u8, _: *mut u8) { unreachable!() }\n#[allow(dead_code)] unsafe extern "C" fn lab_start() { unreachable!() }'+s[e:]
open(p,'w').write(s)
p='src/search.rs'; s=open(p).read()
a='if pawn_slot.is_none() && kernel != Kernel::Scalar {'
if '&& engine.mem.cont < 0 {' not in s:  # lab.patch has had it itself since release 1.1
    assert s.count(a)==1
    open(p,'w').write(s.replace(a,a[:-1]+'&& engine.mem.cont < 0 {'))
