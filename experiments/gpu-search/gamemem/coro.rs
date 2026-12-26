#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code, unused))]
//! Coroutines of one thread for the helper experiment (aarch64 macOS only).
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(target_arch = "aarch64")]
std::arch::global_asm!(
    ".globl _lab_switch", ".p2align 2", "_lab_switch:",
    "sub sp, sp, #160",
    "stp x19, x20, [sp]", "stp x21, x22, [sp, #16]", "stp x23, x24, [sp, #32]", "stp x25, x26, [sp, #48]", "stp x27, x28, [sp, #64]", "stp x29, x30, [sp, #80]",
    "stp d8, d9, [sp, #96]", "stp d10, d11, [sp, #112]", "stp d12, d13, [sp, #128]", "stp d14, d15, [sp, #144]",
    "mov x9, sp", "str x9, [x0]", "mov sp, x1",
    "ldp x19, x20, [sp]", "ldp x21, x22, [sp, #16]", "ldp x23, x24, [sp, #32]", "ldp x25, x26, [sp, #48]", "ldp x27, x28, [sp, #64]", "ldp x29, x30, [sp, #80]",
    "ldp d8, d9, [sp, #96]", "ldp d10, d11, [sp, #112]", "ldp d12, d13, [sp, #128]", "ldp d14, d15, [sp, #144]",
    "add sp, sp, #160", "ret",
    ".globl _lab_start", ".p2align 2", "_lab_start:", "mov x0, x19", "bl _lab_entry", "brk #1",
);
#[cfg(target_arch = "aarch64")]
extern "C" { fn lab_switch(from: *mut *mut u8, to: *mut u8); fn lab_start(); }
#[cfg(not(target_arch = "aarch64"))]
unsafe fn lab_switch(_: *mut *mut u8, _: *mut u8) { panic!("helpers= needs aarch64") }
#[cfg(not(target_arch = "aarch64"))]
unsafe extern "C" fn lab_start() {}

const STACK: usize = 4 << 20;
struct Set { sp: Vec<*mut u8>, alive: Vec<bool>, now: usize }
thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static STOP: Cell<bool> = const { Cell::new(false) };
    pub(crate) static MAIN_DEPTH: Cell<i32> = const { Cell::new(0) };
    pub(crate) static HELPED: Cell<u64> = const { Cell::new(0) };
    pub(crate) static STATES: RefCell<Vec<Option<Box<crate::nnue::NnueState>>>> = const { RefCell::new(Vec::new()) };
    static STACKS: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
    static SET: RefCell<Set> = const { RefCell::new(Set { sp: Vec::new(), alive: Vec::new(), now: 0 }) };
}
pub(crate) static TOTAL: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
pub(crate) fn on() -> bool { ON.with(|o| o.get()) }
pub(crate) fn stopping() -> bool { STOP.with(|s| s.get()) }

/// Lets the next coroutine run.
#[inline(never)]
pub(crate) fn pause() {
    let to = SET.with(|s| { let s = s.borrow(); let n = s.sp.len(); (1..=n).map(|k| (s.now + k) % n).find(|i| s.alive[*i]).unwrap() });
    go(to);
}
fn go(to: usize) {
    let (from, sp) = SET.with(|s| {
        let mut s = s.borrow_mut();
        let old = s.now;
        if old == to { return (std::ptr::null_mut(), std::ptr::null_mut()); }
        s.now = to;
        (&mut s.sp[old] as *mut *mut u8, s.sp[to])
    });
    // SAFETY: `sp` was saved by lab_switch, or laid out by `run` for lab_start.
    if !from.is_null() { unsafe { lab_switch(from, sp) } }
}
#[no_mangle]
extern "C" fn lab_entry(job: *mut Box<dyn FnMut()>) -> ! {
    unsafe { (*job)() };
    SET.with(|s| { let mut s = s.borrow_mut(); let n = s.now; s.alive[n] = false; });
    pause();
    unreachable!()
}
/// Runs `main` with the jobs beside it, a node each in turn; when it returns the jobs are told to stop and unwind.
pub(crate) fn run(main: &mut dyn FnMut(), mut jobs: Vec<Box<dyn FnMut()>>) {
    STACKS.with(|s| { let mut s = s.borrow_mut(); while s.len() < jobs.len() { s.push(vec![0u8; STACK]); } });
    let mut sp = vec![std::ptr::null_mut::<u8>()];
    for (i, j) in jobs.iter_mut().enumerate() {
        let top = STACKS.with(|s| { let mut s = s.borrow_mut(); let p = s[i].as_mut_ptr() as usize + STACK; (p & !15) - 160 }) as *mut u64;
        // SAFETY: inside the stack just taken; x19 = job, x30 = lab_start.
        unsafe { std::ptr::write_bytes(top, 0, 20); *top = j as *mut _ as u64; *top.add(11) = lab_start as usize as u64; }
        sp.push(top as *mut u8);
    }
    let n = sp.len();
    SET.with(|s| *s.borrow_mut() = Set { sp, alive: vec![true; n], now: 0 });
    MAIN_DEPTH.with(|m| m.set(0)); STOP.with(|s| s.set(false)); HELPED.with(|h| h.set(0));
    ON.with(|o| o.set(true));
    main();
    STOP.with(|s| s.set(true));
    loop {
        let next = SET.with(|s| { let s = s.borrow(); (1..n).find(|i| s.alive[*i]) });
        match next { Some(i) => go(i), None => break }
    }
    ON.with(|o| o.set(false));
    TOTAL.fetch_add(HELPED.with(|h| h.get()), Relaxed);
}
