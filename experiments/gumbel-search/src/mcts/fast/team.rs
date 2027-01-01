//! Several threads on one tree laid out for them. Rules as in `FastTree`, and with one
//! thread its searches, simulation for simulation; a simulation under way counts as a
//! visit without a value when the next one chooses.
//!
//! Why another layout: what a visit changes should lie in one cache line a level, and
//! nothing that only is read should lie beside it, for a line that another core has
//! written must be fetched from there (150 to 250 ns on a large server). In `FastTree` a
//! node keeps its own counts, and its parent keeps means and shares made from them: a
//! visit writes two to four lines a level.
//!
//! * The counts of a move (`Stat`, 16 bytes) stand in the parent, four moves to a line
//!   (`hot`), and nowhere else: a node's own are those its parent keeps (the root's are in
//!   the tree). Means and shares are made when they are needed.
//! * `Head`, a line: what is written once or seldom: key, value, moves, and prior and
//!   child of the first four visited moves.
//! * The fifth to eighth visited move have a block of two lines in `more` (counts, then
//!   priors and children, then the places of the larger blocks); the next 8, 16, 32, 64
//!   and 128 a block each. A block never moves, so no count is lost when one is added.
//!
//! Memory: 128 bytes a node as in `FastTree`; for a node with 5 to 8 visited moves 128
//! bytes more (there: 128), up to 16: 320 (256, and the 128 left behind), up to 32: 704
//! (512 and 384). The board, 88 bytes, and the moves with their priors, 6 bytes a move and
//! 20 a position, are as there. What the kept part of the tree was copied from is given
//! back to the system if it is large (`RELEASE`), so a long game needs room for one tree
//! and the kept part, not for two trees.
//!
//! Who may touch what:
//! * `Stat`: visits with flights, go and state are one word, sum and sum of squares another;
//!   both change by atomic steps, or together by one where the machine has words of 16
//!   bytes. Else sums are added before the visit is counted; who reads in
//!   between sees a mean a little off, once. `go` and `state` are also written as bytes.
//! * `state` of a move's `Stat` belongs to the child: `PENDING` while the thread that
//!   made it works out its position and value, `EXPANDING` while one finds its moves,
//!   `LOCKED` while one adds a child or marks a proven move.
//! * `Head`: `key`, `value`, `TERMINAL` and the board are written while the node is
//!   `PENDING`; `n` and the block before `moves`, which is stored last. `seen`, `next`,
//!   `seen_prior` and the places of blocks change under the lock; a move's prior, child
//!   and counts are complete before `seen` counts it.
//! * Blocks of priors, nodes and words in chunks: as in `crew`.
//! * `Seen` has a lock for each 1/1024 of its sets, for writing only: a lock taken to read is written too, and
//!   its line goes from core to core. A reader looks at the key before and after; a writer takes the key away first.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicI8, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::time::Instant;

use super::*;

const PENDING: u8 = 1;
const EXPANDING: u8 = 2;
const LOCKED: u8 = 4;
/// `Head::bits`: a finished game; some visited move is proven.
const TERMINAL: u8 = 1;
const PROVEN: u8 = 2;
/// `Stat::go`: a new child; not known, choose.
const MAKE: u8 = 254;
const ASK: u8 = 255;
const CHUNK: usize = 64;
const WORDS: usize = 1 << 13;
const LOCKS: usize = 1024;
const RANKING: u32 = 1 << 31;
/// Bytes of the old tree from which its memory is given back after a copy.
const RELEASE: usize = 256 << 20;

/// What is counted of a move, or of the root.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
struct Stat {
    visits: u32,
    /// Simulations under way through the move.
    flights: u16,
    /// Where the next simulation goes from the child (as `Node::go` of `FastTree`): the number of a visited move.
    go: u8,
    state: u8,
    sum: f32,
    squares: f32,
}

const NOTHING: Stat = Stat { visits: 0, flights: 0, go: MAKE, state: 0, sum: 0.0, squares: 0.0 };
/// A flight, and a flight that has become a visit, in the word of visits and flights.
const FLIGHT: u64 = 1 << 32;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Head {
    key: u64,
    /// Word of `priors` (0: no moves yet).
    moves: u32,
    /// Word of `more` of the fifth to eighth move's block. Before the moves are known: the capture for `Config::quick`, or 0.
    more: u32,
    value: f32,
    seen_prior: f32,
    /// Prior of the first unvisited move, -1: none, or not known yet.
    next: f32,
    seen: u8,
    n: u8,
    proven: i8,
    bits: u8,
    prior: [f32; 4],
    child: [u32; 4],
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Node {
    head: Head,
    hot: [Stat; 4],
}

const FRESH: Node = Node {
    head: Head { key: 0, moves: 0, more: 0, value: 0.0, seen_prior: 0.0, next: -1.0, seen: 0, n: 0, proven: 0, bits: 0, prior: [0.0; 4], child: [0; 4] },
    hot: [NOTHING; 4],
};
const _: () = assert!(std::mem::size_of::<Stat>() == 16 && std::mem::size_of::<Node>() == 128 && std::mem::offset_of!(Node, hot) == 64 && std::mem::offset_of!(Stat, flights) == 4 && std::mem::size_of::<Entry>() == 16 && std::mem::offset_of!(Entry, value) == 8 && std::mem::offset_of!(Entry, moves) == 12 && std::mem::offset_of!(Stat, sum) == 8);

/// Words of the block for moves `4 << k` to `(8 << k) - 1`. The first one: 16 of counts, 4 priors, 4 children, then the
/// places of the blocks `1..=5`; the others: counts, priors, children.
const fn block_words(k: usize) -> usize {
    if k == 0 { 32 } else { 24 << k }
}

/// Where move `e` is: pointers to its counts, prior and child.
#[derive(Clone, Copy)]
struct Place {
    stat: *mut Stat,
    prior: *mut f32,
    child: *mut u32,
}

struct Trunk {
    nodes: Pool<Node>,
    boards: Pool<chesscore::Position>,
    priors: Pool<u32>,
    more: Pool<u32>,
}

impl Trunk {
    fn new() -> Trunk {
        // SAFETY: plain numbers; `boards` is only read where it was written.
        unsafe { Trunk { nodes: Pool::new(1 << 16), boards: Pool::new(1 << 16), priors: Pool::new(1 << 21), more: Pool::new(1 << 20) } }
    }

    fn set_len(&mut self, [nodes, priors, more]: [usize; 3]) {
        (self.nodes.len, self.boards.len, self.priors.len, self.more.len) = (nodes, nodes, priors, more);
    }

    fn clear(&mut self) {
        self.set_len([0, 16, 0]); // block 0 of `priors` means none
    }

    fn bytes(&self) -> usize {
        self.nodes.len * (std::mem::size_of::<Node>() + std::mem::size_of::<chesscore::Position>()) + 4 * (self.priors.len + self.more.len)
    }

    /// Room for `n` nodes more, and for what that many take on average of the rest (measured: 60 words of priors, 30 of `more`).
    fn reserve(&mut self, n: usize, threads: usize) {
        self.nodes.reserve(n + threads * CHUNK);
        self.boards.reserve(n + threads * CHUNK);
        self.priors.reserve(n * 100 + threads * 2 * WORDS);
        self.more.reserve(n * 100 + threads * 2 * WORDS);
    }
}

struct Shared<'a> {
    cfg: &'a Config,
    batch: u32,
    history: &'a [u64],
    nodes: *mut Node,
    boards: *mut chesscore::Position,
    priors: *mut u32,
    more: *mut u32,
    /// The root's counts; `own`: 1 if one of its visits is its own evaluation.
    root: *mut Stat,
    own: u32,
    seen: *mut [Entry; 4],
    seen_mask: usize,
    seen_locks: Vec<AtomicU8>,
    /// First free place and end of nodes, priors and more.
    free: [AtomicUsize; 3],
    end: [usize; 3],
    tickets: AtomicU32,
    stop: AtomicBool,
    /// A thread ended by a panic: the others must not wait for it.
    dead: AtomicBool,
    start: Instant,
    /// `MCTS_TYIELD=1`: see `crew`.
    yields: bool,
}

// SAFETY: the rules above.
unsafe impl Sync for Shared<'_> {}

/// Sets the flag if its thread panics.
struct Alarm<'a>(&'a AtomicBool);
impl Drop for Alarm<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, SeqCst);
        }
    }
}

#[inline(always)]
unsafe fn word<'a>(p: *mut u32) -> &'a AtomicU32 {
    // SAFETY: aligned and alive (callers).
    unsafe { AtomicU32::from_ptr(p) }
}

#[inline(always)]
unsafe fn byte<'a>(p: *mut u8) -> &'a AtomicU8 {
    // SAFETY: alive (callers).
    unsafe { AtomicU8::from_ptr(p) }
}

#[inline(always)]
unsafe fn get(p: *mut f32) -> f32 {
    // SAFETY: the caller's.
    f32::from_bits(unsafe { word(p.cast()).load(Relaxed) })
}

#[inline(always)]
unsafe fn put(p: *mut f32, x: f32) {
    // SAFETY: the caller's.
    unsafe { word(p.cast()).store(x.to_bits(), Relaxed) }
}

/// Visits, flights, go and state as one word; sum and squares as one. (Little-endian, as all the machines this runs on.)
#[inline(always)]
unsafe fn counts<'a>(s: *mut Stat) -> &'a AtomicU64 {
    // SAFETY: the first eight of sixteen aligned bytes.
    unsafe { AtomicU64::from_ptr(s.cast()) }
}

#[inline(always)]
unsafe fn sums<'a>(s: *mut Stat) -> &'a AtomicU64 {
    // SAFETY: the other eight.
    unsafe { AtomicU64::from_ptr(s.cast::<u64>().add(1)) }
}

/// Visits and flights.
#[inline(always)]
unsafe fn came(s: *mut Stat) -> (u32, u32) {
    // SAFETY: the caller's.
    let w = unsafe { counts(s).load(Relaxed) };
    (w as u32, (w >> 32) as u32 & 0xffff)
}

#[inline(always)]
unsafe fn state<'a>(s: *mut Stat) -> &'a AtomicU8 {
    // SAFETY: the caller's.
    unsafe { byte(&raw mut (*s).state) }
}

#[inline(always)]
unsafe fn go<'a>(s: *mut Stat) -> &'a AtomicU8 {
    // SAFETY: the caller's.
    unsafe { byte(&raw mut (*s).go) }
}

/// `k` flights more.
#[inline(always)]
unsafe fn leave(s: *mut Stat, k: u32) {
    // SAFETY: the caller's; at most 256 a thread, so 16 bits hold them.
    unsafe { counts(s).fetch_add(k as u64 * FLIGHT, Relaxed) };
}

/// `k` flights end without a visit.
#[inline(always)]
unsafe fn forget(s: *mut Stat, k: u32) {
    // SAFETY: the caller's.
    unsafe { counts(s).fetch_sub(k as u64 * FLIGHT, Relaxed) };
}

/// `n` visits more, worth `v` together, `q` their squares, and `k` flights less.
#[inline(always)]
unsafe fn land(s: *mut Stat, n: u32, k: u32, v: f32, q: f32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "cmpxchg16b"))]
    // SAFETY: sixteen aligned bytes; while threads run they are only used as atomics, here as one and
    // elsewhere by 1 to 8 bytes, which the machine puts in one order.
    unsafe {
        let mut old = counts(s).load(Relaxed) as u128 | (sums(s).load(Relaxed) as u128) << 64;
        loop {
            let (a, b) = (f32::from_bits((old >> 64) as u32) + v, f32::from_bits((old >> 96) as u32) + q);
            let new = (old as u64).wrapping_add((n as u64).wrapping_sub(k as u64 * FLIGHT)) as u128 | (a.to_bits() as u128) << 64 | (b.to_bits() as u128) << 96;
            let now = std::arch::x86_64::cmpxchg16b(s.cast(), old, new, SeqCst, Relaxed);
            if now == old {
                return;
            }
            old = now;
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "cmpxchg16b")))]
    // SAFETY: the caller's.
    unsafe {
        let p = sums(s);
        let mut old = p.load(Relaxed);
        loop {
            let (a, b) = (f32::from_bits(old as u32) + v, f32::from_bits((old >> 32) as u32) + q);
            match p.compare_exchange_weak(old, a.to_bits() as u64 | (b.to_bits() as u64) << 32, Relaxed, Relaxed) {
                Ok(_) => break,
                Err(x) => old = x,
            }
        }
        counts(s).fetch_add((n as u64).wrapping_sub(k as u64 * FLIGHT), Release);
    }
}

/// Spin a little, then let others run.
#[inline]
fn pause(spins: &mut u32) {
    *spins += 1;
    if *spins % 64 == 0 {
        std::thread::yield_now();
    } else {
        std::hint::spin_loop();
    }
}

/// The lock of a node, in its `Stat`.
struct Guard<'a>(&'a AtomicU8);
impl Drop for Guard<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.fetch_and(!LOCKED, Release);
    }
}

#[inline(always)]
unsafe fn lock<'a>(s: *mut Stat) -> Guard<'a> {
    // SAFETY: the caller's.
    let l = unsafe { state(s) };
    let mut spins = 0;
    while l.fetch_or(LOCKED, Acquire) & LOCKED != 0 {
        while l.load(Relaxed) & LOCKED != 0 {
            pause(&mut spins);
        }
    }
    Guard(l)
}

struct Spin<'a>(&'a AtomicU8);
impl Drop for Spin<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.store(0, Release);
    }
}

/// Four scores: mean + c * prior / (1 + visits and flights). A move without a visit yet has the mean `new`.
#[inline(always)]
unsafe fn scores(hot: *mut Stat, prior: *mut f32, c: f32, new: f32) -> [f32; 4] {
    #[cfg(all(target_arch = "x86_64", not(feature = "race-check")))]
    // SAFETY: four moves' counts and priors, both at a multiple of 16; other threads may write single words of them: see `crew`.
    unsafe {
        use std::arch::x86_64::*;
        let r = |k: usize| _mm_load_ps(hot.add(k).cast());
        let (mut a, mut b, mut s, mut q) = (r(0), r(1), r(2), r(3));
        _MM_TRANSPOSE4_PS(&mut a, &mut b, &mut s, &mut q);
        let (visits, flights) = (_mm_castps_si128(a), _mm_and_si128(_mm_castps_si128(b), _mm_set1_epi32(0xffff)));
        let none = _mm_castsi128_ps(_mm_cmpeq_epi32(visits, _mm_setzero_si128()));
        let mean = _mm_div_ps(_mm_sub_ps(_mm_setzero_ps(), s), _mm_cvtepi32_ps(visits));
        let mean = _mm_or_ps(_mm_and_ps(none, _mm_set1_ps(new)), _mm_andnot_ps(none, mean));
        let share = _mm_div_ps(_mm_load_ps(prior), _mm_add_ps(_mm_set1_ps(1.0), _mm_cvtepi32_ps(_mm_add_epi32(visits, flights))));
        std::mem::transmute(_mm_add_ps(mean, _mm_mul_ps(_mm_set1_ps(c), share)))
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "race-check")))]
    // SAFETY: as above; NEON is baseline.
    unsafe {
        use std::arch::aarch64::*;
        let r = vld4q_u32(hot.cast());
        let flights = vandq_u32(r.1, vdupq_n_u32(0xffff));
        let mean = vdivq_f32(vsubq_f32(vdupq_n_f32(0.0), vreinterpretq_f32_u32(r.2)), vcvtq_f32_u32(r.0));
        let mean = vbslq_f32(vceqzq_u32(r.0), vdupq_n_f32(new), mean);
        let share = vdivq_f32(vld1q_f32(prior), vaddq_f32(vdupq_n_f32(1.0), vcvtq_f32_u32(vaddq_u32(r.0, flights))));
        std::mem::transmute(vaddq_f32(mean, vmulq_f32(vdupq_n_f32(c), share)))
    }
    #[cfg(any(not(any(target_arch = "x86_64", target_arch = "aarch64")), feature = "race-check"))]
    std::array::from_fn(|k| unsafe {
        // SAFETY: as above, one word at a time.
        let s = hot.add(k);
        let ((visits, flights), sum) = (came(s), f32::from_bits(sums(s).load(Relaxed) as u32));
        let mean = if visits == 0 { new } else { (0.0 - sum) / visits as f32 };
        mean + c * (get(prior.add(k)) / (1.0 + (visits + flights) as f32))
    })
}

/// The highest of `scores` of the first `n` moves of a block of eight or more, and the first move that has it.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(feature = "race-check")))]
#[inline(always)]
unsafe fn best_of_block(hot: *mut Stat, prior: *mut f32, n: usize, c: f32, new: f32) -> (f32, usize) {
    use std::arch::x86_64::*;
    // SAFETY: a block has room for a multiple of eight (of sixteen, if more than eight are visited) moves; as `scores`.
    unsafe {
        let (mut top, mut best) = (f32::NEG_INFINITY, 0usize);
        // (`s`, the scores, and `ids`, whose they are: the higher one, on ties the earlier move)
        let mut take = |s: &[f32], ids: &[i32]| {
            let (mut m, mut at) = (s[0], ids[0]);
            for (&x, &i) in s[1..].iter().zip(&ids[1..]) {
                let up = (x > m) | ((x == m) & (i < at));
                m = if up { x } else { m };
                at = if up { i } else { at };
            }
            (top, best) = if m > top { (m, at as usize) } else { (top, best) };
        };
        let mut k = 0;
        #[cfg(target_feature = "avx512f")]
        if n > 8 {
            // (counts of four moves are a line; turned round, the columns hold moves 0, 4, 8, 12, 1, 5, ...)
            let turn = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
            let (mut max, mut at) = (_mm512_set1_ps(f32::NEG_INFINITY), _mm512_setzero_si512());
            while k < n {
                let l = |j: usize| _mm512_load_ps(hot.add(k + 4 * j).cast());
                let (p, q, r, t) = (l(0), l(1), l(2), l(3));
                let (a, b, d, e) = (_mm512_unpacklo_ps(p, q), _mm512_unpackhi_ps(p, q), _mm512_unpacklo_ps(r, t), _mm512_unpackhi_ps(r, t));
                let pd = |x: __m512| _mm512_castps_pd(x);
                let visits = _mm512_castpd_si512(_mm512_unpacklo_pd(pd(a), pd(d)));
                let flights = _mm512_and_si512(_mm512_castpd_si512(_mm512_unpackhi_pd(pd(a), pd(d))), _mm512_set1_epi32(0xffff));
                let sum = _mm512_castpd_ps(_mm512_unpacklo_pd(pd(b), pd(e)));
                let mean = _mm512_div_ps(_mm512_sub_ps(_mm512_setzero_ps(), sum), _mm512_cvtepi32_ps(visits));
                let mean = _mm512_mask_blend_ps(_mm512_cmpeq_epi32_mask(visits, _mm512_setzero_si512()), mean, _mm512_set1_ps(new));
                let prior = _mm512_permutexvar_ps(turn, _mm512_loadu_ps(prior.add(k)));
                let share = _mm512_div_ps(prior, _mm512_add_ps(_mm512_set1_ps(1.0), _mm512_cvtepi32_ps(_mm512_add_epi32(visits, flights))));
                let s = _mm512_add_ps(mean, _mm512_mul_ps(_mm512_set1_ps(c), share));
                let ids = _mm512_add_epi32(turn, _mm512_set1_epi32(k as i32));
                let more = _mm512_mask_cmp_ps_mask::<_CMP_GT_OQ>(_mm512_cmplt_epi32_mask(ids, _mm512_set1_epi32(n as i32)), s, max);
                max = _mm512_mask_blend_ps(more, max, s);
                at = _mm512_mask_blend_epi32(more, at, ids);
                k += 16;
            }
            let m = _mm512_reduce_max_ps(max);
            let first = _mm512_mask_reduce_min_epi32(_mm512_cmpeq_ps_mask(max, _mm512_set1_ps(m)), at);
            return (m, first as usize);
        }
        let turn = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        let (mut max, mut at) = (_mm256_set1_ps(f32::NEG_INFINITY), _mm256_setzero_si256());
        while k < n {
            let l = |j: usize| _mm256_load_ps(hot.add(k + 2 * j).cast());
            let (p, q, r, t) = (l(0), l(1), l(2), l(3));
            let (a, b, d, e) = (_mm256_unpacklo_ps(p, q), _mm256_unpackhi_ps(p, q), _mm256_unpacklo_ps(r, t), _mm256_unpackhi_ps(r, t));
            let pd = |x: __m256| _mm256_castps_pd(x);
            let visits = _mm256_castpd_si256(_mm256_unpacklo_pd(pd(a), pd(d)));
            let flights = _mm256_and_si256(_mm256_castpd_si256(_mm256_unpackhi_pd(pd(a), pd(d))), _mm256_set1_epi32(0xffff));
            let sum = _mm256_castpd_ps(_mm256_unpacklo_pd(pd(b), pd(e)));
            let mean = _mm256_div_ps(_mm256_sub_ps(_mm256_setzero_ps(), sum), _mm256_cvtepi32_ps(visits));
            let mean = _mm256_blendv_ps(mean, _mm256_set1_ps(new), _mm256_castsi256_ps(_mm256_cmpeq_epi32(visits, _mm256_setzero_si256())));
            let prior = _mm256_permutevar8x32_ps(_mm256_loadu_ps(prior.add(k)), turn);
            let share = _mm256_div_ps(prior, _mm256_add_ps(_mm256_set1_ps(1.0), _mm256_cvtepi32_ps(_mm256_add_epi32(visits, flights))));
            let s = _mm256_add_ps(mean, _mm256_mul_ps(_mm256_set1_ps(c), share));
            let ids = _mm256_add_epi32(turn, _mm256_set1_epi32(k as i32));
            let more = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(s, max), _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(n as i32), ids)));
            max = _mm256_blendv_ps(max, s, more);
            at = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(at), _mm256_castsi256_ps(ids), more));
            k += 8;
        }
        take(&std::mem::transmute::<__m256, [f32; 8]>(max), &std::mem::transmute::<__m256i, [i32; 8]>(at));
        (top, best)
    }
}

impl<'a> Shared<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(cfg: &'a Config, batch: u32, history: &'a [u64], s: &mut Trunk, root: *mut Stat, own: u32, seen: &mut Seen, locks: Vec<AtomicU8>, room: Option<usize>, start: Instant) -> Self {
        Shared {
            cfg,
            batch,
            history,
            nodes: s.nodes.buf.as_mut_ptr(),
            boards: s.boards.buf.as_mut_ptr(),
            priors: s.priors.buf.as_mut_ptr(),
            more: s.more.buf.as_mut_ptr(),
            root,
            own,
            seen: seen.buf.as_mut_ptr(),
            seen_mask: seen.buf.len() - 1,
            seen_locks: if locks.is_empty() { (0..LOCKS).map(|_| AtomicU8::new(0)).collect() } else { locks },
            free: [s.nodes.len, s.priors.len, s.more.len].map(AtomicUsize::new),
            // (a word of `priors` must fit 32 bits)
            end: [s.nodes.buf.len().min(room.unwrap_or(usize::MAX)).min(MAX_NODES), (s.priors.buf.len() - 8).min(u32::MAX as usize), (s.more.buf.len() - 8).min(u32::MAX as usize)],
            tickets: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            dead: AtomicBool::new(false),
            start,
            yields: std::env::var("MCTS_TYIELD").is_ok_and(|v| v == "1"),
        }
    }

    /// The places given out (nodes, words of `priors` and of `more`), and the locks.
    fn end(self) -> ([usize; 3], Vec<AtomicU8>) {
        (self.free.map(AtomicUsize::into_inner), self.seen_locks)
    }

    #[inline(always)]
    fn head(&self, i: usize) -> *mut Head {
        debug_assert!(i < self.end[0]);
        // SAFETY: every index was given out below the end.
        unsafe { &raw mut (*self.nodes.add(i)).head }
    }

    #[inline(always)]
    fn fetch(&self, i: usize) {
        prefetch(self.nodes.wrapping_add(i), 1);
    }

    /// The block `k` (of `block_words`) of a node with more than `4 << k` visited moves, its first counts.
    #[inline(always)]
    unsafe fn block(&self, h: *mut Head, k: usize) -> *mut u32 {
        // SAFETY: the caller's; places are written before `seen` counts a move there.
        unsafe {
            let first = self.more.add(word(&raw mut (*h).more).load(Relaxed) as usize);
            if k == 0 { first } else { self.more.add(word(first.add(23 + k)).load(Relaxed) as usize) }
        }
    }

    /// Where move `e` of node `h` is.
    #[inline(always)]
    unsafe fn place(&self, h: *mut Head, e: usize) -> Place {
        // SAFETY: the caller's: `e` is visited, or its block is there.
        unsafe {
            if e < 4 {
                return Place { stat: h.cast::<Stat>().add(4 + e), prior: (&raw mut (*h).prior).cast::<f32>().add(e), child: (&raw mut (*h).child).cast::<u32>().add(e) };
            }
            let k = e.ilog2() as usize - 2;
            let (cap, at, b) = (4usize << k, e - (4 << k), self.block(h, k));
            Place { stat: b.cast::<Stat>().add(at), prior: b.add(4 * cap + at).cast(), child: b.add(5 * cap + at) }
        }
    }

    /// `Tree::pick_puct_edge` at node `h` whose own counts are `own`: the visited move to follow, or the number of visited
    /// moves for the next new one. `here`: simulations of this thread that have arrived and not gone on, and the node's own evaluation.
    #[inline(always)]
    unsafe fn pick(&self, h: *mut Head, own: *mut Stat, here: u32) -> (usize, usize) {
        let cfg = self.cfg;
        // SAFETY: a node with moves, the rules at the top of this file.
        unsafe {
            let seen = byte(&raw mut (*h).seen).load(Acquire) as usize;
            let (visits, flights) = came(own);
            let gone = (visits + flights).saturating_sub(here);
            let spread = if cfg.vspread > 0.0 {
                let s = sums(own).load(Relaxed);
                spread_factor(cfg, visits, f32::from_bits(s as u32), f32::from_bits((s >> 32) as u32))
            } else {
                1.0
            };
            let mut c = cfg.cpuct;
            if cfg.cgrow != 0.0 {
                c += cfg.cgrow * (1.0 + gone as f32 / cfg.cbase).ln();
            }
            let c = c * spread * (gone.max(1) as f32).sqrt();
            let fpu = (*h).value - cfg.fpu * get(&raw mut (*h).seen_prior).sqrt();
            let marked = byte(&raw mut (*h).bits).load(Relaxed) & PROVEN != 0;
            // the highest of each lane and the first move that has it
            let (mut max, mut at) = ([f32::NEG_INFINITY; 4], [0u32; 4]);
            // four moves from move `m` on, `n` of them visited; a move that wins at once is the result
            let mut four = |p: Place, m: usize, n: usize| -> Option<usize> {
                let mut s = scores(p.stat, p.prior, c, fpu);
                if n < 4 {
                    s[n..].fill(f32::NEG_INFINITY);
                }
                if marked {
                    for (l, s) in s[..n.min(4)].iter_mut().enumerate() {
                        match word(p.child.add(l)).load(Relaxed) & !INDEX {
                            LOST => return Some(m + l),
                            WON => *s -= 1e9,
                            _ => {}
                        }
                    }
                }
                for l in 0..4 {
                    let more = s[l] > max[l];
                    max[l] = if more { s[l] } else { max[l] };
                    at[l] = if more { (m + l) as u32 } else { at[l] };
                }
                None
            };
            if seen > 0 {
                if let Some(e) = four(self.place(h, 0), 0, seen) {
                    return (e, seen);
                }
            }
            // (then the moves lie together in blocks of 4, 8, 16, ...)
            let mut from = 4;
            #[allow(unused_mut)]
            let mut wide = (f32::NEG_INFINITY, 0usize);
            while from < seen {
                let p = self.place(h, from);
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(feature = "race-check")))]
                if from > 4 && !marked {
                    let b = best_of_block(p.stat, p.prior, from.min(seen - from), c, fpu);
                    wide = if b.0 > wide.0 { (b.0, from + b.1) } else { wide };
                    from *= 2;
                    continue;
                }
                let mut g = 0;
                while g < from && from + g < seen {
                    if let Some(e) = four(Place { stat: p.stat.add(g), prior: p.prior.add(g), child: p.child.add(g) }, from + g, seen - from - g) {
                        return (e, seen);
                    }
                    g += 4;
                }
                from *= 2;
            }
            for w in [2, 1] {
                for l in 0..w {
                    let up = (max[l + w] > max[l]) | ((max[l + w] == max[l]) & (at[l + w] < at[l]));
                    max[l] = if up { max[l + w] } else { max[l] };
                    at[l] = if up { at[l + w] } else { at[l] };
                }
            }
            let (top, mut best) = if wide.0 > max[0] { wide } else { (max[0], at[0] as usize) };
            if seen < (*h).n as usize && fpu + c * get(&raw mut (*h).next) > top {
                best = seen;
            }
            (best, seen)
        }
    }

    /// Finds where the next simulation goes from a node with moves, and loads what it needs there: while all of it is at hand.
    #[inline(always)]
    unsafe fn plan(&self, i: usize, own: *mut Stat, here: u32) {
        // SAFETY: the caller's.
        unsafe {
            let h = self.head(i);
            let (e, seen) = self.pick(h, own, here);
            let (way, next, few) = if e < seen {
                let p = self.place(h, e);
                (e as u8, (word(p.child).load(Relaxed) & INDEX) as usize, came(p.stat).0 <= 4)
            } else {
                (MAKE, i, true)
            };
            self.fetch(next);
            if few {
                prefetch(self.boards.wrapping_add(next), 1);
            }
            go(own).store(way, Relaxed);
        }
    }

    /// Key, and value with moves as one word, of a place in the set of `key`.
    #[inline(always)]
    fn entry(&self, key: u64, k: usize) -> (&'a AtomicU64, &'a AtomicU64) {
        // SAFETY: below the table's size (a power of two); 16 bytes at a multiple of 8 (checked below), only used as atomics while threads run.
        unsafe {
            let e = self.seen.add(key as usize & self.seen_mask).cast::<Entry>().add(k);
            (AtomicU64::from_ptr(&raw mut (*e).key), AtomicU64::from_ptr((&raw mut (*e).value).cast()))
        }
    }

    fn known(&self, key: u64) -> Option<(f32, u32)> {
        (0..4).find_map(|k| {
            let (name, what) = self.entry(key, k);
            if name.load(Acquire) != key {
                return None;
            }
            let w = what.load(Acquire);
            (name.load(Relaxed) == key).then_some((f32::from_bits(w as u32), (w >> 32) as u32))
        })
    }

    /// The lock of the set of `key`, for writing.
    fn hold(&self, key: u64) -> Spin<'_> {
        let l = &self.seen_locks[(key as usize & self.seen_mask) % LOCKS];
        let mut spins = 0;
        while l.swap(1, Acquire) != 0 {
            while l.load(Relaxed) != 0 {
                pause(&mut spins);
            }
        }
        Spin(l)
    }

    /// Whether the position is in the table; it gets the block if that is not 0. The caller holds the set.
    fn found(&self, key: u64, moves: u32) -> bool {
        (0..4).any(|k| {
            let (name, what) = self.entry(key, k);
            if name.load(Relaxed) != key {
                return false;
            }
            if moves != 0 {
                // (what the block holds must be out before its place)
                what.store(what.load(Relaxed) & 0xffff_ffff | (moves as u64) << 32, Release);
            }
            true
        })
    }

    /// Value and block of a position, in place of what is there or as the newest.
    fn remember(&self, key: u64, value: f32, moves: u32) {
        let _g = self.hold(key);
        if self.found(key, moves) {
            return;
        }
        let put = |k: usize, name: u64, what: u64| {
            let e = self.entry(key, k);
            e.0.store(0, Relaxed);
            e.1.store(what, Release);
            e.0.store(name, Release);
        };
        for k in (1..4).rev() {
            let (name, what) = self.entry(key, k - 1);
            put(k, name.load(Relaxed), what.load(Relaxed));
        }
        put(0, key, value.to_bits() as u64 | (moves as u64) << 32);
    }

    /// Whether `block` is one of this position. (`Seen` gives only blocks that
    /// were there before the threads started, or complete ones: its lock orders the writes.)
    fn is_block_of(&self, block: u32, key: u64) -> bool {
        let b = block as usize;
        // SAFETY: below the end; those two words are atomics while threads run.
        b >= 16 && b + HEAD <= self.end[1] && unsafe { word(self.priors.add(b)).load(Relaxed) == key as u32 && word(self.priors.add(b + 1)).load(Relaxed) == (key >> 32) as u32 }
    }

    /// Puts the moves of a block in order up to number `k`, by one thread at a time for each block.
    fn rank(&self, block: u32, k: usize) {
        // SAFETY: a complete block; its places from the count on are ours with the lock bit set.
        unsafe {
            let b = self.priors.add(block as usize);
            let head = word(b.add(2));
            let mut spins = 0;
            loop {
                let w = head.load(Acquire);
                if k < (w >> 16 & 0x7fff) as usize {
                    return;
                }
                if w & RANKING == 0 && head.compare_exchange_weak(w, w | RANKING, Acquire, Relaxed).is_ok() {
                    let n = (w & 0xffff) as usize;
                    let done = rank_words(b, n, (w >> 16) as usize, k);
                    head.store((n | done << 16) as u32, Release);
                    return;
                }
                pause(&mut spins);
            }
        }
    }

    /// Move and prior number `k` of a block, once ranked.
    #[inline(always)]
    fn move_at(&self, block: u32, n: usize, k: usize) -> (Move, f32) {
        // SAFETY: `k < n`, and a ranked place is not written any more.
        unsafe {
            let p = self.priors.add(block as usize + HEAD);
            (*(p.add(n) as *const Move).add(k), f32::from_bits(*p.add(k)))
        }
    }

    /// Move `e` of node `i` is proven for its child's side (-1 lost, 1 won): marks it; the result is what that proves the node to be.
    #[cold]
    unsafe fn mark(&self, i: usize, own: *mut Stat, e: usize, proven: i8) -> i8 {
        // SAFETY: the rules at the top of this file.
        unsafe {
            let _g = lock(own);
            let h = self.head(i);
            let x = word(self.place(h, e).child);
            x.store(x.load(Relaxed) & INDEX | if proven == -1 { LOST } else { WON }, Relaxed);
            let bits = byte(&raw mut (*h).bits);
            bits.store(bits.load(Relaxed) | PROVEN, Relaxed);
            let known = AtomicI8::from_ptr(&raw mut (*h).proven);
            let now = if known.load(Relaxed) != 0 {
                0
            } else if proven == -1 {
                1
            } else if (*h).seen == (*h).n && (0..(*h).n as usize).all(|x| word(self.place(h, x).child).load(Relaxed) & !INDEX == WON) {
                -1
            } else {
                0
            };
            if now != 0 {
                known.store(now, Relaxed);
            }
            now
        }
    }
}

/// `n` places from the thread's own chunk, or a new chunk of them. `None`: the buffer is used up.
fn take(own: &mut Range<usize>, t: &Shared, which: usize, chunk: usize, n: usize, fresh: impl Fn(Range<usize>)) -> Option<usize> {
    if own.len() < n {
        let size = chunk.max(n);
        let at = t.free[which].fetch_add(size, Relaxed);
        if at + size > t.end[which] {
            t.free[which].fetch_sub(size, Relaxed);
            return None;
        }
        *own = at..at + size;
        fresh(own.clone());
    }
    own.start += n;
    Some(own.start - n)
}

/// A step of a simulation: from node `i` by move `e`, whose counts are `stat`, to node `c`.
#[derive(Clone, Copy)]
struct Step {
    i: u32,
    e: u32,
    c: u32,
    stat: *mut Stat,
}

struct Worker<'a> {
    t: &'a Shared<'a>,
    eval: &'a dyn Evaluator,
    nodes: Range<usize>,
    priors: Range<usize>,
    more: Range<usize>,
    /// The way to `base`, where the simulations of a batch start, and the counts of `base`.
    stem: Vec<Step>,
    base: usize,
    base_stat: *mut Stat,
    /// From there on, and the keys of both.
    path: Vec<Step>,
    keys: Vec<u64>,
    /// Of the batch: its size, the simulations done, the sum of their values for `base`, their
    /// squares, and whether they proved it.
    k: u32,
    done: u32,
    sum: f32,
    squares: f32,
    proven: i8,
    count: Counts,
}

impl<'a> Worker<'a> {
    fn new(t: &'a Shared<'a>, eval: &'a dyn Evaluator) -> Self {
        Worker { t, eval, nodes: 0..0, priors: 0..0, more: 0..0, stem: Vec::new(), base: 0, base_stat: t.root, path: Vec::new(), keys: Vec::new(), k: 0, done: 0, sum: 0.0, squares: 0.0, proven: 0, count: Counts::default() }
    }

    fn new_node(&mut self) -> Option<usize> {
        let t = self.t;
        // (a place never used must read as a node without moves)
        take(&mut self.nodes, t, 0, CHUNK, 1, |r| r.for_each(|i| unsafe { (*t.head(i)).moves = 0 }))
    }

    /// Room for move `e` of node `h`: a new block if it is the first of one. The caller has the node's lock, or the node.
    #[inline(always)]
    unsafe fn room(&mut self, h: *mut Head, e: usize) -> bool {
        if e < 4 || !e.is_power_of_two() {
            return true;
        }
        let t = self.t;
        let k = e.ilog2() as usize - 2;
        let Some(b) = take(&mut self.more, t, 2, WORDS, block_words(k).next_multiple_of(16), |_| ()) else { return false };
        // SAFETY: the caller's; the place is not read before `seen` counts a move there.
        unsafe {
            if k == 0 {
                word(&raw mut (*h).more).store(b as u32, Relaxed);
            } else {
                word(t.block(h, 0).add(23 + k)).store(b as u32, Relaxed);
            }
        }
        true
    }

    /// Child `c` with `prior` becomes visited move `e` of node `h`, one simulation under way to it. As for `room`.
    #[inline(always)]
    unsafe fn append(&mut self, h: *mut Head, e: usize, prior: f32, c: usize) -> *mut Stat {
        // SAFETY: the caller's; `seen` is stored last.
        unsafe {
            (*self.t.nodes.add(c)).head = FRESH.head;
            let p = self.t.place(h, e);
            counts(p.stat).store(FLIGHT | (MAKE as u64) << 48 | (PENDING as u64) << 56, Relaxed);
            sums(p.stat).store(0, Relaxed);
            put(p.prior, prior);
            word(p.child).store(c as u32, Relaxed);
            byte(&raw mut (*h).seen).store(e as u8 + 1, Release);
            p.stat
        }
    }

    /// Gives node `i` its moves: false if there is no room. This thread is the one expanding it.
    fn expand(&mut self, i: usize, own: *mut Stat) -> bool {
        let t = self.t;
        let h = t.head(i);
        // SAFETY: nobody reads what is written before `moves` is there.
        unsafe {
            let key = (*h).key;
            let known = t.known(key).map_or(0, |e| e.1);
            let (block, count) = if t.is_block_of(known, key) {
                (known, (word(t.priors.add(known as usize + 2)).load(Relaxed) & 0xffff) as usize)
            } else {
                self.count.policies += 1;
                let mut priors = [0f32; 256];
                let legal = priors_of(t.cfg, &*t.boards.add(i), self.eval, &mut priors);
                let count = legal.len();
                let Some(at) = take(&mut self.priors, t, 1, WORDS, Space::words(count) + 8, |_| ()) else { return false };
                let b = t.priors.add(at);
                word(b.add(2)).store(count as u32, Relaxed);
                (*b.add(3), *b.add(4)) = (0, i as u32);
                std::ptr::copy_nonoverlapping(priors.as_ptr() as *const u32, b.add(HEAD), count);
                std::ptr::copy_nonoverlapping(legal.as_ptr(), b.add(HEAD + count) as *mut Move, count);
                word(b).store(key as u32, Relaxed);
                word(b.add(1)).store((key >> 32) as u32, Relaxed);
                t.remember(key, (*h).value, at as u32);
                (at as u32, count)
            };
            // (a node that went to its capture first has a child, whose thread may be on its way back)
            let _g = ((*h).seen > 0).then(|| lock(own));
            let block = if (*h).seen > 0 {
                let Some(b) = self.settle(h, i, block, count) else { return false };
                go(own).store(ASK, Relaxed);
                b
            } else {
                block
            };
            (*h).n = count as u8;
            let k = (*h).seen as usize;
            let next = if k < count {
                t.rank(block, k);
                t.move_at(block, count, k).1
            } else {
                -1.0
            };
            put(&raw mut (*h).next, next);
            // (until now it held the capture)
            word(&raw mut (*h).more).store(0, Relaxed);
            word(&raw mut (*h).moves).store(block, Release);
        }
        true
    }

    /// The capture that node `h` went to first takes the first place, in a block of its own if
    /// it is not the best move. The caller expands the node and has its lock.
    #[cold]
    unsafe fn settle(&mut self, h: *mut Head, i: usize, from: u32, count: usize) -> Option<u32> {
        let t = self.t;
        // SAFETY: a complete block of `count` moves; the lock bit keeps `rank` away while it is read.
        unsafe {
            if count > 1 {
                t.rank(from, 1);
            }
            let quick = move_of((*h).more);
            let head = word(t.priors.add(from as usize + 2));
            let mut spins = 0;
            while head.fetch_or(RANKING, Acquire) & RANKING != 0 {
                pause(&mut spins);
            }
            let old = t.priors.add(from as usize + HEAD);
            let at = (0..count).find(|&k| Some(*(old.add(count) as *const Move).add(k)) == quick).expect("the capture is a legal move");
            let to = if at == 0 { Some(from as usize) } else { take(&mut self.priors, t, 1, WORDS, Space::words(count) + 8, |_| ()) };
            if let (Some(to), true) = (to, at > 0) {
                let b = t.priors.add(to);
                std::ptr::copy_nonoverlapping(old, b.add(HEAD), Space::words(count) - HEAD);
                word(b.add(2)).store((count | 1 << 16) as u32, Relaxed);
                (*b.add(3), *b.add(4)) = (0, i as u32);
                std::ptr::swap(b.add(HEAD), b.add(HEAD + at));
                let m = b.add(HEAD + count) as *mut Move;
                std::ptr::swap(m, m.add(at));
                word(b).store((*h).key as u32, Relaxed);
                word(b.add(1)).store(((*h).key >> 32) as u32, Relaxed);
            }
            head.fetch_and(!RANKING, Release);
            let to = to?;
            let prior = f32::from_bits(*t.priors.add(to + HEAD));
            put(&raw mut (*h).prior as *mut f32, prior);
            put(&raw mut (*h).seen_prior, prior);
            Some(to as u32)
        }
    }

    /// The first visit of node `i` below itself goes to its capture without the policy
    /// (`FastTree::quick`): makes the child. This thread is the one expanding `i`.
    fn quick(&mut self, i: usize) -> Option<(usize, *mut Stat, Move)> {
        let t = self.t;
        let h = t.head(i);
        // SAFETY: the rules at the top of this file; nobody else adds a child to a node without moves.
        unsafe {
            let (Some(mv), true) = (move_of((*h).more), (*h).seen == 0 && i != 0) else { return None };
            if t.is_block_of(t.known((*h).key).map_or(0, |e| e.1), (*h).key) {
                return None;
            }
            let c = self.new_node()?;
            Some((c, self.append(h, 0, 0.0, c), mv))
        }
    }

    /// Wait until node `i` has its value, and its moves if it is not terminal. False: give up.
    /// Or it goes to its capture without them: then `first` is the new child.
    fn arrive(&mut self, i: usize, own: *mut Stat, first: &mut Option<(usize, *mut Stat, Move)>) -> bool {
        let t = self.t;
        let (mut spins, mut since) = (0u32, None);
        // SAFETY: `moves` is an atomic while threads run; `TERMINAL` is read after `state`.
        let ok = unsafe {
            let (state, h) = (state(own), t.head(i));
            loop {
                if state.load(Acquire) & (PENDING | EXPANDING) == 0 {
                    if word(&raw mut (*h).moves).load(Acquire) != 0 || (*h).bits & TERMINAL != 0 {
                        break true;
                    }
                    if state.fetch_or(EXPANDING, Acquire) & EXPANDING == 0 {
                        // (somebody may have been here in between)
                        let ok = word(&raw mut (*h).moves).load(Acquire) != 0 || {
                            *first = self.quick(i);
                            first.is_some() || self.expand(i, own)
                        };
                        state.fetch_and(!EXPANDING, Release);
                        break ok;
                    }
                    continue;
                }
                since.get_or_insert_with(Instant::now);
                if t.dead.load(Relaxed) {
                    break false;
                }
                pause(&mut spins);
            }
        };
        if let Some(s) = since {
            self.count.waits += 1;
            self.count.wait_ns += s.elapsed().as_nanos() as u64;
        }
        ok
    }

    /// One simulation. `None`: no room or a dead thread; else whether a leaf was evaluated.
    fn simulate(&mut self) -> Option<bool> {
        let t = self.t;
        self.path.clear();
        self.keys.truncate(self.stem.len());
        let (mut i, mut own) = (self.base, self.base_stat);
        loop {
            let mut first = None;
            if !self.arrive(i, own, &mut first) {
                self.undo();
                return None;
            }
            let h = t.head(i);
            // SAFETY: the rules at the top of this file.
            unsafe {
                if (*h).bits & TERMINAL != 0 {
                    self.backup((*h).value);
                    return Some(false);
                }
                self.keys.push((*h).key);
                let (c, stat, mv) = if let Some(f) = first {
                    self.path.push(Step { i: i as u32, e: 0, c: f.0 as u32, stat: f.1 });
                    f
                } else {
                    // what the last one that was here found
                    let way = go(own).load(Relaxed);
                    let mut e = way as usize;
                    if way != ASK {
                        go(own).store(ASK, Relaxed);
                    }
                    if way >= MAKE || self.busy(t.place(h, e).stat) {
                        e = t.pick(h, own, self.here(i)).0;
                    }
                    if e < byte(&raw mut (*h).seen).load(Acquire) as usize {
                        let p = t.place(h, e);
                        let c = (word(p.child).load(Relaxed) & INDEX) as usize;
                        t.fetch(c);
                        leave(p.stat, 1);
                        self.path.push(Step { i: i as u32, e: e as u32, c: c as u32, stat: p.stat });
                        (i, own) = (c, p.stat);
                        continue;
                    }
                    // a new child
                    let guard = lock(own);
                    if (*h).seen as usize != e {
                        self.count.again += 1;
                        self.keys.pop();
                        continue;
                    }
                    let Some(c) = self.room(h, e).then(|| self.new_node()).flatten() else {
                        drop(guard);
                        self.undo();
                        return None;
                    };
                    let (block, n) = ((*h).moves, (*h).n as usize);
                    let (mv, prior) = t.move_at(block, n, e);
                    let next = if e + 1 < n {
                        t.rank(block, e + 1);
                        t.move_at(block, n, e + 1).1
                    } else {
                        -1.0
                    };
                    put(&raw mut (*h).seen_prior, (*h).seen_prior + prior);
                    put(&raw mut (*h).next, next);
                    let stat = self.append(h, e, prior, c);
                    drop(guard);
                    self.path.push(Step { i: i as u32, e: e as u32, c: c as u32, stat });
                    (c, stat, mv)
                };
                let open = self.fill(c, stat, (*t.boards.add(i)).play(mv));
                self.backup((*t.head(c)).value);
                return Some(open);
            }
        }
    }

    /// Of the visits and flights of node `i` on the way, those that have not gone on to a child:
    /// this thread's own, and the node's own evaluation.
    #[inline(always)]
    fn here(&self, i: usize) -> u32 {
        if self.path.is_empty() { self.k - self.done + if i == 0 { self.t.own } else { 1 } } else { 2 }
    }

    /// Whether other threads are at work on a move with few visits: two that go there side by side would go on together and soon wait
    /// for each other, so a thread does not follow an old plan there.
    #[inline(always)]
    unsafe fn busy(&self, s: *mut Stat) -> bool {
        // SAFETY: the caller's.
        let (visits, flights) = unsafe { came(s) };
        flights > 0 && visits + flights <= 64
    }

    /// Position and value of the new node `c`; true if it is no finished game.
    unsafe fn fill(&mut self, c: usize, stat: *mut Stat, board: chesscore::Position) -> bool {
        let t = self.t;
        if t.yields {
            std::thread::yield_now();
        }
        let key = board.hash();
        prefetch(t.seen.wrapping_add(key as usize & t.seen_mask), 1);
        let repeated = t.history.contains(&key) || self.keys.contains(&key);
        let known = t.known(key);
        let stuck = known.is_none() && !board.has_legal_move();
        let terminal = stuck || repeated || board.halfmove_clock() >= 100 || board.insufficient_material();
        let mut quick = None;
        let value = if terminal {
            if stuck { terminal_value(&Board::from_core_plain(board)) } else { 0.0 }
        } else if let Some((v, _)) = known {
            v.clamp(-1.0, 1.0)
        } else {
            self.count.values += 1;
            let v = self.eval.evaluate(&Board::from_core_plain(board), &[]).value;
            t.remember(key, v, 0);
            if t.cfg.quick > 0 {
                quick = self.eval.first_capture().filter(|c| c.1 >= t.cfg.quick).map(|c| c.0);
            }
            v.clamp(-1.0, 1.0)
        };
        self.count.evals += !terminal as u64;
        // SAFETY: nobody else touches this part of a pending node.
        unsafe {
            t.boards.add(c).write(board);
            let h = t.head(c);
            ((*h).key, (*h).value, (*h).bits, (*h).more) = (key, value, if terminal { TERMINAL } else { 0 }, word_of(quick));
            (*h).proven = if terminal && value <= -1.0 { -1 } else { 0 };
            state(stat).fetch_and(!PENDING, Release);
        }
        !terminal
    }

    /// The simulation along `path` is worth `v` for the side to move at its end. What lies above
    /// `base` hears of it in `finish`.
    fn backup(&mut self, mut v: f32) {
        let t = self.t;
        // SAFETY: the rules at the top of this file.
        unsafe {
            let last = t.head(self.path.last().map_or(self.base, |p| p.c as usize));
            let mut proven = if (*last).bits & TERMINAL != 0 { (*last).proven } else { 0 };
            for (d, s) in self.path.iter().enumerate().rev() {
                land(s.stat, 1, 1, v, v * v);
                if proven != 0 {
                    proven = t.mark(s.i as usize, if d > 0 { self.path[d - 1].stat } else { self.base_stat }, s.e as usize, proven);
                }
                v = -v;
            }
            land(self.base_stat, 1, 1, v, v * v);
            // (in a loop of its own: read as vectors right after single words in them were written, the
            // counts would have to wait for the cache; and not for a node that went to its capture first)
            let mut own = self.base_stat;
            for (d, s) in self.path.iter().enumerate() {
                if word(&raw mut (*t.head(s.i as usize)).moves).load(Relaxed) != 0 {
                    t.plan(s.i as usize, own, if d > 0 { 1 } else { self.k - self.done - 1 + if s.i == 0 { t.own } else { 1 } });
                }
                own = s.stat;
            }
            (self.done, self.sum, self.squares, self.proven) = (self.done + 1, self.sum + v, self.squares + v * v, proven);
        }
        self.count.depth += (self.stem.len() + self.path.len()) as u64;
    }

    /// The way to a node for `k` simulations, as in `crew`: from the root on as long as the best child has
    /// `batch_at` visits. The nodes on it count all `k` as under way.
    fn climb(&mut self, k: u32) {
        let t = self.t;
        self.stem.clear();
        self.keys.clear();
        (self.base, self.base_stat, self.done, self.sum, self.squares, self.proven) = (0, t.root, 0, 0.0, 0.0, 0);
        self.k = k;
        // SAFETY: the rules at the top of this file; a node with visited moves has all it needs.
        unsafe {
            leave(t.root, k);
            if k < 2 {
                return;
            }
            let (mut i, mut own) = (0, t.root);
            loop {
                let h = t.head(i);
                if word(&raw mut (*h).moves).load(Acquire) == 0 {
                    return;
                }
                let (e, seen) = t.pick(h, own, k + if i == 0 { t.own } else { 1 });
                if e >= seen {
                    return;
                }
                let p = t.place(h, e);
                let x = word(p.child).load(Relaxed);
                let c = (x & INDEX) as usize;
                if x != c as u32 || came(p.stat).0 < t.cfg.batch_at || state(p.stat).load(Acquire) & (PENDING | EXPANDING) != 0 || (*t.head(c)).bits & TERMINAL != 0 {
                    return;
                }
                t.fetch(c);
                leave(p.stat, k);
                go(own).store(ASK, Relaxed);
                self.stem.push(Step { i: i as u32, e: e as u32, c: c as u32, stat: p.stat });
                self.keys.push((*h).key);
                (i, own) = (c, p.stat);
                (self.base, self.base_stat) = (c, own);
            }
        }
    }

    /// Whether the node above `base` would go there again now, with what the batch has found. What `base`
    /// has become counts there already; the nodes above hear of it in `finish`.
    fn stays(&self) -> bool {
        let t = self.t;
        let Some(s) = self.stem.last() else { return false };
        let above = if self.stem.len() > 1 { self.stem[self.stem.len() - 2].stat } else { t.root };
        // SAFETY: the rules at the top of this file.
        unsafe { t.pick(t.head(s.i as usize), above, if s.i == 0 { t.own } else { 1 }).0 == s.e as usize }
    }

    /// The nodes above `base` hear of the simulations there: `k` were announced to them, `done` were made.
    fn finish(&mut self, k: u32) {
        let t = self.t;
        let (n, mut v, mut proven) = (self.done, self.sum, self.proven);
        let less = self.k - n;
        // SAFETY: the rules at the top of this file.
        unsafe {
            for d in (0..self.stem.len()).rev() {
                let s = self.stem[d];
                let above = if d > 0 { self.stem[d - 1].stat } else { t.root };
                if d + 1 < self.stem.len() {
                    land(s.stat, n, k, v, self.squares);
                } else if less > 0 {
                    // (`base` has its own visits already)
                    forget(s.stat, less);
                }
                if proven != 0 {
                    proven = t.mark(s.i as usize, above, s.e as usize, proven);
                }
                go(above).store(ASK, Relaxed);
                v = -v;
            }
            if !self.stem.is_empty() {
                land(t.root, n, k, v, self.squares);
            } else if less > 0 {
                forget(t.root, less);
            }
        }
    }

    /// Takes back a simulation that cannot go on.
    fn undo(&mut self) {
        // SAFETY: as in `backup`.
        self.path.iter().for_each(|s| unsafe { forget(s.stat, 1) });
    }

    fn work(&mut self, me: usize, threads: usize) {
        let t = self.t;
        let (budget, deadline, halt) = (t.cfg.simulations, t.cfg.deadline, t.cfg.halt);
        // One thread looks whether the search is over: it reads the counts of all the root's
        // children, and a line that is read must be fetched back by the next thread to write it.
        let looks = me == 0;
        let batch = t.batch;
        while !t.stop.load(Relaxed) && !t.dead.load(Relaxed) {
            let k = batch.min(budget.saturating_sub(t.tickets.fetch_add(batch, Relaxed)));
            if k < batch {
                t.tickets.fetch_sub(batch - k, Relaxed);
            }
            if k == 0 {
                return;
            }
            self.climb(k);
            let mut more = t.cfg.stay;
            while self.done < self.k {
                let Some(evaluated) = self.simulate() else {
                    t.stop.store(true, Relaxed);
                    break;
                };
                self.count.sims += 1;
                let sims = self.count.sims;
                if deadline.is_some_and(|d| sims % 16 == 0 && Instant::now() >= d) || sims % 64 == 0 && halt.is_some_and(|d| Instant::now() >= d) {
                    t.stop.store(true, Relaxed);
                }
                if looks && sims % 64 == 0 && (evaluated || threads > 1) && self.over(threads) {
                    t.stop.store(true, Relaxed);
                }
                if self.proven != 0 || t.stop.load(Relaxed) {
                    break;
                }
                if self.done == self.k && more > 0 && self.stays() {
                    let k = batch.min(budget.saturating_sub(t.tickets.fetch_add(batch, Relaxed)));
                    if k < batch {
                        t.tickets.fetch_sub(batch - k, Relaxed);
                    }
                    // SAFETY: counts of a node of the tree.
                    unsafe { leave(self.base_stat, k) };
                    (self.k, more) = (self.k + k, more - 1);
                }
            }
            self.finish(k);
            if self.done < self.k {
                t.tickets.fetch_sub(self.k - self.done, Relaxed);
            }
        }
    }

    /// `FastTree::decided`, or the root is proven.
    fn over(&self, threads: usize) -> bool {
        let t = self.t;
        // SAFETY: the rules at the top of this file.
        unsafe {
            let h = t.head(0);
            if AtomicI8::from_ptr(&raw mut (*h).proven).load(Relaxed) != 0 && (t.cfg.early_stop || t.cfg.deadline.is_some()) {
                return true;
            }
            if !t.cfg.early_stop {
                return false;
            }
            let (mut a, mut b) = (0u32, 0u32);
            for k in 0..byte(&raw mut (*h).seen).load(Acquire) as usize {
                let v = came(t.place(h, k).stat).0;
                if v > a {
                    (b, a) = (a, v);
                } else if v > b {
                    b = v;
                }
            }
            let given = t.tickets.load(Relaxed);
            let left = (threads as u32 * t.batch - 1)
                + match t.cfg.deadline {
                    Some(d) => {
                        let now = Instant::now();
                        let run = now.duration_since(t.start).as_secs_f64().max(1e-6);
                        (given as f64 / run * d.saturating_duration_since(now).as_secs_f64()) as u32
                    }
                    None => t.cfg.simulations.saturating_sub(given),
                };
            a > b.saturating_add((left as f64 * t.cfg.stop_share as f64) as u32)
        }
    }

    /// Node `i` of the tree `from` at a new place, its blocks still the old ones. (Room for all of the old tree was made.)
    fn bring(&mut self, from: &Trunk, i: usize) -> usize {
        let to = self.new_node().expect("room for the kept tree");
        // SAFETY: a place of this thread's own.
        unsafe {
            self.t.nodes.add(to).write(*from.nodes.at(i));
            self.t.boards.add(to).write(*from.boards.at(i));
        }
        to
    }

    /// Blocks and children of node `i`, which has been brought; `todo` gets the children that have some themselves.
    /// `old`: the blocks of priors of `from`, whose word 3 takes the block's new place.
    fn settle_in(&mut self, from: &Trunk, old: *mut u32, i: usize, mut todo: impl FnMut(u32, u32)) {
        let t = self.t;
        // SAFETY: the node is this thread's alone; the old tree does not change but for the blocks'
        // word 3; a block in the new one is complete before its place is given out.
        unsafe {
            let h = t.head(i);
            if (*h).moves != 0 {
                let b = old.add((*h).moves as usize);
                let place = word(b.add(3));
                let mut to = place.load(Acquire);
                if to == 0 {
                    let k = Space::words((*h).n as usize);
                    let at = take(&mut self.priors, t, 1, WORDS, k + 8, |_| ()).expect("room for the kept tree");
                    let new = t.priors.add(at);
                    for x in [0, 1, 2].into_iter().chain(HEAD..k) {
                        *new.add(x) = *b.add(x);
                    }
                    (*new.add(3), *new.add(4)) = (0, i as u32);
                    to = match place.compare_exchange(0, at as u32, AcqRel, Acquire) {
                        Ok(_) => {
                            let _g = t.hold((*h).key);
                            t.found((*h).key, at as u32);
                            at as u32
                        }
                        Err(theirs) => theirs,
                    };
                }
                (*h).moves = to;
            }
            let seen = (*h).seen as usize;
            if seen > 4 {
                let was = from.more.buf.as_ptr().add((*h).more as usize);
                let mut e = 4;
                while e < seen {
                    let k = e.ilog2() as usize - 2;
                    let b = if k == 0 { was } else { from.more.buf.as_ptr().add(*was.add(23 + k) as usize) };
                    assert!(self.room(h, e), "room for the kept tree");
                    // (the places of larger blocks that come along are written anew by `room`)
                    std::ptr::copy_nonoverlapping(b, t.block(h, k), if k == 0 { 24 } else { block_words(k) });
                    e *= 2;
                }
            }
            for e in 0..seen {
                let p = t.place(h, e);
                let c = *p.child;
                let to = self.bring(from, (c & INDEX) as usize);
                *p.child = to as u32 | c & !INDEX;
                let n = t.head(to);
                if (*n).seen > 0 || (*n).moves != 0 {
                    todo((*p.stat).visits, to as u32);
                }
            }
        }
    }
}

/// A move in a word, 0 for none.
#[inline(always)]
fn word_of(m: Option<Move>) -> u32 {
    // SAFETY: a move is two bytes that are never 0, and `None` is 0 (checked below).
    unsafe { std::mem::transmute::<Option<Move>, u16>(m) as u32 }
}

#[inline(always)]
fn move_of(w: u32) -> Option<Move> {
    // SAFETY: only ever a word of `word_of`.
    unsafe { std::mem::transmute::<u16, Option<Move>>(w as u16) }
}
const _: () = assert!(std::mem::size_of::<Option<Move>>() == 2);

/// The tree, its threads and all its memory, kept for the whole game.
pub struct TeamTree {
    cfg: Config,
    s: Trunk,
    /// The other set, empty between moves.
    spare: Trunk,
    /// The root's counts, and 1 if one visit is its own evaluation.
    root: Box<Stat>,
    own: u32,
    seen: Seen,
    gang: gang::Gang,
    locks: Vec<AtomicU8>,
    history: Vec<u64>,
    /// Less room than there would be (tests).
    room: Option<usize>,
    leaf_evals: u32,
    start: Instant,
    /// Of the last search, ms (profiling): copying the kept tree, forgetting where the blocks were, making room, until the last thread has started.
    pub stages: [f64; 4],
}

impl TeamTree {
    /// `seen`: entries of the table of positions, 16 bytes each.
    pub fn with_seen(seen: usize) -> TeamTree {
        let mut s = Trunk::new();
        s.clear();
        TeamTree { cfg: Config::default(), s, spare: Trunk::new(), root: Box::new(NOTHING), own: 0, seen: Seen::new(seen), gang: Default::default(), locks: Vec::new(), history: Vec::new(), room: None, leaf_evals: 0, start: Instant::now(), stages: [0.0; 4] }
    }

    /// Forget the game and the evaluations.
    pub fn clear(&mut self) {
        self.s.clear();
        self.seen.buf.iter_mut().for_each(|b| *b = [Entry { key: 0, value: 0.0, moves: 0 }; 4]);
    }

    pub fn len(&self) -> usize {
        self.s.nodes.len
    }

    pub fn is_empty(&self) -> bool {
        self.s.nodes.len == 0
    }

    pub fn root_visits(&self) -> u32 {
        if self.is_empty() { 0 } else { self.root.visits }
    }

    /// Bytes of the tree.
    pub fn bytes(&self) -> usize {
        self.s.bytes()
    }

    fn shared<'a>(cfg: &'a Config, batch: u32, history: &'a [u64], s: &mut Trunk, root: &mut Stat, own: u32, seen: &mut Seen, locks: &mut Vec<AtomicU8>, room: Option<usize>, start: Instant) -> Shared<'a> {
        Shared::new(cfg, batch, history, s, root, own, seen, std::mem::take(locks), room, start)
    }

    /// The node on two plies below the root with this position and fifty-move clock, with its counts.
    fn find(&mut self, root: &Board) -> Option<(usize, Stat)> {
        if self.is_empty() {
            return None;
        }
        let (key, clock) = (root.hash(), root.halfmove_clock());
        let (s, mut locks) = (&mut self.s, Vec::new());
        let t = Self::shared(&self.cfg, 1, &self.history, s, &mut self.root, 0, &mut self.seen, &mut locks, None, self.start);
        let mut frontier = vec![0usize];
        for _ in 0..2 {
            let mut next = Vec::new();
            for &i in &frontier {
                let h = t.head(i);
                // SAFETY: visited moves; no thread runs.
                next.extend((0..unsafe { (*h).seen } as usize).map(|e| unsafe { let p = t.place(h, e); ((*p.child & INDEX) as usize, *p.stat) }));
            }
            // SAFETY: as above.
            let found = next.iter().find(|&&(c, _)| unsafe { (*t.head(c)).bits & TERMINAL == 0 && (*t.head(c)).key == key && (*t.boards.add(c)).halfmove_clock() == clock });
            if found.is_some() {
                return found.copied();
            }
            frontier = next.into_iter().map(|n| n.0).collect();
        }
        None
    }

    /// Keep what hangs below node `root`, which becomes node 0; the rest goes. The tree is cut into
    /// pieces by visits, and each thread copies one after the other.
    fn reroot(&mut self, root: usize, stat: Stat, threads: usize) {
        let (old, new) = (&mut self.s, &mut self.spare);
        new.clear();
        let more = threads * WORDS * 2;
        new.nodes.reserve(old.nodes.len + threads * CHUNK);
        new.boards.reserve(old.nodes.len + threads * CHUNK);
        // (two threads may copy a block both)
        new.priors.reserve(old.priors.len + old.priors.len / 2 + more);
        new.more.reserve(old.more.len + more);
        let (blocks, old) = (old.priors.buf.as_mut_ptr() as usize, &*old);
        *self.root = stat;
        let t = Self::shared(&self.cfg, 1, &self.history, new, &mut self.root, 1, &mut self.seen, &mut self.locks, None, self.start);
        let idle = Idle;
        let mut first = Worker::new(&t, &idle);
        let top = first.bring(old, root);
        let mut pieces = std::collections::BinaryHeap::from([(stat.visits, top as u32)]);
        let small = stat.visits / (16 * threads as u32);
        while let Some((_, i)) = pieces.peek().copied().filter(|p| threads > 1 && p.0 > small.max(500)) {
            pieces.pop();
            first.settle_in(old, blocks as *mut u32, i as usize, |v, c| pieces.push((v, c)));
        }
        let pieces: Vec<u32> = pieces.into_sorted_vec().into_iter().rev().map(|p| p.1).collect();
        let next = AtomicUsize::new(0);
        let work = |mut w: Worker| {
            let mut todo = Vec::new();
            while let Some(&i) = pieces.get(next.fetch_add(1, Relaxed)) {
                todo.clear();
                todo.push(i);
                let mut at = 0;
                while at < todo.len() {
                    w.settle_in(old, blocks as *mut u32, todo[at] as usize, |_, c| todo.push(c));
                    at += 1;
                }
            }
        };
        if pieces.len() < 8 {
            work(first);
        } else {
            self.gang.run(threads, || work(first), &|_| work(Worker::new(&t, &Idle)));
        }
        let (used, locks) = t.end();
        (self.locks, self.own) = (locks, 1);
        new.set_len(used);
        let large = self.s.bytes() > RELEASE;
        std::mem::swap(&mut self.s, &mut self.spare);
        if large {
            self.spare.nodes.buf.release();
            self.spare.boards.buf.release();
            self.spare.priors.buf.release();
            self.spare.more.buf.release();
        }
    }

    /// A search of `threads` threads, each with an evaluator of its own from `mk`; `reuse`: go on from
    /// the last search if `root` is in its tree. The threads stay for the next search, and with them what the nets keep.
    pub fn search<E: Evaluator>(&mut self, cfg: Config, root: &Board, history: &[u64], mk: &(dyn Fn() -> E + Sync), threads: usize, reuse: bool) -> (SearchReport, Counts) {
        assert!(unsupported(&cfg).is_none() && refuses(&cfg).is_none());
        let first = mk();
        assert!(first.lazy());
        self.start = Instant::now();
        // Blocks move when a tree is kept, or go. `Seen` must not name a place where
        // something else will be: it forgets them all, and `settle_in` enters those kept.
        self.seen.buf.iter_mut().flatten().for_each(|e| e.moves = 0);
        self.stages = [0.0, self.start.elapsed().as_secs_f64() * 1e3, 0.0, 0.0];
        let rules = |c: &Config| [c.cpuct, c.cgrow, c.cbase, c.fpu, c.vspread, c.vref].map(f32::to_bits);
        let same = rules(&self.cfg) == rules(&cfg);
        self.cfg = cfg;
        self.history.clear();
        self.history.extend_from_slice(history);
        self.leaf_evals = 0;
        let clock = Instant::now();
        let kept = if reuse { self.find(root) } else { None };
        if let Some((i, stat)) = kept {
            self.reroot(i, stat, threads);
            self.stages[0] = clock.elapsed().as_secs_f64() * 1e3;
            self.start = Instant::now();
        } else {
            self.s.clear();
        }
        let clock = Instant::now();
        self.s.reserve((self.cfg.simulations as usize).min(8_000_000), threads);
        let batch = if threads > 1 { self.cfg.batch.clamp(1, 256) } else { 1 };
        if kept.is_none() {
            (*self.root, self.own) = (NOTHING, 0);
        } else if !same {
            self.ask_all();
        }
        let t = Self::shared(&self.cfg, batch, &self.history, &mut self.s, &mut self.root, self.own, &mut self.seen, &mut self.locks, self.room, self.start);
        let mut w = Worker::new(&t, &first);
        if kept.is_none() {
            let i = w.new_node().expect("room for a node");
            // SAFETY: the first node; no other thread runs.
            unsafe { (*t.nodes.add(i)) = FRESH };
            self.leaf_evals = w.plant(*root.core()) as u32;
        }
        // SAFETY: no thread runs.
        let over = unsafe { (*t.head(0)).bits & TERMINAL != 0 };
        self.stages[2] = clock.elapsed().as_secs_f64() * 1e3;
        let (clock, started) = (Instant::now(), AtomicU64::new(0));
        let total = std::sync::Mutex::new(Counts::default());
        let work = |me: usize, mut w: Worker| {
            let _alarm = Alarm(&t.dead);
            w.work(me, threads);
            let mut c = total.lock().unwrap();
            c.sims += w.count.sims;
            c.evals += w.count.evals;
            c.depth += w.count.depth;
            c.waits += w.count.waits;
            c.wait_ns += w.count.wait_ns;
            c.again += w.count.again;
            c.values += w.count.values;
            c.policies += w.count.policies;
        };
        if over {
            drop(w);
        } else {
            self.gang.run(threads, || work(0, w), &|me| {
                // also when `mk` panics
                let _alarm = Alarm(&t.dead);
                let eval = mk();
                started.fetch_max(clock.elapsed().as_nanos() as u64, Relaxed);
                work(me, Worker::new(&t, &eval));
            });
        }
        self.stages[3] = started.into_inner() as f64 / 1e6;
        let (used, locks) = t.end();
        self.locks = locks;
        self.s.set_len(used);
        let count = total.into_inner().unwrap();
        self.leaf_evals += count.evals as u32;
        let mut r = self.report();
        r.elapsed_ms = self.start.elapsed().as_secs_f64() * 1000.0;
        (r, count)
    }

    /// Other rules, other ways: no plan holds.
    fn ask_all(&mut self) {
        let mut todo = vec![0usize];
        let mut locks = Vec::new();
        self.root.go = ASK;
        let t = Self::shared(&self.cfg, 1, &self.history, &mut self.s, &mut self.root, 0, &mut self.seen, &mut locks, None, self.start);
        while let Some(i) = todo.pop() {
            let h = t.head(i);
            // SAFETY: visited moves; no thread runs.
            unsafe {
                for e in 0..(*h).seen as usize {
                    let p = t.place(h, e);
                    (*p.stat).go = ASK;
                    todo.push((*p.child & INDEX) as usize);
                }
            }
        }
    }

    /// `Tree::finish` on a tree that has only this root.
    fn report(&mut self) -> SearchReport {
        let mut locks = Vec::new();
        let t = Self::shared(&self.cfg, 1, &self.history, &mut self.s, &mut self.root, 0, &mut self.seen, &mut locks, None, self.start);
        // SAFETY: visited moves; no thread runs.
        let (root, edges) = unsafe {
            let h = t.head(0);
            if (*h).n > 0 {
                t.rank((*h).moves, (*h).n as usize - 1);
            }
            let edges = (0..(*h).n as usize)
                .map(|k| {
                    let (mv, prior) = t.move_at((*h).moves, (*h).n as usize, k);
                    let mut e = OldEdge { mv, prior, visits: 0, value_sum: 0.0, mean: 0.0, pu: prior, child: NO_CHILD, proven: 0, vl: 0 };
                    if k < (*h).seen as usize {
                        let p = t.place(h, k);
                        (e.visits, e.value_sum) = ((*p.stat).visits, 0.0 - (*p.stat).sum);
                        e.proven = match *p.child & !INDEX { LOST => -1, WON => 1, _ => 0 };
                        e.mean = e.value_sum / e.visits.max(1) as f32;
                    }
                    e
                })
                .collect::<Vec<_>>();
            (*h, edges)
        };
        let mut tree = Tree::new(Config { simulations: 0, ..self.cfg.clone() }, &Board::from_core_plain(*self.s.boards.at(0)));
        tree.gumbels = vec![0.0; edges.len()];
        tree.leaf_evals = self.leaf_evals;
        tree.start = self.start;
        if let Some(n) = tree.nodes.first_mut() {
            *n = OldNode { edges, value: root.value, visits: self.root.visits, edge_visits: self.root.visits - self.own, proven: root.proven, vsum: self.root.sum, vsq: self.root.squares, ..std::mem::replace(n, OldNode::empty()) };
        }
        let mut r = tree.finish();
        r.nodes = self.s.nodes.len;
        r
    }
}

impl Worker<'_> {
    /// The root of a new tree, node 0; true if it is no finished game.
    fn plant(&mut self, board: chesscore::Position) -> bool {
        let t = self.t;
        let key = board.hash();
        let known = t.known(key);
        let stuck = known.is_none() && !board.has_legal_move();
        let value = if stuck {
            terminal_value(&Board::from_core_plain(board))
        } else if let Some((v, _)) = known {
            v
        } else {
            let v = self.eval.evaluate(&Board::from_core_plain(board), &[]).value;
            t.remember(key, v, 0);
            v
        };
        // SAFETY: node 0, no other thread runs.
        unsafe {
            t.boards.write(board);
            let h = t.head(0);
            ((*h).key, (*h).value, (*h).bits) = (key, if stuck { value } else { value.clamp(-1.0, 1.0) }, if stuck { TERMINAL } else { 0 });
            (*h).proven = if stuck && value <= -1.0 { -1 } else { 0 };
        }
        !stuck
    }
}

/// For copying: evaluates nothing.
struct Idle;
impl Evaluator for Idle {
    fn evaluate(&self, _: &Board, _: &[Move]) -> super::super::EvalOut {
        unreachable!("a copy evaluates nothing")
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tree_rules::{cfg, noise};
    use super::*;

    const STARTS: [&str; 5] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "8/8/8/4k3/8/3K4/4Q3/8 w - - 90 1",
        "7k/8/8/8/8/8/R7/1R5K w - - 0 1",
    ];

    /// `noise`, with a gaining capture (or some other move) in about every third position.
    struct Captures<E>(E, std::cell::Cell<Option<Move>>);
    impl<E: Evaluator> Evaluator for Captures<E> {
        fn evaluate(&self, b: &Board, m: &[Move]) -> super::super::super::EvalOut {
            let l = b.legal_moves();
            self.1.set((b.hash() % 3 == 0).then(|| l[(b.hash() >> 8) as usize % l.len()]));
            self.0.evaluate(b, m)
        }
        fn policy(&self, b: &Board, m: &[Move]) -> Vec<f32> {
            self.0.policy(b, m)
        }
        fn first_capture(&self) -> Option<(Move, i32)> {
            self.1.get().map(|m| (m, 100))
        }
        fn lazy(&self) -> bool {
            true
        }
    }
    fn captures() -> impl Evaluator {
        Captures(noise(true), Default::default())
    }

    fn tree() -> TeamTree {
        TeamTree::with_seen(1 << 19)
    }

    fn config(sims: u32, early: bool) -> Config {
        Config { vspread: 1.0, vref: 0.25, ptemp: 1.2, fpu: 0.3, cpuct: 1.8, cgrow: 0.5, solver: true, gumbel_scale: 0.0, early_stop: early, ..cfg(sims) }
    }

    fn visits(r: &SearchReport) -> Vec<(String, u32, u32)> {
        r.edges.iter().map(|e| (Board::uci(e.mv), e.visits, e.q_value.to_bits())).collect()
    }

    /// Plays a game, `play` finding each move.
    fn game(fen: &str, plies: usize, mut play: impl FnMut(&Board, &[u64], usize) -> Option<Move>) {
        let (mut board, mut hist) = (Board::from_fen_plain(fen).unwrap(), Vec::new());
        for ply in 0..plies {
            let Some(mv) = play(&board, &hist, ply) else { return };
            hist.push(board.hash());
            board = board.play(mv);
            if board.halfmove_clock() == 0 {
                hist.clear();
            }
            if board.legal_moves().is_empty() {
                return;
            }
        }
    }

    /// Every node's numbers follow from its children's, and nothing is left locked or under way. Gives back
    /// all that is known of each node, the children in the order of their moves.
    fn check(t: &mut TeamTree) -> Vec<[u32; 8]> {
        let (mut out, mut locks) = (Vec::new(), Vec::new());
        let (cfg, len) = (t.cfg.clone(), t.s.nodes.len);
        let own = t.own;
        let s = TeamTree::shared(&cfg, 1, &[], &mut t.s, &mut t.root, own, &mut t.seen, &mut locks, None, Instant::now());
        let mut todo = vec![(0usize, *t.root, own)];
        while let Some((i, d, own)) = todo.pop() {
            // SAFETY: visited moves; no thread runs.
            unsafe {
                let h = s.head(i);
                let n = *h;
                assert_eq!((d.flights, d.state), (0, 0));
                out.push([n.key as u32, d.visits, d.sum.to_bits(), d.squares.to_bits(), n.seen as u32, n.proven as u32, n.next.to_bits(), (*s.boards.add(i)).hash() as u32]);
                let (mut visits, mut sum, mut mass) = (0, 0f64, 0f32);
                for k in 0..n.seen as usize {
                    let p = s.place(h, k);
                    let (prior, child) = (*p.prior, (*p.child & INDEX) as usize);
                    if n.moves == 0 {
                        // went to its capture, no policy yet
                        assert!(prior == 0.0 && n.seen == 1);
                    } else {
                        assert_eq!(prior, s.move_at(n.moves, n.n as usize, k).1);
                        assert!(k < 2 || prior <= s.move_at(n.moves, n.n as usize, k - 1).1);
                    }
                    let mv = if n.moves == 0 { move_of(n.more).unwrap() } else { s.move_at(n.moves, n.n as usize, k).0 };
                    let after = (*s.boards.add(i)).play(mv);
                    assert_eq!((after.hash(), (*s.head(child)).key), ((*s.head(child)).key, (*s.boards.add(child)).hash()));
                    visits += (*p.stat).visits;
                    sum -= (*p.stat).sum as f64;
                    mass += prior;
                    todo.push((child, *p.stat, 1));
                }
                assert!((mass - n.seen_prior).abs() < 1e-4);
                if n.bits & TERMINAL != 0 {
                    assert_eq!(n.seen, 0);
                } else {
                    assert_eq!(d.visits, visits + own);
                    assert!((d.sum as f64 - sum - own as f64 * n.value as f64).abs() < 0.02 * (1.0 + (d.visits as f64).sqrt()), "{} {sum} {}", d.sum, n.value);
                }
            }
        }
        assert!(out.len() <= len);
        out
    }

    /// One thread: the searches of `FastTree`, with the tree kept from move to move.
    #[test]
    fn one_thread_is_the_plain_search() {
        let eval = captures();
        for (fen, quick) in STARTS.into_iter().flat_map(|f| [(f, 0), (f, 100)]) {
            for sims in [60, 700, 5000] {
                let (mut one, mut team) = (FastTree::new(), tree());
                game(fen, if sims > 1000 { 24 } else { 80 }, |board, hist, ply| {
                    // (every eighth move with another exploration: old plans must go)
                    let c = Config { quick, cpuct: if ply % 8 == 7 { 1.3 } else { 1.8 }, ..config(sims, ply % 3 != 0) };
                    let want = one.search(c.clone(), board, hist, &eval, true);
                    let (got, count) = team.search(c, board, hist, &|| captures(), 1, true);
                    assert_eq!(visits(&got), visits(&want), "{fen} {sims} {ply}");
                    assert_eq!(got.leaf_evals, want.leaf_evals);
                    if want.leaf_evals > 1 {
                        assert_eq!(count.sims as usize, one.sims_done());
                        check(&mut team);
                    }
                    want.best_move
                });
            }
        }
    }

    /// Many threads: whole games with the tree kept, all numbers add up, the simulations asked for are done.
    #[test]
    fn numbers_add_up_with_threads() {
        for fen in STARTS {
            for (threads, batch) in [(2, 0), (4, 0), (16, 0), (2, 8), (4, 8), (16, 5)] {
                let quick = 100 * (threads > 2) as i32;
                let mut t = tree();
                game(fen, 30, |board, hist, ply| {
                    let sims = [50, 3000, 20000][ply % 3];
                    let c = Config { batch, batch_at: 40, stay: threads as u32 / 4, quick, ..config(sims, ply % 2 == 0) };
                    let (r, count) = t.search(c, board, hist, &|| captures(), threads, true);
                    if count.sims == 0 {
                        return None;
                    }
                    if ply % 2 == 1 {
                        assert_eq!(count.sims, sims as u64);
                    }
                    check(&mut t);
                    r.best_move
                });
            }
        }
    }

    /// Several threads copy the kept tree as one does.
    #[test]
    fn the_kept_tree_is_the_same() {
        for fen in STARTS[..3].iter() {
            let board = Board::from_fen_plain(fen).unwrap();
            let [a, b] = [1, 7].map(|threads| {
                let mut t = tree();
                let (r, _) = t.search(config(60_000, false), &board, &[], &|| noise(true), 1, true);
                let best = r.edges.iter().max_by_key(|e| e.visits).unwrap();
                let next = board.play(best.mv);
                let (i, stat) = t.find(&next).unwrap();
                t.reroot(i, stat, threads);
                assert!(t.root_visits() > 1_000 && t.root_visits() == best.visits);
                let all = check(&mut t);
                let known = t.seen.buf.iter().flatten().filter(|e| e.moves != 0).count();
                assert!(known > 100, "{known}");
                all
            });
            assert!(a == b, "{fen}");
        }
    }

    /// A panic in one evaluator ends all threads.
    #[test]
    fn a_panic_ends_the_search() {
        struct Bad(AtomicU32);
        impl Evaluator for &Bad {
            fn evaluate(&self, _: &Board, _: &[Move]) -> super::super::super::EvalOut {
                if self.0.fetch_add(1, Relaxed) == 2000 {
                    panic!("on purpose");
                }
                super::super::super::EvalOut { logits: Vec::new(), value: 0.0 }
            }
            fn lazy(&self) -> bool {
                true
            }
        }
        let bad = Bad(Default::default());
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tree().search(config(1_000_000, false), &Board::from_fen_plain(STARTS[0]).unwrap(), &[], &|| &bad, 4, true);
        }));
        assert!(r.is_err());
    }

    /// Too little room ends the search early with a sound tree.
    #[test]
    fn a_full_tree_ends_the_search() {
        for batch in [0, 8] {
            let mut t = tree();
            t.room = Some(20_000);
            let c = Config { batch, batch_at: 40, ..config(200_000, false) };
            let (r, count) = t.search(c, &Board::from_fen_plain(STARTS[1]).unwrap(), &[], &|| noise(true), 4, true);
            assert!(count.sims > 5_000 && count.sims < 200_000 && r.best_move.is_some(), "{count:?}");
            check(&mut t);
        }
    }
}
