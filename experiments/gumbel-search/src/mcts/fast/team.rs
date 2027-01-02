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
//! 24 a position, rounded up to 32, are about as there.
//!
//! Nothing moves. After a move the new root's contents go to node 0, and what does not hang
//! below it falls: a list of topmost nodes (`Purse::fallen`). Whoever needs a node takes one
//! from there, puts its branches on the list instead, and has its place (`salvage`); only then
//! is new memory taken. Blocks of priors count their users, and come back by size. With a limit
//! the branches with the fewest visits fall when nothing is left (`make_room`): their
//! topmost node keeps its visits and value, which its parent counts, and is a leaf again.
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
//! * Blocks of priors belong to all nodes with the position: the best moves are put in front
//!   under a lock bit in the block, and read once counted there.
//! * New memory is handed to the threads in chunks; the buffers never move. A node falls only if no
//!   flight is under way through it, and with the mark `EXPANDING`, in one step. A thread whose flight
//!   has ended may still write a plan (`go`) for a node that fell since, or is another's by now: so a plan
//!   is a hint, and its number is compared with the moves there are.
//! * A block of priors without users is anyone's. Its first words are those of some block for ever,
//!   for places are not divided: who finds it in `Seen` counts himself, then looks at the key again.
//! * `Seen` has a lock for each 1/1024 of its sets, for writing only: a lock taken to read is written too, and
//!   its line goes from core to core. A reader looks at the key before and after; a writer takes the key away first.

use std::ops::Range;
use std::sync::atomic::{fence, AtomicBool, AtomicI64, AtomicI8, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::Mutex;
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
#[derive(Clone, Copy, Debug, Default)]
pub struct Counts {
    pub sims: u64,
    pub evals: u64,
    pub depth: u64,
    pub waits: u64,
    pub wait_ns: u64,
    /// A child was made by another thread meanwhile: chosen again.
    pub again: u64,
    /// Values and policies that had to be computed.
    pub values: u64,
    pub policies: u64,
    /// Under a limit: how often the least visited branches were let fall, and threads that ended the search because nothing could be had even so.
    pub sweeps: u64,
    pub full: u64,
}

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

/// Bytes of a node with its board.
const NODE: usize = std::mem::size_of::<Node>() + std::mem::size_of::<chesscore::Position>();

impl Trunk {
    /// Room for a tree of `limit` bytes.
    fn new(limit: Option<usize>) -> Trunk {
        let [n, p, m] = sizes(limit, NODE, true);
        // SAFETY: plain numbers; `boards` is only read where it was written.
        unsafe {
            if let (Some(a), Some(b), Some(c), Some(d)) = (HugeBuf::reserved(n), HugeBuf::reserved(n), HugeBuf::reserved(p), HugeBuf::reserved(m)) {
                return Trunk { nodes: Pool { buf: a, len: 0 }, boards: Pool { buf: b, len: 0 }, priors: Pool { buf: c, len: 0 }, more: Pool { buf: d, len: 0 } };
            }
            // (these buffers do not grow)
            let [n, p, m] = sizes(limit.or(Some(1 << 30)), NODE, false);
            Trunk { nodes: Pool::new(n), boards: Pool::new(n), priors: Pool::new(p), more: Pool::new(m) }
        }
    }

    fn set_len(&mut self, [nodes, priors, more]: [usize; 3]) {
        (self.nodes.len, self.boards.len, self.priors.len, self.more.len) = (nodes, nodes, priors, more);
    }

    fn clear(&mut self) {
        self.set_len([0, 16, 32]); // block 0 of `priors` means none, and of `more` is all zeros, for who reads a node that is just emptied
    }

    fn bytes(&self) -> usize {
        self.nodes.len * NODE + 4 * (self.priors.len + self.more.len)
    }
}

/// Words of block `k` of `more`, as given out: whole cache lines.
const fn wide_words(k: usize) -> usize {
    block_words(k).next_multiple_of(16)
}
/// The sizes of blocks of `priors` and of `more` are multiples of these; and how many sizes there are.
const UNIT: [usize; 2] = [8, 16];
const SIZES: [usize; 2] = [prior_words(218) / 8 + 1, wide_words(5) / 16 + 1];

/// What may be used again.
#[derive(Default)]
struct Purse {
    /// Ends of the thread's own new memory: nodes, words of `priors`, words of `more`.
    fresh: [Range<usize>; 3],
    /// Blocks of `priors` that nodes have changed for their own (`settle`): others with the position may still want them in this search.
    later: Vec<u32>,
    /// Places of nodes that hold nothing any more.
    slots: Vec<u32>,
    /// Nodes that nothing leads to any more, with all that hangs below them: taken apart when a place is needed (`salvage`).
    fallen: Vec<u32>,
    /// Blocks of `priors` and of `more`, by size.
    blocks: [Vec<Vec<u32>>; 2],
}

impl Purse {
    fn new() -> Purse {
        Purse { blocks: SIZES.map(|n| vec![Vec::new(); n]), ..Default::default() }
    }

    /// All of `o`, but for its new memory.
    fn add(&mut self, o: &mut Purse) {
        self.later.append(&mut o.later);
        self.slots.append(&mut o.slots);
        self.fallen.append(&mut o.fallen);
        self.blocks.iter_mut().flatten().zip(o.blocks.iter_mut().flatten()).for_each(|(a, b)| a.append(b));
    }

    /// What is more than a thread needs for itself goes to `bin`.
    fn share(&mut self, bin: &Mutex<Purse>) {
        let bin = &mut *bin.lock().unwrap();
        for (a, b) in self.blocks.iter_mut().flatten().zip(bin.blocks.iter_mut().flatten()).chain([(&mut self.slots, &mut bin.slots)]) {
            if a.len() > 64 {
                some(a, a.len() - 32, b);
            }
        }
    }

    /// A block of at least `words` words.
    fn has(&self, pool: usize, words: usize) -> bool {
        self.blocks[pool][words / UNIT[pool]..].iter().any(|b| !b.is_empty())
    }
}

/// The last `k` of `from`, or what there is.
fn some(from: &mut Vec<u32>, k: usize, to: &mut Vec<u32>) {
    let at = from.len().saturating_sub(k);
    to.extend(from.drain(at..));
}

/// A number in a cache line of its own.
#[repr(align(128))]
#[derive(Default)]
struct Line(AtomicU32);

/// Makes the number of a thread odd for as long as it looks at what may have been let go (`Shared::wait_for_plans`).
struct Section<'a>(&'a AtomicU32);
impl<'a> Section<'a> {
    #[inline(always)]
    fn new(n: &'a AtomicU32) -> Section<'a> {
        n.store(n.load(Relaxed).wrapping_add(1), Relaxed);
        Section(n)
    }
}
impl Drop for Section<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.store(self.0.load(Relaxed).wrapping_add(1), Release);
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
    /// Bytes of new memory that may still be taken.
    left: AtomicI64,
    /// What any thread may take; and about how many fallen nodes are there.
    bin: Mutex<Purse>,
    fallen: AtomicUsize,
    /// The fallen nodes that each thread takes apart. A lock each, for who has none takes of theirs.
    piles: Vec<Mutex<Vec<u32>>>,
    /// For the one who makes room, and the visits below which a node was last emptied.
    broom: Mutex<()>,
    sweeps: AtomicU32,
    below: &'a AtomicU32,
    /// For each thread a number that is odd while it writes plans for nodes through which its flight has ended (`make_room` waits for those).
    plans: Vec<Line>,
    /// Bytes that only blocks of moves may take: if nodes took all, a block could be had only by emptying many nodes.
    spare: i64,
    /// Blocks let go are also taken out of `Seen`, so that `weld` may use their places for others. From the start under a limit, else when
    /// it is first needed (buffers full): each costs a look into a large table.
    tidy: AtomicBool,
    tickets: AtomicU32,
    stop: AtomicBool,
    /// A thread ended by a panic: the others must not wait for it.
    dead: AtomicBool,
    start: Instant,
    /// `MCTS_TYIELD=1`, for experiments: every simulation lets the other threads run once when it has chosen its leaf and
    /// not yet evaluated it. With many threads on one CPU each then meets the others' unfinished simulations as it would on as many CPUs.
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

/// Whether a node is a finished game. (That does not change, but another bit of the byte does.)
#[inline(always)]
unsafe fn over(h: *mut Head) -> bool {
    // SAFETY: the caller's.
    unsafe { byte(&raw mut (*h).bits).load(Relaxed) & TERMINAL != 0 }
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

/// `k` flights have become visits, worth `v` together, `q` their squares.
#[inline(always)]
unsafe fn land(s: *mut Stat, k: u32, v: f32, q: f32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "cmpxchg16b"))]
    // SAFETY: sixteen aligned bytes; while threads run they are only used as atomics, here as one and
    // elsewhere by 1 to 8 bytes, which the machine puts in one order.
    unsafe {
        let mut old = counts(s).load(Relaxed) as u128 | (sums(s).load(Relaxed) as u128) << 64;
        loop {
            let (a, b) = (f32::from_bits((old >> 64) as u32) + v, f32::from_bits((old >> 96) as u32) + q);
            let new = (old as u64).wrapping_add((k as u64).wrapping_sub(k as u64 * FLIGHT)) as u128 | (a.to_bits() as u128) << 64 | (b.to_bits() as u128) << 96;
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
        counts(s).fetch_add((k as u64).wrapping_sub(k as u64 * FLIGHT), Release);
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
    // SAFETY: four moves' counts and priors, both at a multiple of 16; other threads may write single words of them. That is outside Rust's rules for shared
    // memory but sound on the machines there are: each word is old or new, none is torn (the feature `race-check` reads one at a time).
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

/// The highest of the first `n` of four scores, and the first that has it.
#[inline(always)]
fn first_of(s: [f32; 4], n: usize) -> (f32, usize) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is baseline.
    unsafe {
        use std::arch::x86_64::*;
        let s: __m128 = std::mem::transmute(s);
        let out = _mm_castsi128_ps(_mm_cmplt_epi32(_mm_setr_epi32(0, 1, 2, 3), _mm_set1_epi32(n as i32)));
        // (-infinity where nobody is)
        let s = _mm_or_ps(_mm_and_ps(out, s), _mm_andnot_ps(out, _mm_set1_ps(f32::NEG_INFINITY)));
        let m = _mm_max_ps(s, _mm_movehl_ps(s, s));
        let m = _mm_max_ss(m, _mm_shuffle_ps::<1>(m, m));
        let is = _mm_movemask_ps(_mm_cmpeq_ps(s, _mm_shuffle_ps::<0>(m, m))) as u32;
        (_mm_cvtss_f32(m), (is | 8).trailing_zeros() as usize)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let (mut m, mut at) = (f32::NEG_INFINITY, 0);
        for (l, &x) in s.iter().enumerate() {
            let more = (x > m) & (l < n);
            m = if more { x } else { m };
            at = if more { l } else { at };
        }
        (m, at)
    }
}

impl<'a> Shared<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(cfg: &'a Config, batch: u32, history: &'a [u64], s: &mut Trunk, root: *mut Stat, own: u32, seen: &mut Seen, locks: Vec<AtomicU8>, left: usize, threads: usize, bin: Purse, below: &'a AtomicU32, start: Instant) -> Self {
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
            end: [s.nodes.buf.len().min(MAX_NODES), (s.priors.buf.len() - 8).min(u32::MAX as usize), (s.more.buf.len() - 8).min(u32::MAX as usize)],
            left: AtomicI64::new(left.min(i64::MAX as usize) as i64),
            fallen: AtomicUsize::new(bin.fallen.len()),
            bin: Mutex::new(bin),
            broom: Mutex::new(()),
            sweeps: AtomicU32::new(0),
            below,
            plans: (0..threads).map(|_| Line::default()).collect(),
            piles: (0..threads).map(|_| Mutex::default()).collect(),
            // (the buffer for nodes is as large as the limit)
            spare: if left == usize::MAX { 0 } else { spare(s.nodes.buf.len() * NODE) as i64 },
            tidy: AtomicBool::new(left != usize::MAX),
            tickets: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            dead: AtomicBool::new(false),
            start,
            yields: std::env::var("MCTS_TYIELD").is_ok_and(|v| v == "1"),
        }
    }

    /// The places given out (nodes, words of `priors` and of `more`), the locks, and what may be used again.
    fn end(self) -> ([usize; 3], Vec<AtomicU8>, Purse) {
        (self.free.map(AtomicUsize::into_inner), self.seen_locks, self.bin.into_inner().unwrap_or_else(|e| e.into_inner()))
    }

    /// One more user of `block`, if it is (still) one of this position: its number of moves. A block that nobody uses may be given to
    /// another position, but it keeps its start, so these words are always those of some block.
    fn join(&self, block: u32, key: u64) -> Option<usize> {
        if !self.is_block_of(block, key) {
            return None;
        }
        // SAFETY: inside the buffer, as `is_block_of` says; atomics while threads run.
        unsafe {
            let b = self.priors.add(block as usize);
            let users = word(b.add(3));
            let mut n = users.load(Acquire);
            loop {
                if n == 0 {
                    return None;
                }
                match users.compare_exchange_weak(n, n + 1, AcqRel, Acquire) {
                    Ok(_) => break,
                    Err(x) => n = x,
                }
            }
            // (it may have changed hands before we were counted)
            if self.is_block_of(block, key) {
                Some((word(b.add(2)).load(Acquire) & 0xffff) as usize)
            } else {
                // (then it has a user of its own, but he may have gone too: whoever is last gives it back)
                self.part(block, &mut *self.bin.lock().unwrap());
                None
            }
        }
    }

    /// One user less; the last one puts the block into `purse`.
    unsafe fn part(&self, block: u32, purse: &mut Purse) {
        // SAFETY: a block that the caller is a user of.
        unsafe {
            let b = self.priors.add(block as usize);
            if word(b.add(3)).fetch_sub(1, AcqRel) == 1 {
                // (the place may become part of another block: nobody shall find this one any more)
                if self.tidy.load(Relaxed) {
                    let key = word(b).load(Relaxed) as u64 | (word(b.add(1)).load(Relaxed) as u64) << 32;
                    let _g = self.hold(key);
                    for (name, what) in (0..4).map(|k| self.entry(key, k)) {
                        if name.load(Relaxed) == key && (what.load(Relaxed) >> 32) as u32 == block {
                            what.fetch_and(0xffff_ffff, Relaxed);
                        }
                    }
                }
                // (word 4: the size of the place, which can be more than its moves need)
                purse.blocks[0][(word(b.add(4)).load(Relaxed) & 0xffff) as usize / 8].push(block);
            }
        }
    }

    fn part_later(&self, purse: &mut Purse) {
        while let Some(b) = purse.later.pop() {
            // SAFETY: each stands for one user.
            unsafe { self.part(b, purse) };
        }
    }

    /// The branches of node `h` as roots of fallen trees, and its blocks back. The node is the caller's alone.
    unsafe fn strip(&self, h: *mut Head, purse: &mut Purse) {
        // SAFETY: the caller's.
        unsafe {
            let seen = (*h).seen as usize;
            purse.fallen.extend((0..seen).map(|e| word(self.place(h, e).child).load(Relaxed) & INDEX));
            if seen > 4 {
                let last = (seen - 1).ilog2() as usize - 2;
                (0..=last).rev().for_each(|k| {
                    let b = self.block(h, k).offset_from(self.more) as u32;
                    purse.blocks[1][wide_words(k) / 16].push(b);
                });
            }
            if (*h).moves != 0 {
                self.part((*h).moves, purse);
            }
        }
    }

    /// Empties the child whose counts are `stat`, if nobody is under way through it: it keeps its visits and its value, and gets its moves
    /// again when it is next visited.
    unsafe fn empty(&self, c: usize, stat: *mut Stat, purse: &mut Purse) -> bool {
        // SAFETY: the rules at the top of this file.
        unsafe {
            let w = counts(stat);
            let old = w.load(Relaxed);
            // (no flights, nobody at work on the node: then all of it is ours with the mark `EXPANDING`, for who comes waits for that)
            if old >> 32 & 0xffff != 0 || old >> 56 != 0 || w.compare_exchange(old, old & 0xffff_ffff | (MAKE as u64) << 48 | (EXPANDING as u64) << 56, Acquire, Relaxed).is_err() {
                return false;
            }
            let h = self.head(c);
            self.strip(h, purse);
            byte(&raw mut (*h).seen).store(0, Relaxed);
            word(&raw mut (*h).moves).store(0, Relaxed);
            word(&raw mut (*h).more).store(0, Relaxed);
            put(&raw mut (*h).seen_prior, 0.0);
            put(&raw mut (*h).next, -1.0);
            byte(&raw mut (*h).bits).fetch_and(!PROVEN, Relaxed);
            // (the move that proved it is gone, and the node may become the root; what its parent knows stays)
            AtomicI8::from_ptr(&raw mut (*h).proven).store(0, Relaxed);
            state(stat).fetch_and(!EXPANDING, Release);
            true
        }
    }

    /// Nothing is left, new or used: the branches with the fewest visits go, about a tenth of the tree or more, into the bin. One thread does it, the
    /// others search on for as long as they have something. False: even so nothing could be had.
    #[cold]
    fn make_room(&self, mine: &mut Purse, me: usize, want: Option<(usize, usize)>) -> bool {
        let _one = self.broom.lock().unwrap();
        // What is there can for a moment be all in the hands or on the ways of other threads: that alone must not end a search.
        for _ in 0..1000 {
            // (somebody may have been here in between)
            if self.help(mine, me, true, want) || self.sweep() {
                return true;
            }
            if self.dead.load(Relaxed) || self.stop.load(Relaxed) {
                break;
            }
            std::thread::yield_now();
        }
        false
    }

    /// The work of `make_room`; whether anything fell. (Others may have taken it again before the caller comes for it: then he comes back.)
    fn sweep(&self) -> bool {
        self.sweeps.fetch_add(1, Relaxed);
        let mut got = Purse::new();
        let goal = self.free[0].load(Relaxed) / 10;
        let mut below = self.below.load(Relaxed).max(3);
        loop {
            // SAFETY: the rules at the top of this file. The nodes looked into have more visits than those emptied, and only this thread empties nodes.
            let freed = unsafe {
                let (mut freed, mut todo) = (0usize, vec![0u32]);
                while let Some(i) = todo.pop() {
                    let h = self.head(i as usize);
                    let seen = byte(&raw mut (*h).seen).load(Acquire) as usize;
                    for e in 0..seen {
                        let p = self.place(h, e);
                        if came(p.stat).0 > 1 {
                            self.fetch((word(p.child).load(Relaxed) & INDEX) as usize);
                        }
                    }
                    for e in 0..seen {
                        let p = self.place(h, e);
                        let (visits, c) = (came(p.stat).0, word(p.child).load(Relaxed) & INDEX);
                        if visits >= below {
                            todo.push(c);
                        } else if visits > 1 && byte(&raw mut (*self.head(c as usize)).seen).load(Relaxed) != 0 && self.empty(c as usize, p.stat, &mut got) {
                            freed += visits as usize - 1;
                        }
                    }
                }
                freed
            };
            if freed >= goal.max(1) {
                // (next time where it was enough, or a little lower)
                self.below.store(if freed > 3 * goal { below * 2 / 3 } else { below }, Relaxed);
                break;
            }
            if below > 1 << 24 {
                break; // (not for the next time: that one would empty the whole tree)
            }
            below += below.div_ceil(2);
        }
        let any = !got.fallen.is_empty();
        self.wait_for_plans();
        let mut bin = self.bin.lock().unwrap();
        bin.add(&mut got);
        self.fallen.store(bin.fallen.len(), Relaxed);
        drop(bin);
        if cfg!(test) {
            // (the moment in which others can take all of it: once that ended the search)
            std::thread::sleep(std::time::Duration::from_micros(300));
        }
        any
    }

    /// Until no thread looks any more at what was let go before this call: who was under way there when his flight ended may still write a
    /// plan, and who has found a block in `Seen` may still look at it. They wait for nobody then: who waits for memory has no lock.
    fn wait_for_plans(&self) {
        fence(SeqCst);
        for p in &self.plans {
            let was = p.0.load(Acquire);
            let mut spins = 0;
            while was % 2 == 1 && p.0.load(Acquire) == was && !self.dead.load(Relaxed) {
                pause(&mut spins);
            }
        }
    }

    /// Makes blocks of `words` words of smaller ones that lie side by side, of a thread's own and those in the bin.
    #[cold]
    fn weld(&self, mine: &mut Purse, pool: usize, words: usize) -> bool {
        let unit = UNIT[pool];
        // (under a limit it was tidy from the start; else a second thread has to wait until the first has cleared all of the table)
        if self.spare == 0 {
            let _one = self.broom.lock().unwrap();
            if !self.tidy.swap(true, SeqCst) {
                // What was let go so far is still in the table: no position keeps its block there. (Who lets go of a block that is entered after this has
                // held the lock of its set after us, and so sees `tidy`.)
                for set in 0..=self.seen_mask as u64 {
                    let _g = self.hold(set);
                    (0..4).for_each(|k| { self.entry(set, k).1.fetch_and(0xffff_ffff, Relaxed); });
                }
            }
        }
        let mut all: Vec<(u32, usize)> = Vec::new();
        {
            let mut bin = self.bin.lock().unwrap();
            for lists in [&mut mine.blocks[pool], &mut bin.blocks[pool]] {
                lists.iter_mut().enumerate().for_each(|(k, l)| all.extend(l.drain(..).map(|b| (b, k * unit))));
            }
        }
        let runs = weld(&mut all, words);
        if !runs.is_empty() {
            self.wait_for_plans();
        }
        for (run, size) in runs {
            let b = all[run.start].0;
            all[run].iter_mut().for_each(|x| x.1 = 0);
            for (b, n) in [(b, words), (b + words as u32, size - words)] {
                if n == 0 {
                    continue;
                }
                if pool == 0 {
                    // SAFETY: free places, that nobody looks at any more. (A multiple of 8 words holds the head.)
                    unsafe { [0, 0, 0, 0, n as u32].into_iter().enumerate().for_each(|(x, v)| word(self.priors.add(b as usize + x)).store(v, Relaxed)) };
                }
                mine.blocks[pool][n / unit].push(b);
            }
        }
        for (b, n) in all {
            if n > 0 {
                mine.blocks[pool][n / unit].push(b);
            }
        }
        mine.share(&self.bin);
        mine.has(pool, words)
    }

    /// Something from the bin for thread `me`, which has nothing of a kind; if `all`, else what other threads have. True if that is a node
    /// or a fallen one, or if a block is wanted (pool and words) such a block or a fallen node.
    fn help(&self, mine: &mut Purse, me: usize, all: bool, want: Option<(usize, usize)>) -> bool {
        let mut got = Vec::new();
        let mut bin = self.bin.lock().unwrap();
        // (the first ones have the largest trees below them: one thread alone must not have them all)
        let share = bin.fallen.len().div_ceil(2 * self.piles.len()).min(32);
        got.extend(bin.fallen.drain(..share));
        if want.is_none() {
            some(&mut bin.slots, 32, &mut mine.slots);
        }
        for (a, b) in bin.blocks.iter_mut().flatten().zip(mine.blocks.iter_mut().flatten()) {
            if b.is_empty() {
                some(a, 8, b);
            }
        }
        self.fallen.store(bin.fallen.len(), Relaxed);
        drop(bin);
        let have = want.map_or(!mine.slots.is_empty(), |(pool, words)| mine.has(pool, words));
        if got.is_empty() && !have && all {
            for k in 1..self.piles.len() {
                let mut pile = self.piles[(me + k) % self.piles.len()].lock().unwrap();
                let half = pile.len().div_ceil(2);
                got.extend(pile.drain(..half));
                if !got.is_empty() {
                    break;
                }
            }
        }
        let any = !got.is_empty() || have;
        if !got.is_empty() {
            self.piles[me].lock().unwrap().append(&mut got);
        }
        any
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
            // (a node may be emptied while somebody looks at it for a plan: then the number can be anything)
            if k == 0 { first } else { self.more.add((word(first.add(23 + k)).load(Relaxed) as usize).min(self.end[2] - wide_words(5))) }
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
            let (mut top, mut best) = (f32::NEG_INFINITY, 0usize);
            // four moves from move `m` on, `n` of them visited; a move that wins at once is the result
            let mut four = |p: Place, m: usize, n: usize| -> Option<usize> {
                let mut s = scores(p.stat, p.prior, c, fpu);
                if marked {
                    for (l, s) in s[..n.min(4)].iter_mut().enumerate() {
                        match word(p.child.add(l)).load(Relaxed) & !INDEX {
                            LOST => return Some(m + l),
                            WON => *s -= 1e9,
                            _ => {}
                        }
                    }
                }
                let (x, l) = first_of(s, n);
                (top, best) = if x > top { (x, m + l) } else { (top, best) };
                None
            };
            if seen > 0 {
                if let Some(e) = four(self.place(h, 0), 0, seen) {
                    return (e, seen);
                }
            }
            // (then the moves lie together in blocks of 4, 8, 16, ...)
            let mut from = 4;
            while from < seen {
                let p = self.place(h, from);
                let mut g = 0;
                while g < from && from + g < seen {
                    if let Some(e) = four(Place { stat: p.stat.add(g), prior: p.prior.add(g), child: p.child.add(g) }, from + g, seen - from - g) {
                        return (e, seen);
                    }
                    g += 4;
                }
                from *= 2;
            }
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
            debug_assert!(e < (*h).seen as usize);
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
    /// What this thread may use again.
    purse: Purse,
    me: usize,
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
    fn new(t: &'a Shared<'a>, eval: &'a dyn Evaluator, purse: Purse, me: usize) -> Self {
        Worker { t, eval, purse, me, stem: Vec::new(), base: 0, base_stat: t.root, path: Vec::new(), keys: Vec::new(), k: 0, done: 0, sum: 0.0, squares: 0.0, proven: 0, count: Counts::default() }
    }

    /// `n` places of new memory: 0 nodes, 1 words of `priors`, 2 words of `more`. `None`: the limit is reached.
    #[inline(always)]
    fn fresh(&mut self, which: usize, n: usize) -> Option<usize> {
        let own = &mut self.purse.fresh[which];
        if own.len() < n {
            let t = self.t;
            let size = if which == 0 { CHUNK } else { WORDS };
            let bytes = (size * if which == 0 { NODE } else { 4 }) as i64;
            if t.left.fetch_sub(bytes, Relaxed) < bytes + [t.spare, t.spare / 8 * 7, 0][which] {
                t.left.fetch_add(bytes, Relaxed);
                return None;
            }
            let at = t.free[which].fetch_add(size, Relaxed);
            if at + size > t.end[which] {
                t.free[which].fetch_sub(size, Relaxed);
                t.left.fetch_add(bytes, Relaxed);
                return None;
            }
            // (what is left of a chunk of words is too small for a block: at most a hundredth is lost that way; chunks that follow each other are one)
            *own = if own.end == at { own.start..at + size } else { at..at + size };
        }
        own.start += n;
        Some(own.start - n)
    }

    /// The place of a fallen node, whose branches fall in its stead and whose blocks come back.
    #[inline(always)]
    fn salvage(&mut self) -> Option<usize> {
        let t = self.t;
        let mut pile = t.piles[self.me].lock().unwrap();
        let c = pile.pop()? as usize;
        std::mem::swap(&mut *pile, &mut self.purse.fallen);
        // SAFETY: nothing leads to the node any more, and nobody was under way in it when that became so.
        unsafe { t.strip(t.head(c), &mut self.purse) };
        std::mem::swap(&mut *pile, &mut self.purse.fallen);
        if let Some(&next) = pile.last() {
            t.fetch(next as usize);
        }
        // (what fell is for all)
        if pile.len() > 8 && t.fallen.load(Relaxed) < t.piles.len() {
            let mut bin = t.bin.lock().unwrap();
            let half = (pile.len() / 2).min(32);
            bin.fallen.extend(pile.drain(..half));
            t.fallen.store(bin.fallen.len(), Relaxed);
        }
        Some(c)
    }

    /// A place for a node. What fell is used before new memory. `None`: there is none even after the least visited branches went.
    fn new_node(&mut self) -> Option<usize> {
        loop {
            if let Some(c) = self.purse.slots.pop() {
                return Some(c as usize);
            }
            if let Some(c) = self.salvage() {
                return Some(c);
            }
            if self.t.fallen.load(Relaxed) > 0 && self.t.help(&mut self.purse, self.me, false, None) {
                continue;
            }
            if let Some(c) = self.fresh(0, 1) {
                return Some(c);
            }
            if !self.t.help(&mut self.purse, self.me, true, None) && !{ self.t.part_later(&mut self.purse); self.t.make_room(&mut self.purse, self.me, None) } {
                return None;
            }
        }
    }

    /// A block of `words` words or more of `priors` (`pool` 0) or of `more` (1): used, new, or from what fell.
    fn new_block(&mut self, pool: usize, words: usize) -> Option<u32> {
        let (t, unit) = (self.t, UNIT[pool]);
        loop {
            if let Some(b) = self.purse.blocks[pool][words / unit].pop() {
                return Some(b);
            }
            if let Some(b) = self.fresh(pool + 1, words) {
                if pool == 0 {
                    // SAFETY: a new block of our own; its size stays with the place.
                    unsafe { word(t.priors.add(b + 4)).store(words as u32, Relaxed) };
                }
                return Some(b as u32);
            }
            // (a larger one: of `more` the rest is a block for itself)
            if let Some(k) = (words / unit + 1..SIZES[pool]).find(|&k| !self.purse.blocks[pool][k].is_empty()) {
                let b = self.purse.blocks[pool][k].pop().unwrap();
                if pool == 1 {
                    self.purse.blocks[1][k - words / unit].push(b + words as u32);
                }
                return Some(b);
            }
            if let Some(c) = self.salvage() {
                self.purse.slots.push(c as u32);
                if self.purse.slots.len() > 128 {
                    self.purse.share(&t.bin);
                }
                continue;
            }
            let want = Some((pool, words));
            t.part_later(&mut self.purse);
            if !t.help(&mut self.purse, self.me, true, want) && !t.weld(&mut self.purse, pool, words) && !t.make_room(&mut self.purse, self.me, want) {
                return None;
            }
        }
    }

    /// The block that move `e` of a node needs: 0 if none, `None` if there is no room. Asked for before the node is locked: who waits for
    /// memory must hold no lock (`make_room`).
    #[inline(always)]
    fn room(&mut self, e: usize) -> Option<u32> {
        if e < 4 || !e.is_power_of_two() { Some(0) } else { self.new_block(1, wide_words(e.ilog2() as usize - 2)) }
    }

    /// Puts block `b` from `room` into its place. The caller has the lock of node `h`, or the node.
    #[inline(always)]
    unsafe fn widen(&mut self, h: *mut Head, e: usize, b: u32) {
        if b == 0 {
            return;
        }
        let t = self.t;
        // SAFETY: the caller's; the place is not read before `seen` counts a move there.
        unsafe {
            if e == 4 {
                word(&raw mut (*h).more).store(b, Relaxed);
            } else {
                word(t.block(h, 0).add(21 + e.ilog2() as usize)).store(b, Relaxed);
            }
        }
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
            let known = {
                let _s = Section::new(&t.plans[self.me].0);
                // (no flight orders this: either the other one sees that we look, or we do not find what he let go)
                fence(SeqCst);
                let known = t.known(key).map_or(0, |e| e.1);
                t.join(known, key).map(|count| (known, count))
            };
            let (block, count) = if let Some((known, count)) = known {
                (known, count)
            } else {
                self.count.policies += 1;
                let mut priors = [0f32; 256];
                let legal = priors_of(t.cfg, &*t.boards.add(i), self.eval, &mut priors);
                let count = legal.len();
                let Some(at) = self.new_block(0, prior_words(count)) else { return false };
                let b = t.priors.add(at as usize);
                word(b.add(2)).store(count as u32, Relaxed);
                std::ptr::copy_nonoverlapping(priors.as_ptr() as *const u32, b.add(HEAD), count);
                std::ptr::copy_nonoverlapping(legal.as_ptr(), b.add(HEAD + count) as *mut Move, count);
                word(b).store(key as u32, Relaxed);
                word(b.add(1)).store((key >> 32) as u32, Relaxed);
                // (complete before it has a user)
                word(b.add(3)).store(1, Release);
                t.remember(key, (*h).value, at);
                (at, count)
            };
            // (a node that went to its capture first has a child, whose thread may be on its way back)
            let first = (*h).seen > 0;
            let room = if first { self.new_block(0, prior_words(count)) } else { Some(0) };
            let Some(room) = room else {
                t.part(block, &mut self.purse);
                return false;
            };
            let _g = first.then(|| lock(own));
            let block = if first {
                go(own).store(ASK, Relaxed);
                self.settle(h, block, count, room)
            } else {
                block
            };
            // (a node that was emptied has its number already, and somebody may just read it)
            if (*h).n != count as u8 {
                (*h).n = count as u8;
            }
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
    /// it is not the best move: `room`. The caller expands the node and has its lock.
    #[cold]
    unsafe fn settle(&mut self, h: *mut Head, from: u32, count: usize, room: u32) -> u32 {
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
            let to = if at == 0 { from as usize } else { room as usize };
            if at > 0 {
                let b = t.priors.add(to);
                std::ptr::copy_nonoverlapping(old, b.add(HEAD), Space::words(count) - HEAD);
                word(b.add(2)).store((count | 1 << 16) as u32, Relaxed);
                std::ptr::swap(b.add(HEAD), b.add(HEAD + at));
                let m = b.add(HEAD + count) as *mut Move;
                std::ptr::swap(m, m.add(at));
                word(b).store((*h).key as u32, Relaxed);
                word(b.add(1)).store(((*h).key >> 32) as u32, Relaxed);
                word(b.add(3)).store(1, Release);
            }
            head.fetch_and(!RANKING, Release);
            if at > 0 {
                self.purse.later.push(from);
            } else {
                self.purse.blocks[0][(word(t.priors.add(room as usize + 4)).load(Relaxed) & 0xffff) as usize / 8].push(room);
            }
            let prior = f32::from_bits(*t.priors.add(to + HEAD));
            put(&raw mut (*h).prior as *mut f32, prior);
            put(&raw mut (*h).seen_prior, prior);
            to as u32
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
            {
                let _s = Section::new(&t.plans[self.me].0);
                // (no flight orders this: either the other one sees that we look, or we do not find what he let go)
                fence(SeqCst);
                if t.is_block_of(t.known((*h).key).map_or(0, |e| e.1), (*h).key) {
                    return None;
                }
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
                    if word(&raw mut (*h).moves).load(Acquire) != 0 || over(h) {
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
                if over(h) {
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
                    // (a plan can be older than the node's moves, if it was emptied in between)
                    if e >= byte(&raw mut (*h).seen).load(Acquire) as usize || self.busy(t.place(h, e).stat) {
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
                    let (Some(wide), Some(c)) = (self.room(e), self.new_node()) else {
                        self.undo();
                        return None;
                    };
                    let guard = lock(own);
                    if (*h).seen as usize != e {
                        drop(guard);
                        self.purse.slots.push(c as u32);
                        if wide != 0 {
                            self.purse.blocks[1][wide_words(e.ilog2() as usize - 2) / 16].push(wide);
                        }
                        self.count.again += 1;
                        self.keys.pop();
                        continue;
                    }
                    self.widen(h, e, wide);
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
            let mut proven = if over(last) { (*last).proven } else { 0 };
            let section = Section::new(&t.plans[self.me].0);
            for (d, s) in self.path.iter().enumerate().rev() {
                land(s.stat, 1, v, v * v);
                if proven != 0 {
                    proven = t.mark(s.i as usize, if d > 0 { self.path[d - 1].stat } else { self.base_stat }, s.e as usize, proven);
                }
                v = -v;
            }
            land(self.base_stat, 1, v, v * v);
            // (in a loop of its own: read as vectors right after single words in them were written, the
            // counts would have to wait for the cache; and not for a node that went to its capture first)
            let mut own = self.base_stat;
            for (d, s) in self.path.iter().enumerate() {
                if word(&raw mut (*t.head(s.i as usize)).moves).load(Acquire) != 0 {
                    t.plan(s.i as usize, own, if d > 0 { 1 } else { self.k - self.done - 1 + if s.i == 0 { t.own } else { 1 } });
                }
                own = s.stat;
            }
            drop(section);
            (self.done, self.sum, self.squares, self.proven) = (self.done + 1, self.sum + v, self.squares + v * v, proven);
        }
        self.count.depth += (self.stem.len() + self.path.len()) as u64;
    }

    /// The way to a node for `k` simulations: from the root on as long as the best child has
    /// `batch_at` visits. The nodes on it count all `k` as under way.
    ///
    /// Threads that all start at the root spend much of their time on passing its cache lines, and
    /// those of the nodes below it, from core to core. Where a node has many visits a few more
    /// hardly change what it chooses next, so there one way down serves several simulations.
    /// (The observation, and staying below while the best way stays the best, are those of
    /// Yoshizoe et al., "Scalable Distributed Monte-Carlo Tree Search", 2011, for many machines.)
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
                if x != c as u32 || came(p.stat).0 < t.cfg.batch_at || state(p.stat).load(Acquire) & (PENDING | EXPANDING) != 0 || over(t.head(c)) {
                    return;
                }
                t.fetch(c);
                leave(p.stat, k);
                let emptied = state(p.stat).load(Acquire) & EXPANDING != 0;
                go(own).store(ASK, Relaxed);
                self.stem.push(Step { i: i as u32, e: e as u32, c: c as u32, stat: p.stat });
                self.keys.push((*h).key);
                (i, own) = (c, p.stat);
                (self.base, self.base_stat) = (c, own);
                // (just now, before we were counted: `arrive` waits)
                if emptied {
                    return;
                }
            }
        }
    }

    /// The nodes above `base` hear of the batch: of its `k` simulations `done` were made.
    fn finish(&mut self, k: u32) {
        let t = self.t;
        let (n, mut v, mut proven) = (self.done, self.sum, self.proven);
        let less = k - n;
        // SAFETY: the rules at the top of this file.
        unsafe {
            for d in (0..self.stem.len()).rev() {
                let s = self.stem[d];
                let above = if d > 0 { self.stem[d - 1].stat } else { t.root };
                // (`base` has its own visits already)
                if d + 1 < self.stem.len() && n > 0 {
                    land(s.stat, n, v, self.squares);
                }
                if less > 0 {
                    forget(s.stat, less);
                }
                if proven != 0 {
                    proven = t.mark(s.i as usize, above, s.e as usize, proven);
                }
                go(above).store(ASK, Relaxed);
                v = -v;
            }
            if !self.stem.is_empty() && n > 0 {
                land(t.root, n, v, self.squares);
            }
            if less > 0 {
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
            while self.done < k {
                let Some(evaluated) = self.simulate() else {
                    // (the one reason that is no panic and no end of time)
                    self.count.full += (!t.stop.swap(true, Relaxed) && !t.dead.load(Relaxed)) as u64;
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
            }
            self.finish(k);
            if self.done < k {
                t.tickets.fetch_sub(k - self.done, Relaxed);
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

/// What the threads' search does not know, beside `unsupported`.
pub fn refuses(cfg: &Config) -> Option<&'static str> {
    [(cfg.twin != 0, "twin"), (cfg.sub != 0, "sub"), (cfg.root_ptemp != 0.0, "root_ptemp")].iter().find(|x| x.0).map(|x| x.1)
}

/// The tree, its threads and all its memory, kept for the whole game.
pub struct TeamTree {
    cfg: Config,
    s: Trunk,
    /// Bytes for the tree and the table of positions; `None`: as many as there are.
    limit: Option<usize>,
    /// What may be used again: by thread, and by anyone.
    purses: Vec<Purse>,
    bin: Purse,
    below: AtomicU32,
    /// Number of the last `walk`, to know a block that it has met.
    round: u16,
    /// The root's counts, and 1 if one visit is its own evaluation.
    root: Box<Stat>,
    own: u32,
    seen: Seen,
    gang: gang::Gang,
    locks: Vec<AtomicU8>,
    history: Vec<u64>,
    leaf_evals: u32,
    start: Instant,
    /// Of the last search, ms (profiling): copying the kept tree, forgetting where the blocks were, making room, until the last thread has started.
    pub stages: [f64; 4],
    /// Nodes kept from the search before (profiling).
    pub kept: usize,
}

impl TeamTree {
    /// `limit`: bytes for all of the tree and the table of positions. `seen`: entries of that table, 16 bytes each, if they fit into an eighth of it.
    pub fn new(limit: Option<usize>, seen: usize) -> TeamTree {
        let (seen, room) = room_for_seen(limit, seen);
        let mut s = Trunk::new(room);
        s.clear();
        TeamTree { cfg: Config::default(), s, limit: room, purses: Vec::new(), bin: Purse::new(), below: AtomicU32::new(3), round: 0, root: Box::new(NOTHING), own: 0, seen, gang: Default::default(), locks: Vec::new(), history: Vec::new(), leaf_evals: 0, start: Instant::now(), stages: [0.0; 4], kept: 0 }
    }

    /// Everything may be used again.
    fn empty(&mut self) {
        self.s.clear();
        self.purses.clear();
        self.bin = Purse::new();
    }

    /// Forget the game and the evaluations.
    pub fn clear(&mut self) {
        self.empty();
        self.seen.buf.iter_mut().for_each(|b| *b = [Entry { key: 0, value: 0.0, moves: 0 }; 4]);
    }

    pub fn len(&self) -> usize {
        self.s.nodes.len
    }

    pub fn is_empty(&self) -> bool {
        self.s.nodes.len == 0
    }

    /// How the memory is used, for `MCTS_MEMSTAT`: nodes of the tree, then the bytes held for nodes, boards, moves with priors and blocks
    /// of moves, used or to be used again; then how many nodes have 0, 1 to 4, 5 to 8, 9 to 16 and more visited moves, and how many have their moves.
    pub fn usage(&mut self) -> ([usize; 5], [usize; 6]) {
        let (mut n, mut h) = (0, [0; 6]);
        self.each(|_, x, _| {
            n += 1;
            h[match x.seen { 0 => 0, 1..=4 => 1, 5..=8 => 2, 9..=16 => 3, _ => 4 }] += 1;
            h[5] += (x.moves != 0) as usize;
        });
        let s = &self.s;
        ([n, s.nodes.len * std::mem::size_of::<Node>(), s.boards.len * std::mem::size_of::<chesscore::Position>(), 4 * s.priors.len, 4 * s.more.len], h)
    }

    /// Every node with its number, and its counts to change. No thread runs.
    fn each(&mut self, mut f: impl FnMut(usize, &Head, &mut Stat)) {
        if self.is_empty() {
            return;
        }
        let root: *mut Stat = &mut *self.root;
        let t = self.view();
        let mut todo = vec![(0usize, root)];
        while let Some((i, own)) = todo.pop() {
            // SAFETY: visited moves of nodes of the tree; each has one parent.
            unsafe {
                let h = t.head(i);
                f(i, &*h, &mut *own);
                todo.extend((0..(*h).seen as usize).map(|e| { let p = t.place(h, e); ((*p.child & INDEX) as usize, p.stat) }));
            }
        }
    }

    pub fn root_visits(&self) -> u32 {
        if self.is_empty() { 0 } else { self.root.visits }
    }

    /// Bytes of the tree.
    pub fn bytes(&self) -> usize {
        self.s.bytes()
    }

    /// Bytes that may still be taken beside what is held.
    fn left(&self) -> usize {
        self.limit.map_or(usize::MAX, |l| l.saturating_sub(self.s.bytes()))
    }

    /// The tree to look at, while no thread runs.
    fn view(&mut self) -> Shared<'_> {
        Shared::new(&self.cfg, 1, &self.history, &mut self.s, &mut *self.root, self.own, &mut self.seen, Vec::new(), 0, 0, Purse::new(), &self.below, self.start)
    }

    /// The node on two plies below the root with this position and fifty-move clock, with its counts.
    fn find(&mut self, root: &Board) -> Option<(usize, Stat)> {
        if self.is_empty() {
            return None;
        }
        let (key, clock) = (root.hash(), root.halfmove_clock());
        let t = self.view();
        // (a node with its counts, and the node above it if that is not the root)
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

    /// Keep what hangs below node `root`, which becomes node 0. Nothing moves but that node; the rest falls.
    fn reroot(&mut self, root: usize, stat: Stat) {
        let mut bin = std::mem::take(&mut self.bin);
        let t = self.view();
        // SAFETY: visited moves of nodes of the tree; no thread runs.
        unsafe {
            let before = bin.fallen.len();
            t.strip(t.head(0), &mut bin);
            // (the way to the new root does not fall, but the nodes on it are free)
            let on = before + bin.fallen[before..].iter().position(|&c| c as usize == root || (0..(*t.head(c as usize)).seen as usize).any(|e| (*t.place(t.head(c as usize), e).child & INDEX) as usize == root)).expect("the new root is in the tree");
            let a = bin.fallen.swap_remove(on) as usize;
            if a != root {
                let before = bin.fallen.len();
                t.strip(t.head(a), &mut bin);
                let on = before + bin.fallen[before..].iter().position(|&c| c as usize == root).expect("the new root is there");
                bin.fallen.swap_remove(on);
                bin.slots.push(a as u32);
            }
            t.nodes.copy_from(t.nodes.add(root), 1);
            t.boards.copy_from(t.boards.add(root), 1);
            bin.slots.push(root as u32);
        }
        drop(t);
        (self.bin, *self.root, self.own) = (bin, stat, 1);
    }

    /// Enters the moves of all nodes in the table of positions, which has forgotten them: a position that only fell has none, as if it had
    /// never been there. Breadth first with one thread, so that of two blocks of a position the one met last counts.
    fn walk(&mut self, threads: usize) {
        self.round = self.round.wrapping_add(1).max(1);
        let round = (self.round as u32) << 16;
        let mut purses = std::mem::take(&mut self.purses);
        let t = Shared::new(&self.cfg, 1, &self.history, &mut self.s, &mut *self.root, self.own, &mut self.seen, std::mem::take(&mut self.locks), 0, 0, Purse::new(), &self.below, self.start);
        purses.iter_mut().for_each(|p| t.part_later(p));
        let look = |i: u32, mut next: Option<&mut dyn FnMut(u32, u32)>| {
            // SAFETY: a node of the tree, each met once; the word is an atomic.
            unsafe {
                let h = t.head(i as usize);
                if (*h).moves != 0 {
                    let w = word(t.priors.add((*h).moves as usize + 4));
                    let old = w.load(Relaxed);
                    if old & 0xffff_0000 != round {
                        w.store(old & 0xffff | round, Relaxed);
                        let _g = t.hold((*h).key);
                        t.found((*h).key, (*h).moves);
                    }
                }
                if let Some(next) = &mut next {
                    for e in 0..(*h).seen as usize {
                        let p = t.place(h, e);
                        let c = *p.child & INDEX;
                        // (a node with one visit has no moves)
                        if (*p.stat).visits > 1 {
                            t.fetch(c as usize);
                            next((*p.stat).visits, c);
                        }
                    }
                }
            }
        };
        let mut pieces = std::collections::BinaryHeap::from([(self.root.visits, 0u32)]);
        let small = (self.root.visits / (16 * threads as u32)).max(500);
        while let Some((_, i)) = pieces.peek().copied().filter(|p| threads > 1 && p.0 > small) {
            pieces.pop();
            look(i, Some(&mut |v, c| pieces.push((v, c))));
        }
        let pieces: Vec<u32> = pieces.into_sorted_vec().into_iter().rev().map(|p| p.1).collect();
        let next = AtomicUsize::new(0);
        let work = |_: usize| {
            let (mut now, mut then) = (Vec::new(), Vec::new());
            while let Some(&i) = pieces.get(next.fetch_add(1, Relaxed)) {
                now.push(i);
                while !now.is_empty() {
                    for &i in &now {
                        look(i, Some(&mut |_, c| then.push(c)));
                    }
                    std::mem::swap(&mut now, &mut then);
                    then.clear();
                }
            }
        };
        if pieces.len() < 8 {
            work(0);
        } else {
            self.gang.run(threads, || work(0), &work);
        }
        self.locks = t.end().1;
        self.purses = purses;
    }

    /// A search of `threads` threads, each with an evaluator of its own from `mk`; `reuse`: go on from
    /// the last search if `root` is in its tree. The threads stay for the next search, and with them what the nets keep.
    pub fn search<E: Evaluator>(&mut self, cfg: Config, root: &Board, history: &[u64], mk: &(dyn Fn() -> E + Sync), threads: usize, reuse: bool) -> (SearchReport, Counts) {
        assert!(unsupported(&cfg).is_none() && refuses(&cfg).is_none());
        let first = mk();
        assert!(first.lazy());
        self.start = Instant::now();
        // `Seen` forgets the blocks of all positions, and `walk` enters those of the kept tree. (So the search does not depend on what has
        // fallen and is still there.)
        let (sets, all) = (self.seen.buf.as_mut_ptr() as usize, self.seen.buf.len());
        let forget = |me: usize| {
            for i in all * me / threads..all * (me + 1) / threads {
                // SAFETY: each thread has sets of its own.
                unsafe { (*(sets as *mut [Entry; 4]).add(i)).iter_mut().for_each(|e| e.moves = 0) };
            }
        };
        if threads > 1 && self.gang.run(threads, || forget(0), &forget) < threads || threads == 1 {
            (0..threads).for_each(forget); // (fewer threads than asked for: what nobody did)
        }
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
            self.reroot(i, stat);
            self.walk(threads);
            self.stages[0] = clock.elapsed().as_secs_f64() * 1e3;
            self.start = Instant::now();
        } else {
            self.empty();
        }
        self.kept = if kept.is_some() && std::env::var("MCTS_MEMSTAT").is_ok() { self.usage().0[0] } else { 0 };
        let clock = Instant::now();
        // (all flights of all threads through one move must fit 16 bits)
        assert!(threads <= 8192, "too many threads");
        let batch = if threads > 1 { self.cfg.batch.clamp(1, 256.min(32_768 / threads as u32)) } else { 1 };
        if kept.is_none() {
            (*self.root, self.own) = (NOTHING, 0);
        } else if !same {
            self.ask_all();
        }
        let mut bin = std::mem::take(&mut self.bin);
        if self.purses.len() > threads {
            self.purses.drain(threads..).for_each(|mut p| bin.add(&mut p));
        }
        self.purses.resize_with(threads, Purse::new);
        let purses: Vec<Mutex<Purse>> = std::mem::take(&mut self.purses).into_iter().map(Mutex::new).collect();
        let purse = |me: usize| std::mem::take(&mut *purses[me].lock().unwrap());
        let left = self.left();
        let t = Shared::new(&self.cfg, batch, &self.history, &mut self.s, &mut *self.root, self.own, &mut self.seen, std::mem::take(&mut self.locks), left, threads, bin, &self.below, self.start);
        for (pile, p) in t.piles.iter().zip(&purses) {
            std::mem::swap(&mut *pile.lock().unwrap(), &mut p.lock().unwrap().fallen);
        }
        let mut w = Worker::new(&t, &first, purse(0), 0);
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
        let total = Mutex::new(Counts::default());
        let work = |me: usize, mut w: Worker| {
            let _alarm = Alarm(&t.dead);
            w.work(me, threads);
            *purses[me].lock().unwrap() = std::mem::take(&mut w.purse);
            let mut c = total.lock().unwrap();
            c.sims += w.count.sims;
            c.evals += w.count.evals;
            c.depth += w.count.depth;
            c.waits += w.count.waits;
            c.wait_ns += w.count.wait_ns;
            c.again += w.count.again;
            c.values += w.count.values;
            c.policies += w.count.policies;
            c.full += w.count.full;
        };
        if over {
            *purses[0].lock().unwrap() = w.purse;
        } else {
            self.gang.run(threads, || work(0, w), &|me| {
                // also when `mk` panics
                let _alarm = Alarm(&t.dead);
                let eval = mk();
                started.fetch_max(clock.elapsed().as_nanos() as u64, Relaxed);
                work(me, Worker::new(&t, &eval, purse(me), me));
            });
        }
        self.stages[3] = started.into_inner() as f64 / 1e6;
        for (pile, p) in t.piles.iter().zip(&purses) {
            p.lock().unwrap().fallen.append(&mut *pile.lock().unwrap());
        }
        let sweeps = t.sweeps.load(Relaxed) as u64;
        let (used, locks, bin) = t.end();
        (self.locks, self.bin) = (locks, bin);
        self.purses = purses.into_iter().map(|p| p.into_inner().unwrap_or_else(|e| e.into_inner())).collect();
        self.s.set_len(used);
        let count = Counts { sweeps, ..total.into_inner().unwrap() };
        self.leaf_evals += count.evals as u32;
        let mut r = self.report();
        r.elapsed_ms = self.start.elapsed().as_secs_f64() * 1000.0;
        (r, count)
    }

    /// Other rules, other ways: no plan holds.
    fn ask_all(&mut self) {
        self.each(|_, _, own| own.go = ASK);
    }

    /// `Tree::finish` on a tree that has only this root.
    fn report(&mut self) -> SearchReport {
        let t = self.view();
        // SAFETY: visited moves; no thread runs.
        let (root, edges) = unsafe {
            let h = t.head(0);
            // (a node that was emptied knows how many moves it had, and may not have got them again)
            let n = if (*h).moves != 0 { (*h).n as usize } else { 0 };
            if n > 0 {
                t.rank((*h).moves, n - 1);
            }
            let edges = (0..n)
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
        TeamTree::new(None, 1 << 19)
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
        let (mut out, mut met) = (Vec::new(), std::collections::HashSet::new());
        let (mut users, mut wide) = (std::collections::HashMap::new(), 0);
        let (len, own, root, limited) = (t.s.nodes.len, t.own, *t.root, t.limit.is_some() || t.s.nodes.buf.len() < 1 << 20);
        let held = t.s.more.len;
        // what may be used again, and what hangs below it
        let free: Vec<u32> = t.purses.iter().chain([&t.bin]).flat_map(|p| p.slots.iter().chain(&p.fallen)).copied().collect();
        let blocks: Vec<u32> = t.purses.iter().chain([&t.bin]).flat_map(|p| p.blocks[0].iter().flatten()).copied().collect();
        let strips: Vec<u32> = t.purses.iter().chain([&t.bin]).flat_map(|p| p.blocks[1].iter().flatten()).copied().collect();
        let fallen: Vec<u32> = t.purses.iter().chain([&t.bin]).flat_map(|p| &p.fallen).copied().collect();
        t.purses.iter().chain([&t.bin]).flat_map(|p| &p.later).for_each(|&b| *users.entry(b).or_insert(0) += 1);
        let s = t.view();
        let mut todo = vec![(0usize, root, own)];
        while let Some((i, d, own)) = todo.pop() {
            // SAFETY: visited moves; no thread runs.
            unsafe {
                let h = s.head(i);
                let n = *h;
                assert!(met.insert(i as u32), "a node met twice");
                if n.moves != 0 {
                    *users.entry(n.moves).or_insert(0) += 1;
                    assert!(s.is_block_of(n.moves, n.key));
                }
                for k in (0..6).take_while(|k| n.seen as usize > 4 << k) {
                    assert!(met.insert(1 << 31 | s.block(h, k).offset_from(s.more) as u32), "a block met twice");
                    wide += block_words(k).next_multiple_of(16);
                }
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
                let marks: Vec<u32> = (0..n.seen as usize).map(|k| *s.place(h, k).child & !INDEX).collect();
                assert!(n.bits & TERMINAL != 0 || n.proven == 0 || if n.proven == 1 { marks.contains(&LOST) } else { n.seen == n.n && marks.iter().all(|&m| m == WON) }, "proven {} without a reason", n.proven);
                if n.bits & TERMINAL != 0 {
                    assert_eq!(n.seen, 0);
                } else {
                    // (an emptied node keeps its visits)
                    assert!(d.visits == visits + own || limited && d.visits > visits + own, "{} {visits} {own}", d.visits);
                    assert!(d.visits > visits + own || (d.sum as f64 - sum - own as f64 * n.value as f64).abs() < 0.02 * (1.0 + (d.visits as f64).sqrt()), "{} {sum} {}", d.sum, n.value);
                }
            }
        }
        assert!(out.len() <= len && wide <= held);
        // nothing that may be used again is in the tree, or there twice
        let mut below = fallen;
        while let Some(i) = below.pop() {
            // SAFETY: as above.
            unsafe {
                let h = s.head(i as usize);
                if (*h).moves != 0 {
                    *users.entry((*h).moves).or_insert(0) += 1;
                }
                for e in 0..(*h).seen as usize {
                    let c = *s.place(h, e).child & INDEX;
                    assert!(met.insert(c), "a fallen node met twice");
                    below.push(c);
                }
            }
        }
        for i in free.into_iter().chain(strips.into_iter().map(|b| 1 << 31 | b)) {
            assert!(met.insert(i), "a free place met twice");
        }
        for (b, n) in &users {
            // SAFETY: as above.
            assert_eq!(unsafe { *s.priors.add(*b as usize + 3) }, *n, "users of a block");
        }
        let mut once = std::collections::HashSet::new();
        assert!(blocks.iter().all(|b| !users.contains_key(b) && once.insert(*b)), "a free block is used");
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
                    let c = Config { batch, batch_at: 40, quick, ..config(sims, ply % 2 == 0) };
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

    /// What is known of positions after a move does not depend on the number of threads, and is that of the kept tree.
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
                t.reroot(i, stat);
                let none = |t: &mut TeamTree| t.seen.buf.iter_mut().flatten().for_each(|e| e.moves = 0);
                none(&mut t);
                t.walk(threads);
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

    /// With a limit all simulations are made, the tree stays sound, and the limit is kept; whole games, the tree kept.
    #[test]
    fn a_limit_is_kept() {
        for (mb, threads, batch) in [(8, 1, 0), (8, 4, 0), (8, 4, 8), (16, 16, 5), (32, 3, 0)] {
            let mut t = TeamTree::new(Some(mb << 20), 1 << 19);
            let mut emptied = 0;
            game(STARTS[1], 24, |board, hist, ply| {
                let sims = [150_000, 2_000, 60_000][ply % 3];
                let c = Config { batch, batch_at: 40, quick: 100 * (ply as i32 / 6 % 2), ..config(sims, false) };
                let (r, count) = t.search(c, board, hist, &|| captures(), threads, true);
                if count.sims == 0 {
                    return None;
                }
                assert!(count.full == 0 && (count.sims == sims as u64 || t.s.nodes.at(0).head.proven != 0), "{count:?}");
                assert!(t.bytes() + t.seen.buf.len() * 64 <= mb << 20);
                let n = check(&mut t).len();
                emptied += ((t.root_visits() as usize) > 2 * n) as u32;
                r.best_move
            });
            assert!(emptied > 0 || mb > 16, "{mb}");
        }
    }

    /// A limit that is not reached changes nothing.
    #[test]
    fn a_wide_limit_changes_nothing() {
        let (mut a, mut b) = (tree(), TeamTree::new(Some(1 << 30), 1 << 19));
        game(STARTS[1], 30, |board, hist, _| {
            let [x, y] = [&mut a, &mut b].map(|t| t.search(config(5_000, false), board, hist, &|| captures(), 1, true).0);
            assert_eq!(visits(&x), visits(&y));
            x.best_move
        });
    }

    /// A node that was emptied has lost the move that proved it, so it is not proven any more: when the game gets there, the mate must be found again
    /// and not some move played because "it is won".
    #[test]
    fn an_emptied_win_is_played() {
        let start = Board::from_fen_plain("r1b2rk1/ppp2ppp/8/8/3Q4/2B5/PPP2PPP/R3R1K1 b - - 0 1").unwrap();
        for reply in ["f7f5", "c8e6", "a7a5", "h7h6", "b7b6"] {
            for threads in [1, 2] {
                let mut t = TeamTree::new(Some(8 << 20), 1 << 19);
                let c = |sims| config(sims, false);
                t.search(c(100_000), &start, &[], &|| noise(true), threads, true);
                check(&mut t);
                let mv = start.legal_moves().into_iter().find(|&m| Board::uci(m) == reply).unwrap();
                let next = start.play(mv);
                let r = t.search(c(3_000), &next, &[start.hash()], &|| noise(true), threads, true).0;
                check(&mut t);
                let after = next.play(r.best_move.unwrap());
                assert!(after.legal_moves().is_empty() && terminal_value(&after) < 0.0, "{reply}: {:?}", r.best_move.map(Board::uci));
            }
        }
    }

    /// Without a limit, but with buffers that are full: the same.
    #[test]
    fn full_buffers_are_as_a_limit() {
        for threads in [1, 4] {
            let mut t = tree();
            // SAFETY: as in `Trunk::new`.
            t.s = unsafe { Trunk { nodes: Pool::new(20_000), boards: Pool::new(20_000), priors: Pool::new(600_000), more: Pool::new(150_000) } };
            t.empty();
            game(STARTS[1], 20, |board, hist, ply| {
                let sims = [120_000, 2_000, 60_000][ply % 3];
                let (r, count) = t.search(config(sims, false), board, hist, &|| captures(), threads, true);
                if count.sims == 0 {
                    return None;
                }
                assert!(count.full == 0 && (count.sims == sims as u64 || t.s.nodes.at(0).head.proven != 0), "{count:?}");
                check(&mut t);
                r.best_move
            });
        }
    }

    /// Little memory and many threads: what is free can for a moment be all with others, and that ends no search.
    #[test]
    fn many_threads_with_little_memory() {
        let board = Board::from_fen_plain(STARTS[1]).unwrap();
        for k in 0..12 {
            let mut t = TeamTree::new(Some(8 << 20), 1 << 19);
            for _ in 0..3 {
                let (_, count) = t.search(config(60_000, false), &board, &[], &|| captures(), [12, 24][k % 2], false);
                assert_eq!(count.sims, 60_000, "{k}");
            }
            check(&mut t);
        }
    }

    /// A limited tree goes on using its memory: it must not let branches fall for want of one kind of block while the places of nodes lie empty.
    #[test]
    fn a_limited_tree_stays_full() {
        for threads in [3] {
        let mut t = TeamTree::new(Some(64 << 20), 1 << 19);
        let (mut sizes, mut ply) = (Vec::new(), 0);
        let (mut board, mut hist) = (Board::from_fen_plain("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8").unwrap(), Vec::new());
        while ply < 14 {
            let c = config(350_000, false);
            let r = t.search(c, &board, &hist, &|| noise(true), threads, true).0;
            ply += 1;
            // (a small tree that was just begun fills it only after a while)
            if ply > 2 {
                let n = check(&mut t).len();
                sizes.push(n as f32 / t.s.nodes.len as f32);
            }
            let Some(mv) = r.best_move else { break };
            hist.push(board.hash());
            board = board.play(mv);
            if board.legal_moves().is_empty() {
                break;
            }
        }
        let worst = sizes.iter().copied().fold(1.0, f32::min);
        let mean = sizes.iter().sum::<f32>() / sizes.len() as f32;
        assert!(sizes.len() > 8 && mean > 0.6 && worst > 0.3, "{mean} {worst}");
        }
    }
}
