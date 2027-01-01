//! Several threads on one compact tree. Rules as in `par`: a simulation under
//! way counts as a visit without a value when the next one chooses. With one
//! thread the search is that of `FastTree`, simulation for simulation.
//!
//! Who may touch what:
//! * Counts and sums of a node (`visits` with `vsum`, `vsq`, `edge_visits`)
//!   change by atomic steps, so none is lost. `edge_visits` is raised when a
//!   simulation arrives at the node, not when it leaves it for a child: with
//!   the node's own evaluation it counts the visits and those under way
//!   together, and a simulation on its way back need not touch it. The columns
//!   `mean` and `share` follow from them; every thread that changes the numbers writes the
//!   columns after them. Choosing takes no lock: it may see numbers that are a
//!   visit or two old, or some new and some old. It reads the columns as
//!   vectors, which is outside Rust's rules for shared memory but sound on the
//!   machines there are: each value is old or new, none is torn (the feature
//!   `race-check` reads one value at a time, for a race detector).
//! * A node's `lock` guards what a new child changes (`seen`, `slot`, `next*`,
//!   `seen_prior`) and the marks of proven moves. `seen` is stored last, so
//!   whoever counts a child finds its columns. Columns that moved to a larger
//!   block leave the old one in place until the threads have ended.
//! * A thread may write a mean or share into the old block while another copies
//!   it. So whoever moves the columns works them out again after `slot` names
//!   the new block (`renew`), and whoever changes the numbers of a child looks
//!   up `slot` after that. Of these four steps, all `SeqCst`, either the mover
//!   sees the new numbers or the other sees the new block.
//! * `state`: a new node is `PENDING` while the thread that made it works out
//!   its position and value; one thread at a time is `EXPANDING` it. What they
//!   write (`key`, `value`, `terminal`, the board; `n`, `moves`, the block) is
//!   written once and read after `state`, or `moves`, says so.
//! * Blocks of priors belong to all nodes with the position: the best moves are
//!   put in front under a lock bit in the block, and read once counted there.
//! * Memory: nodes, words of `priors` and of `more` are handed to the threads
//!   in chunks. The buffers do not move while threads run; if one is used up,
//!   the search ends.
//! * `Seen` has a lock for each 1/1024 of its sets.
//!
//! * `go` with `edge`, one word, is where the next simulation goes from a node, found as
//!   in the search with one thread by the one that came back last (`plan`). Whoever follows
//!   it takes it away; a thread that finds none there chooses for itself. So does one that
//!   meets others at a child with few visits. It names a child and its place, and these stay
//!   right however old it is. (`FastTree::stale`: the other search works all of them out again.)

use std::ops::Range;
use std::sync::atomic::{fence, AtomicBool, AtomicI8, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::time::Instant;

use super::*;

const PENDING: u8 = 1;
const EXPANDING: u8 = 2;
const CHUNK: usize = 64;
const WORDS: usize = 1 << 13;
const LOCKS: usize = 1024;
/// In word 2 of a block: somebody puts its moves in order.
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
}

struct Shared<'a> {
    cfg: &'a Config,
    /// Simulations for one way down, 1 with one thread.
    batch: u32,
    history: &'a [u64],
    nodes: *mut Node,
    boards: *mut chesscore::Position,
    priors: *mut u32,
    more: *mut u32,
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
    /// `MCTS_TYIELD=1`, for experiments: every simulation lets the other threads run once, on its
    /// way, when it has chosen its leaf and not yet evaluated it. With many threads on one CPU each
    /// then meets the others' unfinished simulations as it would on as many CPUs.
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

struct Worker<'a> {
    t: &'a Shared<'a>,
    eval: &'a dyn Evaluator,
    nodes: Range<usize>,
    priors: Range<usize>,
    more: Range<usize>,
    blocks: [Vec<u32>; 9],
    /// Blocks of columns left behind: others may still read them.
    left: [Vec<u32>; 9],
    /// The way to `base`, where the simulations of a batch start: node, place of the move, child.
    stem: Vec<(u32, u32, u32)>,
    base: usize,
    /// From there on, and the keys of both.
    path: Vec<(u32, u32, u32)>,
    keys: Vec<u64>,
    /// Of the batch: its size, the simulations done, the sum of their values for `base`, their squares, and
    /// whether they proved it.
    k: u32,
    done: u32,
    sum: f32,
    squares: f32,
    proven: i8,
    count: Counts,
}

#[inline(always)]
unsafe fn word<'a>(p: *mut u32) -> &'a AtomicU32 {
    // SAFETY: aligned and alive (callers).
    unsafe { AtomicU32::from_ptr(p) }
}

#[inline(always)]
unsafe fn put(p: *mut f32, x: f32) {
    // SAFETY: the caller's.
    unsafe { word(p.cast()).store(x.to_bits(), Relaxed) }
}

/// Visits and sum of a node as one word.
#[inline(always)]
unsafe fn stat<'a>(n: *mut Node) -> &'a AtomicU64 {
    // SAFETY: the two lie side by side at a multiple of 8 (checked at `Node`).
    unsafe { AtomicU64::from_ptr((&raw mut (*n).visits).cast()) }
}

/// (Little-endian, as all the machines this runs on.)
#[inline(always)]
fn halves(s: u64) -> (u32, f32) {
    (s as u32, f32::from_bits((s >> 32) as u32))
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

struct Guard<'a>(&'a AtomicU8);
impl Drop for Guard<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.store(0, Release);
    }
}

#[inline(always)]
fn lock(l: &AtomicU8) -> Guard<'_> {
    let mut spins = 0;
    while l.swap(1, Acquire) != 0 {
        while l.load(Relaxed) != 0 {
            pause(&mut spins);
        }
    }
    Guard(l)
}

impl<'a> Shared<'a> {
    /// For threads that fill `s` up. It must stay where it is, and not be used otherwise, until `end`.
    #[allow(clippy::too_many_arguments)]
    fn new(cfg: &'a Config, batch: u32, history: &'a [u64], s: &mut Space, seen: &mut Seen, locks: Vec<AtomicU8>, room: Option<usize>, start: Instant) -> Self {
        Shared {
            cfg,
            batch,
            history,
            nodes: s.nodes.buf.as_mut_ptr(),
            boards: s.boards.buf.as_mut_ptr(),
            priors: s.priors.buf.as_mut_ptr(),
            more: s.more.buf.as_mut_ptr(),
            seen: seen.buf.as_mut_ptr(),
            seen_mask: seen.buf.len() - 1,
            seen_locks: if locks.is_empty() { (0..LOCKS).map(|_| AtomicU8::new(0)).collect() } else { locks },
            free: [s.nodes.len, s.priors.len, s.more.len].map(AtomicUsize::new),
            end: [s.nodes.buf.len().min(room.unwrap_or(usize::MAX)), s.priors.buf.len() - 8, s.more.buf.len() - 8],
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
    fn node(&self, i: usize) -> *mut Node {
        debug_assert!(i < self.end[0]);
        // SAFETY: every index was given out below the end.
        unsafe { self.nodes.add(i) }
    }

    #[inline(always)]
    fn state(&self, i: usize) -> &'a AtomicU8 {
        // SAFETY: a byte of a node, only used as an atomic while threads run.
        unsafe { AtomicU8::from_ptr(&raw mut (*self.node(i)).state) }
    }

    #[inline(always)]
    fn lock(&self, i: usize) -> Guard<'a> {
        // SAFETY: as above.
        lock(unsafe { AtomicU8::from_ptr(&raw mut (*self.node(i)).lock) })
    }

    /// Visits, sum and squares of a node.
    #[inline(always)]
    fn sums(&self, i: usize) -> (u32, f32, f32) {
        let n = self.node(i);
        // SAFETY: only used as atomics while threads run.
        unsafe {
            let (visits, vsum) = halves(stat(n).load(Relaxed));
            (visits, vsum, f32::from_bits(word((&raw mut (*n).vsq).cast()).load(Relaxed)))
        }
    }

    /// `k` more visits worth `v` together, `q` their squares, to node `i` itself: visits and sum after them.
    #[inline(always)]
    fn visit(&self, i: usize, k: u32, v: f32, q: f32) -> (u32, f32) {
        let n = self.node(i);
        // SAFETY: as in `sums`.
        unsafe {
            let sq = word((&raw mut (*n).vsq).cast());
            let mut old = sq.load(Relaxed);
            while let Err(x) = sq.compare_exchange_weak(old, (f32::from_bits(old) + q).to_bits(), Relaxed, Relaxed) {
                old = x;
            }
            let s = stat(n);
            let mut old = s.load(Relaxed);
            loop {
                let (a, b) = halves(old);
                let new = (a + k, b + v);
                match s.compare_exchange_weak(old, new.0 as u64 | (new.1.to_bits() as u64) << 32, SeqCst, Relaxed) {
                    Ok(_) => return new,
                    Err(x) => old = x,
                }
            }
        }
    }

    /// Simulations that arrived at node `i`, except the one that made it: for a
    /// node searched before, its visits and those under way, less one.
    #[inline(always)]
    fn came(&self, i: usize) -> &'a AtomicU32 {
        // SAFETY: only used as an atomic while threads run.
        unsafe { word(&raw mut (*self.node(i)).edge_visits) }
    }

    /// `go` and `edge` of a node.
    #[inline(always)]
    fn way(&self, i: usize) -> &'a AtomicU64 {
        // SAFETY: two words side by side at a multiple of 8 (checked at `Node`), only used as one while threads run.
        unsafe { AtomicU64::from_ptr((&raw mut (*self.node(i)).go).cast()) }
    }

    /// Finds where the next simulation goes from node `i`, which has its moves, and loads what it
    /// needs there: as `FastTree::choose`, while the node is at hand.
    #[inline(always)]
    fn plan(&self, i: usize, here: u32) {
        let (at, cols) = self.look(i, here);
        let e = pick(self.cfg, &at, cols);
        // SAFETY: a visited move.
        let (go, few) = if e < at.seen {
            unsafe {
                let float = |p: *mut f32| f32::from_bits(word(p.cast()).load(Relaxed));
                (word(cols.child(e)).load(Relaxed) & INDEX, 5.5 * float(cols.share(e)) >= float(cols.prior(e)))
            }
        } else {
            (NEW, true)
        };
        let next = if go == NEW { i } else { go as usize };
        prefetch(self.node(next), 1);
        if few {
            prefetch(self.boards.wrapping_add(next), 1);
        }
        self.way(i).store(go as u64 | (e as u64) << 32, Relaxed);
    }

    /// What `pick` needs of node `i`, whose moves are there. `here`: simulations
    /// of this thread that have arrived and not gone on to a child.
    #[inline(always)]
    fn look(&self, i: usize, here: u32) -> (At, Cols) {
        let n = self.node(i);
        // SAFETY: the rules at the top of this file.
        unsafe {
            let float = |p: *mut f32| f32::from_bits(word(p.cast()).load(Relaxed));
            // (`seen` before the columns)
            let seen = AtomicU8::from_ptr(&raw mut (*n).seen).load(Acquire) as usize;
            let cols = self.cols(i);
            let (visits, vsum, vsq) = self.sums(i);
            let at = At {
                spread: if self.cfg.vspread > 0.0 { spread_factor(self.cfg, visits, vsum, vsq) } else { 1.0 },
                edge_visits: self.came(i).load(Relaxed).saturating_sub(here), value: (*n).value, seen_prior: float(&raw mut (*n).seen_prior), next: float(&raw mut (*n).next), seen, n: (*n).n as usize,
                any_proven: AtomicBool::from_ptr(&raw mut (*n).any_proven).load(Relaxed),
            };
            (at, cols)
        }
    }

    /// The columns of node `i`, for its first `seen` moves if that was loaded before.
    #[inline(always)]
    fn cols(&self, i: usize) -> Cols {
        let n = self.node(i);
        // SAFETY: the columns of a node are in it or in a block of `more`.
        unsafe {
            let slot = word(&raw mut (*n).slot).load(SeqCst);
            let cap = 1usize << (slot & 31);
            Cols { p: if cap == INLINE { (&raw mut (*n).cols).cast() } else { self.more.add((slot & !31) as usize) }, cap }
        }
    }

    /// `share` of the move at `e` of node `i` to child `c`, after one more or less came to the child.
    #[inline(always)]
    fn share(&self, i: usize, e: usize, c: usize) {
        // (looked up now, not before the change: see `renew`)
        let cols = self.cols(i);
        // SAFETY: a visited move; the column is written as atomics while threads run.
        unsafe {
            // (the prior too: `settle` changes it)
            let all = || (1 + self.came(c).load(Relaxed), word(cols.prior(e).cast()).load(Relaxed));
            let mut n = all();
            loop {
                put(cols.share(e), f32::from_bits(n.1) / (1.0 + n.0 as f32));
                // (as for the mean in `heard`)
                let now = all();
                if now == n {
                    return;
                }
                n = now;
            }
        }
    }

    /// Means and shares of the first `seen` moves of a node whose columns have
    /// just moved to `cols`: what other threads wrote during the copy went to the
    /// old block. The caller holds the node's lock and has stored `slot`.
    fn renew(&self, cols: Cols, seen: usize) {
        // SAFETY: visited moves and their children; counts and columns are atomics while threads run.
        unsafe {
            let child = |k: usize| (word(cols.child(k)).load(Relaxed) & INDEX) as usize;
            let count = |c: usize| (halves(stat(self.node(c)).load(SeqCst)), 1 + self.came(c).load(SeqCst));
            let mut done = [(0u32, 0u32); 256];
            let mut first = true;
            loop {
                let mut changed = false;
                for (k, done) in done[..seen].iter_mut().enumerate() {
                    let ((visits, sum), came) = count(child(k));
                    if first || *done != (visits, came) {
                        // (without a visit the mean stays what a new child is given)
                        if visits > 0 {
                            put(cols.mean(k), (0.0 - sum) / visits as f32);
                        }
                        put(cols.share(k), f32::from_bits(word(cols.prior(k).cast()).load(Relaxed)) / (1.0 + came as f32));
                        *done = (visits, came);
                        changed = true;
                    }
                }
                if !changed {
                    return;
                }
                // Our numbers must be out before we look whether they are still right.
                fence(SeqCst);
                first = false;
            }
        }
    }

    fn seen<R>(&self, key: u64, f: impl FnOnce(&mut [Entry; 4]) -> R) -> R {
        let i = key as usize & self.seen_mask;
        let _g = lock(&self.seen_locks[i % LOCKS]);
        // SAFETY: below the table's size (a power of two), and the set is ours while locked.
        f(unsafe { &mut *self.seen.add(i) })
    }

    fn known(&self, key: u64) -> Option<(f32, u32)> {
        self.seen(key, |s| s.iter().find(|e| e.key == key).map(|e| (e.value, e.moves)))
    }

    /// Value and block of a position, in place of what is there or as the newest.
    fn remember(&self, key: u64, value: f32, moves: u32) {
        self.seen(key, |s| {
            if let Some(e) = s.iter_mut().find(|e| e.key == key) {
                e.moves = if moves != 0 { moves } else { e.moves };
            } else {
                s.copy_within(0..3, 1);
                s[0] = Entry { key, value, moves };
            }
        })
    }

    /// Whether `block` is one of this position. (`Seen` gives only blocks that
    /// were there before the threads started, or complete ones: its lock orders the writes.)
    fn is_block_of(&self, block: u32, key: u64) -> bool {
        let b = block as usize;
        // SAFETY: below the end; those two words are atomics while threads run.
        b >= 16 && b + HEAD <= self.end[1] && unsafe { word(self.priors.add(b)).load(Relaxed) == key as u32 && word(self.priors.add(b + 1)).load(Relaxed) == (key >> 32) as u32 }
    }

    /// `Space::rank`, by one thread at a time for each block.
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
}

impl Shared<'_> {
    /// Child `c`, move `e` of node `i`, has new visits, and `proven` is what they proved it to
    /// be: the columns of the move follow, and the result is what that proves node `i` to be.
    #[inline(always)]
    fn heard(&self, i: usize, e: usize, c: usize, proven: i8) -> i8 {
        // SAFETY: the rules at the top of this file.
        unsafe {
            let (mut visits, mut sum, _) = self.sums(c);
            let cols = self.cols(i);
            loop {
                put(cols.mean(e), (0.0 - sum) / visits as f32);
                // The next thread's value may have been written before ours.
                let now = self.sums(c);
                if now.0 == visits {
                    break;
                }
                (visits, sum) = (now.0, now.1);
            }
            if proven == 0 {
                return 0;
            }
            let _g = self.lock(i);
            let (n, cols) = (self.node(i), self.cols(i));
            let x = word(cols.child(e));
            x.store(x.load(Relaxed) & INDEX | if proven == -1 { LOST } else { WON }, Relaxed);
            AtomicBool::from_ptr(&raw mut (*n).any_proven).store(true, Relaxed);
            let known = AtomicI8::from_ptr(&raw mut (*n).proven);
            let now = if known.load(Relaxed) != 0 {
                0
            } else if proven == -1 {
                1
            } else if (*n).seen == (*n).n && (0..(*n).n as usize).all(|x| word(cols.child(x)).load(Relaxed) & !INDEX == WON) {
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

impl<'a> Worker<'a> {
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

    fn new_node(&mut self) -> Option<usize> {
        let t = self.t;
        // (a place never used must read as a node without moves)
        Self::take(&mut self.nodes, t, 0, CHUNK, 1, |r| r.for_each(|i| unsafe { (*t.node(i)).moves = 0 }))
    }

    fn columns(&mut self, cap: usize) -> Option<u32> {
        if let Some(b) = self.blocks[cap.trailing_zeros() as usize].pop() {
            return Some(b);
        }
        Self::take(&mut self.more, self.t, 2, WORDS, 4 * cap, |_| ()).map(|b| b as u32)
    }

    /// `FastTree::expand`: false if there is no room.
    fn expand(&mut self, i: usize) -> bool {
        let t = self.t;
        let n = t.node(i);
        // SAFETY: this thread is the one expanding node `i`; nobody reads what is
        // written before `moves` is there.
        unsafe {
            let key = (*n).key;
            let known = t.known(key).map_or(0, |e| e.1);
            let (block, count) = if t.is_block_of(known, key) {
                (known, (word(t.priors.add(known as usize + 2)).load(Relaxed) & 0xffff) as usize)
            } else {
                self.count.policies += 1;
                let mut priors = [0f32; 256];
                let legal = priors_of(t.cfg, &*t.boards.add(i), self.eval, &mut priors);
                let count = legal.len();
                let Some(at) = Self::take(&mut self.priors, t, 1, WORDS, Space::words(count) + 8, |_| ()) else { return false };
                let b = t.priors.add(at);
                word(b.add(2)).store(count as u32, Relaxed);
                (*b.add(3), *b.add(4)) = (0, i as u32);
                std::ptr::copy_nonoverlapping(priors.as_ptr() as *const u32, b.add(HEAD), count);
                std::ptr::copy_nonoverlapping(legal.as_ptr(), b.add(HEAD + count) as *mut Move, count);
                word(b).store(key as u32, Relaxed);
                word(b.add(1)).store((key >> 32) as u32, Relaxed);
                t.remember(key, (*n).value, at as u32);
                (at as u32, count)
            };
            // (a node that went to its capture first has a child, whose thread may be on its way back)
            let _g = ((*n).seen > 0).then(|| t.lock(i));
            let block = if (*n).seen > 0 {
                let Some(b) = self.settle(i, block, count) else { return false };
                b
            } else {
                block
            };
            (*n).n = count as u8;
            if (*n).seen > 0 {
                t.way(i).store(NONE as u64, Relaxed);
            }
            // `next` reads `moves`; the others see it once it is stored for good
            let k = (*n).seen as usize;
            let (m, p) = if k < count {
                t.rank(block, k);
                let (m, p) = t.move_at(block, count, k);
                (Some(m), p)
            } else {
                (None, -1.0)
            };
            (*n).next_move = m;
            put(&raw mut (*n).next, p);
            word(&raw mut (*n).moves).store(block, Release);
        }
        true
    }

    /// `FastTree::settle`: the capture that node `i` went to first takes the first place, in a
    /// block of its own if it is not the best move. The caller expands `i` and has its lock.
    #[cold]
    unsafe fn settle(&mut self, i: usize, from: u32, count: usize) -> Option<u32> {
        let t = self.t;
        let n = t.node(i);
        // SAFETY: a complete block of `count` moves; the lock bit keeps `rank` away while it is read.
        unsafe {
            if count > 1 {
                t.rank(from, 1);
            }
            let head = word(t.priors.add(from as usize + 2));
            let mut spins = 0;
            while head.fetch_or(RANKING, Acquire) & RANKING != 0 {
                pause(&mut spins);
            }
            let old = t.priors.add(from as usize + HEAD);
            let at = (0..count).find(|&k| Some(*(old.add(count) as *const Move).add(k)) == (*n).quick).expect("the capture is a legal move");
            let to = if at == 0 { Some(from as usize) } else { Self::take(&mut self.priors, t, 1, WORDS, Space::words(count) + 8, |_| ()) };
            if let (Some(to), true) = (to, at > 0) {
                let b = t.priors.add(to);
                std::ptr::copy_nonoverlapping(old, b.add(HEAD), Space::words(count) - HEAD);
                word(b.add(2)).store((count | 1 << 16) as u32, Relaxed);
                (*b.add(3), *b.add(4)) = (0, i as u32);
                std::ptr::swap(b.add(HEAD), b.add(HEAD + at));
                let m = b.add(HEAD + count) as *mut Move;
                std::ptr::swap(m, m.add(at));
                word(b).store((*n).key as u32, Relaxed);
                word(b.add(1)).store(((*n).key >> 32) as u32, Relaxed);
            }
            head.fetch_and(!RANKING, Release);
            let to = to?;
            let (prior, cols) = (f32::from_bits(*t.priors.add(to + HEAD)), t.cols(i));
            put(cols.prior(0), prior);
            put(&raw mut (*n).seen_prior, prior);
            t.share(i, 0, (word(cols.child(0)).load(Relaxed) & INDEX) as usize);
            Some(to as u32)
        }
    }

    /// The first visit of node `i` below itself goes to its capture without the policy
    /// (`FastTree::quick`): makes the child. This thread is the one expanding `i`.
    fn quick(&mut self, i: usize) -> Option<(usize, Move)> {
        let t = self.t;
        let n = t.node(i);
        // SAFETY: the rules at the top of this file; nobody else adds a child to a node without moves.
        unsafe {
            let (Some(mv), true) = ((*n).quick, (*n).seen == 0 && i != 0) else { return None };
            if t.is_block_of(t.known((*n).key).map_or(0, |e| e.1), (*n).key) {
                return None;
            }
            let c = self.new_node()?;
            t.node(c).write(Node { state: PENDING, ..Node::NEW });
            let cols = t.cols(i);
            put(cols.prior(0), 0.0);
            // (what a move not visited yet is worth, until it has its value)
            put(cols.mean(0), (*n).value);
            put(cols.share(0), 0.0);
            word(cols.child(0)).store(c as u32, Relaxed);
            AtomicU8::from_ptr(&raw mut (*n).seen).store(1, Release);
            Some((c, mv))
        }
    }

    /// Wait until node `i` has its value, and its moves if it is not terminal. False: give up.
    /// Or it goes to its capture without them: then `first` is the new child.
    fn arrive(&mut self, i: usize, first: &mut Option<(usize, Move)>) -> bool {
        let t = self.t;
        let (state, mut spins, mut since) = (t.state(i), 0u32, None);
        // SAFETY: `moves` is an atomic while threads run; `terminal` is read after `state`.
        let ok = unsafe {
            loop {
                let s = state.load(Acquire);
                if s == 0 {
                    if (*t.node(i)).terminal || word(&raw mut (*t.node(i)).moves).load(Acquire) != 0 {
                        break true;
                    }
                    if state.compare_exchange(0, EXPANDING, Acquire, Relaxed).is_ok() {
                        // (somebody may have been here in between)
                        let ok = word(&raw mut (*t.node(i)).moves).load(Acquire) != 0 || {
                            *first = self.quick(i);
                            first.is_some() || self.expand(i)
                        };
                        state.store(0, Release);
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
        let mut i = self.base;
        loop {
            let mut first = None;
            if !self.arrive(i, &mut first) {
                self.undo();
                return None;
            }
            let n = t.node(i);
            // SAFETY: the rules at the top of this file.
            unsafe {
                if (*n).terminal {
                    self.backup((*n).value);
                    return Some(false);
                }
                self.keys.push((*n).key);
                if let Some((c, mv)) = first {
                    self.path.push((i as u32, 0, c as u32));
                    let open = self.fill(c, (*t.boards.add(i)).play(mv));
                    self.backup((*t.node(c)).value);
                    return Some(open);
                }
                let here = if self.path.is_empty() { self.k - self.done } else { 1 };
                let float = |p: *mut f32| f32::from_bits(word(p.cast()).load(Relaxed));
                let mut tries = 0;
                // what the last one that was here found
                let way = t.way(i).load(Relaxed);
                let (go, e) = (way as u32, (way >> 32) as usize);
                if go != NONE {
                    t.way(i).store(NONE as u64, Relaxed);
                    if go != NEW {
                        let c = go as usize;
                        prefetch(t.node(c), 1);
                        let came = 1 + t.came(c).fetch_add(1, SeqCst);
                        if came > 64 || came <= t.sums(c).0 {
                            t.share(i, e, c);
                            self.path.push((i as u32, e as u32, c as u32));
                            i = c;
                            continue;
                        }
                        t.came(c).fetch_sub(1, SeqCst);
                        t.share(i, e, c);
                        self.count.again += 1;
                    }
                }
                let (e, seen, at) = loop {
                    let (at, cols) = t.look(i, here);
                    let seen = at.seen;
                    let e = pick(t.cfg, &at, cols);
                    if e < seen {
                        let c = (word(cols.child(e)).load(Relaxed) & INDEX) as usize;
                        prefetch(t.node(c), 1);
                        let share = float(cols.share(e));
                        let came = 1 + t.came(c).fetch_add(1, SeqCst);
                        // Did another thread take this child, one with few visits,
                        // between our reading and now? Then choose again with it in
                        // the count: two that leave side by side would go on
                        // together and soon wait for each other.
                        if tries < 1 && came <= 64 && came > t.sums(c).0 && share > float(cols.prior(e)) / (1.0 + came as f32) {
                            tries += 1;
                            t.came(c).fetch_sub(1, SeqCst);
                            t.share(i, e, c);
                            self.count.again += 1;
                            continue;
                        }
                        t.share(i, e, c);
                        self.path.push((i as u32, e as u32, c as u32));
                        break (c, seen, None);
                    }
                    break (e, seen, Some(at));
                };
                let Some(at) = at else {
                    i = e;
                    continue;
                };
                // a new child
                let guard = t.lock(i);
                if (*n).seen as usize != seen {
                    self.count.again += 1;
                    self.keys.pop();
                    continue;
                }
                let mut cols = t.cols(i);
                let wide = seen == cols.cap;
                let room = if wide { self.columns(2 * cols.cap) } else { Some(0) };
                let (Some(room), Some(c)) = (room, self.new_node()) else {
                    drop(guard);
                    self.undo();
                    return None;
                };
                if wide {
                    let to = Cols { p: t.more.add(room as usize), cap: 2 * cols.cap };
                    for x in 0..4 {
                        for k in 0..seen {
                            word(to.p.add(x * to.cap + k)).store(word(cols.p.add(x * cols.cap + k)).load(Relaxed), Relaxed);
                        }
                    }
                    if cols.cap > INLINE {
                        self.left[cols.cap.trailing_zeros() as usize].push((*n).more());
                    }
                    word(&raw mut (*n).slot).store(room | to.cap.trailing_zeros(), SeqCst);
                    t.renew(to, seen);
                    cols = to;
                }
                // (under the lock these are the node's own)
                let (mv, prior) = ((*n).next_move.expect("a new child has a move"), (*n).next);
                t.node(c).write(Node { state: PENDING, ..Node::NEW });
                put(cols.prior(e), prior);
                // (without a value it counts as a move not visited yet)
                put(cols.mean(e), at.value - t.cfg.fpu * (*n).seen_prior.sqrt());
                put(cols.share(e), prior / 2.0);
                word(cols.child(e)).store(c as u32, Relaxed);
                put(&raw mut (*n).seen_prior, (*n).seen_prior + prior);
                let next = if e + 1 < at.n {
                    t.rank((*n).moves, e + 1);
                    let (m, p) = t.move_at((*n).moves, at.n, e + 1);
                    (Some(m), p)
                } else {
                    (None, -1.0)
                };
                (*n).next_move = next.0;
                put(&raw mut (*n).next, next.1);
                AtomicU8::from_ptr(&raw mut (*n).seen).store(e as u8 + 1, Release);
                drop(guard);
                self.path.push((i as u32, e as u32, c as u32));
                let open = self.fill(c, (*t.boards.add(i)).play(mv));
                self.backup((*t.node(c)).value);
                return Some(open);
            }
        }
    }

    /// Position and value of the new node `c`, as `FastTree::add_node` and `evaluate`; true if it is no finished game.
    unsafe fn fill(&mut self, c: usize, board: chesscore::Position) -> bool {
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
            let n = t.node(c);
            (*n).quick = quick;
            ((*n).key, (*n).value, (*n).terminal, (*n).proven) = (key, value, terminal, if terminal && value <= -1.0 { -1 } else { 0 });
        }
        t.state(c).store(0, Release);
        !terminal
    }

    /// `FastTree::backup` along `path`, `v` for the side to move at its end. What lies above
    /// `base` hears of it in `finish`.
    fn backup(&mut self, mut v: f32) {
        let t = self.t;
        let last = t.node(self.path.last().map_or(self.base, |p| p.2 as usize));
        // SAFETY: the rules at the top of this file.
        let mut proven = unsafe { if (*last).terminal { (*last).proven } else { 0 } };
        for &(i, e, c) in self.path.iter().rev() {
            t.visit(c as usize, 1, v, v * v);
            proven = t.heard(i as usize, e as usize, c as usize, proven);
            v = -v;
        }
        t.visit(self.base, 1, v, v * v);
        // (as in the other search in a loop of its own, and not for a node that went to its capture first)
        for (d, &(i, ..)) in self.path.iter().enumerate() {
            // SAFETY: an atomic while threads run.
            if unsafe { word(&raw mut (*t.node(i as usize)).moves).load(Relaxed) } != 0 {
                t.plan(i as usize, if d == 0 { self.k - self.done - 1 } else { 0 });
            }
        }
        (self.done, self.sum, self.squares, self.proven) = (self.done + 1, self.sum + v, self.squares + v * v, proven);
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
        (self.base, self.done, self.sum, self.squares, self.proven) = (0, 0, 0.0, 0.0, 0);
        self.k = k;
        t.came(0).fetch_add(k, Relaxed);
        if k < 2 {
            return;
        }
        let mut i = 0;
        // SAFETY: the rules at the top of this file; a node with visited moves has all it needs.
        unsafe {
            while word(&raw mut (*t.node(i)).moves).load(Acquire) != 0 {
                let (at, cols) = t.look(i, k);
                let e = pick(t.cfg, &at, cols);
                if e >= at.seen {
                    return;
                }
                let x = word(cols.child(e)).load(Relaxed);
                let c = (x & INDEX) as usize;
                if x != c as u32 || t.sums(c).0 < t.cfg.batch_at || t.state(c).load(Acquire) != 0 || (*t.node(c)).terminal {
                    return;
                }
                t.came(c).fetch_add(k, SeqCst);
                t.share(i, e, c);
                t.way(i).store(NONE as u64, Relaxed);
                self.stem.push((i as u32, e as u32, c as u32));
                self.keys.push((*t.node(i)).key);
                (i, self.base) = (c, c);
            }
        }
    }

    /// The nodes above `base` hear of the batch: of its `k` simulations `done` were made.
    fn finish(&mut self, k: u32) {
        let t = self.t;
        let (n, mut v, mut proven) = (self.done, self.sum, self.proven);
        let less = k - n;
        for (d, &(i, e, c)) in self.stem.iter().rev().enumerate() {
            let (i, e, c) = (i as usize, e as usize, c as usize);
            // (`base` has its own visits already)
            if d > 0 && n > 0 {
                t.visit(c, n, v, self.squares);
            }
            if less > 0 {
                t.came(c).fetch_sub(less, SeqCst);
                t.share(i, e, c);
            }
            proven = t.heard(i, e, c, proven);
            t.way(i).store(NONE as u64, Relaxed);
            v = -v;
        }
        if !self.stem.is_empty() && n > 0 {
            t.visit(0, n, v, self.squares);
        }
        if less > 0 {
            t.came(0).fetch_sub(less, Relaxed);
        }
    }

    /// Takes back a simulation that cannot go on.
    fn undo(&mut self) {
        let t = self.t;
        for &(i, e, c) in self.path.iter().rev() {
            t.came(c as usize).fetch_sub(1, SeqCst);
            t.share(i as usize, e as usize, c as usize);
        }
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
            let n = t.node(0);
            if AtomicI8::from_ptr(&raw mut (*n).proven).load(Relaxed) != 0 && (t.cfg.early_stop || t.cfg.deadline.is_some()) {
                return true;
            }
            if !t.cfg.early_stop {
                return false;
            }
            let seen = AtomicU8::from_ptr(&raw mut (*n).seen).load(Acquire) as usize;
            let c = t.cols(0);
            let (mut a, mut b) = (0u32, 0u32);
            for k in 0..seen {
                let v = t.sums((word(c.child(k)).load(Relaxed) & INDEX) as usize).0;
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

/// Copies the kept part of a tree with several threads (`FastTree::reroot_crew`), each to chunks of its own.
struct Mover<'a> {
    from: &'a Space,
    /// The blocks of `from`, whose word 3 takes the block's new place.
    blocks: *mut u32,
    t: &'a Shared<'a>,
    nodes: Range<usize>,
    priors: Range<usize>,
    more: Range<usize>,
}

impl Mover<'_> {
    /// Node `i` of the old tree at a new place, its columns and block still the old ones.
    /// (Room for all of the old tree was made.)
    fn node(&mut self, i: usize) -> u32 {
        let t = self.t;
        let to = Worker::take(&mut self.nodes, t, 0, CHUNK, 1, |r| r.for_each(|i| unsafe { (*t.node(i)).moves = 0 })).expect("room for the kept tree");
        // SAFETY: a place of this thread's own.
        unsafe {
            t.node(to).write(*self.from.nodes.at(i));
            t.boards.add(to).write(*self.from.boards.at(i));
            (*t.node(to)).go = NONE;
        }
        to as u32
    }

    /// Columns, block and children of node `i` of the new tree; `todo` gets the children that have some themselves.
    fn rest(&mut self, i: usize, mut todo: impl FnMut(u32, u32)) {
        let t = self.t;
        // SAFETY: the node is this thread's alone; the old tree does not change but for the blocks'
        // word 3; a block in the new one is complete before its place is given out.
        unsafe {
            let n = t.node(i);
            if (*n).moves != 0 {
                let b = self.blocks.add((*n).moves as usize);
                let place = word(b.add(3));
                let mut to = place.load(Acquire);
                if to == 0 {
                    let k = Space::words((*n).n as usize);
                    let at = Worker::take(&mut self.priors, t, 1, WORDS, k + 8, |_| ()).expect("room for the kept tree");
                    let new = t.priors.add(at);
                    for x in [0, 1, 2].into_iter().chain(HEAD..k) {
                        *new.add(x) = *b.add(x);
                    }
                    (*new.add(3), *new.add(4)) = (0, i as u32);
                    to = match place.compare_exchange(0, at as u32, AcqRel, Acquire) {
                        Ok(_) => {
                            t.seen((*n).key, |s| s.iter_mut().filter(|e| e.key == (*n).key).for_each(|e| e.moves = at as u32));
                            at as u32
                        }
                        Err(theirs) => theirs,
                    };
                }
                (*n).moves = to;
            }
            let cap = (*n).cap();
            if cap > INLINE {
                let to = Worker::take(&mut self.more, t, 2, WORDS, 4 * cap, |_| ()).expect("room for the kept tree");
                std::ptr::copy_nonoverlapping(self.from.more.buf.as_ptr().add((*n).more() as usize), t.more.add(to), 4 * cap);
                (*n).slot = to as u32 | cap.trailing_zeros();
            }
            let cols = t.cols(i);
            for e in 0..(*n).seen as usize {
                let c = *cols.child(e);
                let to = self.node((c & INDEX) as usize);
                let child = t.node(to as usize);
                *cols.child(e) = to | c & !INDEX;
                // (threads may have left a column one visit old)
                *cols.mean(e) = (0.0 - (*child).vsum) / (*child).visits as f32;
                *cols.share(e) = *cols.prior(e) / (1.0 + (*child).visits as f32);
                if (*child).seen > 0 || (*child).moves != 0 {
                    todo((*child).visits, to);
                }
            }
        }
    }
}

/// What the threads' search does not know, beside `unsupported`.
pub fn refuses(cfg: &Config) -> Option<&'static str> {
    [(cfg.twin != 0, "twin"), (cfg.sub != 0, "sub"), (cfg.root_ptemp != 0.0, "root_ptemp")].iter().find(|x| x.0).map(|x| x.1)
}

impl FastTree {
    /// `reroot` with several threads: the tree is cut into pieces by visits, and each thread
    /// copies one after the other. The same tree with its nodes in another order.
    pub(super) fn reroot_crew(&mut self, root: usize, threads: usize) {
        let (old, new) = (&mut self.s, &mut self.spare);
        new.clear();
        let more = threads * WORDS * 2;
        new.nodes.reserve(old.nodes.len + threads * CHUNK);
        new.boards.reserve(old.nodes.len + threads * CHUNK);
        // (two threads may copy a block both)
        new.priors.reserve(old.priors.len + old.priors.len / 2 + more);
        new.more.reserve(old.more.len + more);
        let (blocks, old) = (old.priors.buf.as_mut_ptr() as usize, &*old);
        let shared = Shared::new(&self.cfg, 1, &self.history, new, &mut self.seen, std::mem::take(&mut self.locks), None, self.start);
        let mover = || Mover { from: old, blocks: blocks as *mut u32, t: &shared, nodes: 0..0, priors: 0..0, more: 0..0 };
        let mut first = mover();
        let mut pieces = std::collections::BinaryHeap::from([(old.nodes.at(root).visits, first.node(root))]);
        let small = old.nodes.at(root).visits / (16 * threads as u32);
        while let Some((_, i)) = pieces.peek().copied().filter(|p| p.0 > small.max(500)) {
            pieces.pop();
            first.rest(i as usize, |v, c| pieces.push((v, c)));
        }
        let pieces: Vec<u32> = pieces.into_sorted_vec().into_iter().rev().map(|p| p.1).collect();
        let next = AtomicUsize::new(0);
        let work = |mut m: Mover| {
            let mut todo = Vec::new();
            while let Some(&i) = pieces.get(next.fetch_add(1, Relaxed)) {
                todo.clear();
                todo.push(i);
                let mut at = 0;
                while at < todo.len() {
                    m.rest(todo[at] as usize, |_, c| todo.push(c));
                    at += 1;
                }
            }
        };
        if pieces.len() < 8 {
            work(first);
        } else {
            self.gang.run(threads, || work(first), &|_| work(mover()));
        }
        let (used, locks) = shared.end();
        self.locks = locks;
        new.set_len(used);
        std::mem::swap(&mut self.s, &mut self.spare);
        self.stale = true;
    }

    /// `search` with several threads, each with an evaluator of its own from `mk`.
    ///
    /// The threads stay for the next search (`gang`), and with them what the nets keep.
    pub fn search_crew<E: Evaluator>(&mut self, cfg: Config, root: &Board, history: &[u64], mk: &(dyn Fn() -> E + Sync), threads: usize, reuse: bool) -> (SearchReport, Counts) {
        assert!(unsupported(&cfg).is_none() && refuses(&cfg).is_none());
        let first = mk();
        // Blocks move when a tree is kept, or go. `Seen` must not name a place where
        // something else will be: it forgets them all, and `reroot` enters those kept.
        let clock = Instant::now();
        self.seen.buf.iter_mut().flatten().for_each(|e| e.moves = 0);
        let forgot = clock.elapsed().as_secs_f64() * 1e3;
        if !self.prepare(cfg, root, history, &first, reuse, threads) {
            // other rules: other ways
            (0..self.s.nodes.len).for_each(|i| self.s.nodes.at_mut(i).go = NONE);
        }
        self.stages[1] = forgot;
        let clock = Instant::now();
        if self.s.nodes.at(0).terminal {
            return (self.report(), Counts::default());
        }
        let sims = (self.cfg.simulations as usize).min(8_000_000);
        // More than any position takes on average (measured: 60 words of priors, 25 of columns).
        self.s.nodes.reserve(sims + threads * CHUNK);
        self.s.boards.reserve(sims + threads * CHUNK);
        self.s.priors.reserve(sims * 100 + threads * 2 * WORDS);
        self.s.more.reserve(sims * 100 + threads * 2 * WORDS);
        let batch = if threads > 1 { self.cfg.batch.clamp(1, 256) } else { 1 };
        let s = &mut self.s;
        let shared = Shared::new(&self.cfg, batch, &self.history, s, &mut self.seen, std::mem::take(&mut self.locks), self.room, self.start);
        self.stages[2] = clock.elapsed().as_secs_f64() * 1e3;
        let (clock, started) = (Instant::now(), AtomicU64::new(0));
        let blocks = std::sync::Mutex::new(std::mem::take(&mut s.free));
        let total = std::sync::Mutex::new(Counts::default());
        let work = |me: usize, eval: &dyn Evaluator, mine: [Vec<u32>; 9]| {
            let _alarm = Alarm(&shared.dead);
            let mut w = Worker { t: &shared, eval, nodes: 0..0, priors: 0..0, more: 0..0, blocks: mine, left: Default::default(), stem: Vec::new(), base: 0, path: Vec::new(), keys: Vec::new(), k: 0, done: 0, sum: 0.0, squares: 0.0, proven: 0, count: Counts::default() };
            w.work(me, threads);
            let mut all = blocks.lock().unwrap();
            all.iter_mut().zip(&mut w.blocks).for_each(|(a, b)| a.append(b));
            all.iter_mut().zip(&mut w.left).for_each(|(a, b)| a.append(b));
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
        let mine = std::mem::take(&mut *blocks.lock().unwrap());
        self.gang.run(threads, || work(0, &first, mine), &|me| {
            // also when `mk` panics
            let _alarm = Alarm(&shared.dead);
            let eval = mk();
            started.fetch_max(clock.elapsed().as_nanos() as u64, Relaxed);
            work(me, &eval, Default::default());
        });
        self.stages[3] = started.into_inner() as f64 / 1e6;
        let (used, locks) = shared.end();
        self.locks = locks;
        s.set_len(used);
        s.free = blocks.into_inner().unwrap();
        let count = total.into_inner().unwrap();
        (self.next_sim, self.stale) = (count.sims as usize, true);
        self.leaf_evals += count.evals as u32;
        let mut r = self.report();
        r.elapsed_ms = self.start.elapsed().as_secs_f64() * 1000.0;
        (r, count)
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

    fn config(sims: u32, early: bool) -> Config {
        Config { vspread: 1.0, vref: 0.25, ptemp: 1.2, fpu: 0.3, cpuct: 1.8, solver: true, gumbel_scale: 0.0, early_stop: early, ..cfg(sims) }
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

    /// Every node's numbers follow from its children's, and nothing is left locked or under way.
    fn check(t: &mut FastTree, exact: bool) {
        let (mut todo, mut count, mut old) = (vec![0usize], 0, 0);
        while let Some(i) = todo.pop() {
            count += 1;
            let n = *t.s.nodes.at(i);
            assert_eq!((n.state, n.lock), (0, 0));
            let c = t.s.cols(i);
            let (mut visits, mut sum, mut mass) = (0, 0f64, 0f32);
            for k in 0..n.seen as usize {
                // SAFETY: a visited move.
                let (prior, mean, share, child) = unsafe { (*c.prior(k), *c.mean(k), *c.share(k), (*c.child(k) & INDEX) as usize) };
                let d = *t.s.nodes.at(child);
                // (two threads can write a column in the wrong order; the next visit puts it right)
                old += (share != prior / (1.0 + d.visits as f32)) as usize;
                if n.moves == 0 {
                    // went to its capture, no policy yet
                    assert!(prior == 0.0 && n.seen == 1);
                } else {
                    assert_eq!(prior, t.s.prior_of(n.moves, k));
                }
                assert!(k < 2 || prior <= t.s.prior_of(n.moves, k - 1));
                old += (d.visits > 0 && mean != (0.0 - d.vsum) / d.visits as f32) as usize;
                let after = t.s.boards.at(i).play(if n.moves == 0 { n.quick.unwrap() } else { t.s.move_of(n.moves, k) });
                assert_eq!((after.hash(), d.key), (d.key, t.s.boards.at(child).hash()));
                visits += d.visits;
                sum -= d.vsum as f64;
                mass += prior;
                todo.push(child);
            }
            assert_eq!(if n.terminal { n.visits - 1 } else { visits }, n.edge_visits);
            assert!((mass - n.seen_prior).abs() < 1e-4);
            if n.terminal {
                assert_eq!(n.seen, 0);
            } else if i != 0 || n.visits > n.edge_visits {
                assert_eq!(n.visits, visits + 1);
                assert!((n.vsum as f64 - sum - n.value as f64).abs() < 0.02 * (1.0 + (n.visits as f64).sqrt()), "{} {sum} {}", n.vsum, n.value);
            }
        }
        assert!(count <= t.s.nodes.len);
        assert!(old <= if exact { 0 } else { 5 + count / 50 }, "{old} old columns in {count} nodes");
    }

    /// One thread: the same searches as without this file, also when the two take turns on one tree.
    #[test]
    fn one_thread_is_the_plain_search() {
        let eval = captures();
        for (fen, quick) in STARTS.into_iter().flat_map(|f| [(f, 0), (f, 100)]) {
            for sims in [60, 700, 5000] {
                let (mut one, mut crew, mut turns) = (FastTree::new(), FastTree::new(), FastTree::new());
                game(fen, if sims > 1000 { 24 } else { 80 }, |board, hist, ply| {
                    let c = Config { quick, ..config(sims, ply % 3 != 0) };
                    let want = one.search(c.clone(), board, hist, &eval, true);
                    let (got, count) = crew.search_crew(c.clone(), board, hist, &|| captures(), 1, true);
                    assert_eq!(visits(&got), visits(&want), "{fen} {sims} {ply}");
                    assert_eq!((got.leaf_evals, count.sims as usize), (want.leaf_evals, one.sims_done()));
                    let got = if ply % 2 == 0 { turns.search_crew(c, board, hist, &|| captures(), 1, true).0 } else { turns.search(c, board, hist, &eval, true) };
                    assert_eq!(visits(&got), visits(&want), "taking turns, {fen} {sims} {ply}");
                    check(&mut crew, true);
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
                let mut t = FastTree::new();
                let config = |sims, early| Config { batch, batch_at: 40, quick, ..config(sims, early) };
                game(fen, 30, |board, hist, ply| {
                    let sims = [50, 3000, 20000][ply % 3];
                    let (r, count) = t.search_crew(config(sims, ply % 2 == 0), board, hist, &|| captures(), threads, true);
                    if t.s.nodes.at(0).terminal {
                        return None;
                    }
                    if ply % 2 == 1 {
                        assert_eq!(count.sims, sims as u64);
                    }
                    check(&mut t, false);
                    r.best_move
                });
            }
        }
    }

    /// What a thread finds out about a move while another moves the node's columns
    /// to a larger block must not be lost: the parent would go on with the value
    /// given to moves not visited yet. (Without `renew` one move in fifty that
    /// was the last of a full block had it.)
    #[test]
    fn moved_columns_keep_the_values() {
        let (mut last, mut old, mut all) = (0u32, 0u32, [0u32; 2]);
        for (k, fen) in STARTS[..3].iter().cycle().take(12).enumerate() {
            let mut t = FastTree::new();
            t.search_crew(config(30_000, false), &Board::from_fen_plain(fen).unwrap(), &[], &|| noise(true), [2, 4][k % 2], true);
            for i in 0..t.s.nodes.len {
                let n = *t.s.nodes.at(i);
                if n.moves == 0 {
                    continue;
                }
                let c = t.s.cols(i);
                for e in 0..n.seen as usize {
                    // SAFETY: a visited move.
                    let (mean, share, prior, child) = unsafe { (*c.mean(e), *c.share(e), *c.prior(e), (*c.child(e) & INDEX) as usize) };
                    let d = t.s.nodes.at(child);
                    let wrong = mean != (0.0 - d.vsum) / d.visits as f32;
                    all[0] += (wrong || share != prior / (1.0 + d.visits as f32)) as u32;
                    all[1] += 1;
                    if e + 1 < n.seen as usize && e + 1 >= INLINE && (e + 1).is_power_of_two() && d.visits == 1 {
                        last += 1;
                        old += wrong as u32;
                    }
                }
            }
        }
        eprintln!("{old} of {last} lost; old columns of any kind: {} of {}", all[0], all[1]);
        assert!(last > 5_000 && old as f32 <= 2e-4 * last as f32, "{old} of {last}");
    }

    /// Two threads that come to a child at once must not leave the earlier of their
    /// two shares behind.
    #[test]
    fn shares_follow_the_visits() {
        let (mut old, mut all) = (0u32, 0u32);
        for fen in STARTS[..3].iter().cycle().take(20) {
            let mut t = FastTree::new();
            t.search_crew(config(20_000, false), &Board::from_fen_plain(fen).unwrap(), &[], &|| noise(true), 4, true);
            for i in 0..t.s.nodes.len {
                let c = t.s.cols(i);
                for e in 0..t.s.nodes.at(i).seen as usize {
                    // SAFETY: a visited move.
                    let (share, prior, child) = unsafe { (*c.share(e), *c.prior(e), (*c.child(e) & INDEX) as usize) };
                    old += (share != prior / (1.0 + t.s.nodes.at(child).visits as f32)) as u32;
                    all += 1;
                }
            }
        }
        eprintln!("{old} of {all} shares are old");
        assert!(all > 300_000 && old <= 20, "{old} of {all}");
    }

    /// Several threads copy the kept tree as one does.
    #[test]
    fn the_kept_tree_is_the_same() {
        // every node with its columns, children in order of their moves
        fn all(t: &mut FastTree) -> Vec<[u32; 9]> {
            let (mut out, mut todo) = (Vec::new(), vec![0usize]);
            while let Some(i) = todo.pop() {
                let (n, c) = (*t.s.nodes.at(i), t.s.cols(i));
                out.push([n.key as u32, n.visits, n.vsum.to_bits(), n.vsq.to_bits(), n.edge_visits, n.seen as u32, t.s.boards.at(i).hash() as u32, n.proven as u32, n.next.to_bits()]);
                for k in 0..n.seen as usize {
                    // SAFETY: a visited move.
                    unsafe {
                        out.push([*c.prior(k), *c.mean(k), *c.share(k), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0].map(f32::to_bits));
                        todo.push((*c.child(k) & INDEX) as usize);
                    }
                }
            }
            out
        }
        for fen in STARTS[..3].iter() {
            let board = Board::from_fen_plain(fen).unwrap();
            let [mut a, mut b] = [1, 1].map(|_| {
                let mut t = FastTree::new();
                t.search_crew(config(60_000, false), &board, &[], &|| noise(true), 1, true);
                t
            });
            let c = a.s.cols(0);
            // SAFETY: visited moves.
            let root = (0..a.s.nodes.at(0).seen as usize).map(|k| unsafe { *c.child(k) & INDEX } as usize).max_by_key(|&c| a.s.nodes.at(c).visits).unwrap();
            a.reroot(root);
            b.reroot_crew(root, 7);
            assert!(a.s.nodes.at(0).visits > 1_000);
            assert!(all(&mut a) == all(&mut b), "{fen}");
            check(&mut b, true);
            // the blocks are found again
            for t in [&mut a, &mut b] {
                let known = t.seen.buf.iter().flatten().filter(|e| e.moves != 0 && t.s.is_block_of(e.moves, e.key)).count();
                assert!(known > 100, "{known}");
            }
        }
    }

    /// A panic in one evaluator ends all threads.
    #[test]
    fn a_panic_ends_the_search() {
        struct Bad(std::sync::atomic::AtomicU32);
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
            FastTree::new().search_crew(config(1_000_000, false), &Board::from_fen_plain(STARTS[0]).unwrap(), &[], &|| &bad, 4, true);
        }));
        assert!(r.is_err());
    }

    /// Too little room ends the search early with a sound tree.
    #[test]
    fn a_full_tree_ends_the_search() {
        let mut t = FastTree::new();
        let board = Board::from_fen_plain(STARTS[1]).unwrap();
        t.room = Some(20_000);
        let (r, count) = t.search_crew(config(200_000, false), &board, &[], &|| noise(true), 4, true);
        assert!(count.sims > 5_000 && count.sims < 200_000 && r.best_move.is_some(), "{count:?}");
        check(&mut t, false);
        let mut t = FastTree::new();
        t.room = Some(20_000);
        let c = Config { batch: 8, batch_at: 40, ..config(200_000, false) };
        let (r, count) = t.search_crew(c, &board, &[], &|| noise(true), 4, true);
        assert!(count.sims > 5_000 && count.sims < 200_000 && r.best_move.is_some(), "{count:?}");
        check(&mut t, false);
    }
}
