//! The one-thread PUCT search with a compact tree. It makes exactly the
//! choices of `Tree` for the settings it follows (`unsupported`), and spends
//! its time on them instead of on memory: `Tree` reads four or five scattered
//! cache lines at every level of a descent and allocates for every node, here
//! a node with up to four visited moves is two neighbouring lines.
//!
//! * `Node`: 128 bytes. The visited moves are kept as columns (`Cols`), the first four in the node, more of them in a block
//!   of `more`. Means and priors over visits are computed when they are needed.
//! * `priors`: the moves of an expanded node, by falling prior as far as they are needed.
//!   Nodes with the same position share one block, so a transposition needs no
//!   move generation, no net and no memory for it.
//! * `Seen`: value and moves by position, a fixed table with old entries
//!   overwritten. Both depend on the position alone, so it changes no result.
//! * All of it lies in huge pages that stay between moves; what is left of the
//!   tree after a move is copied over to a second set (`reroot`).

use std::ops::Range;
use std::time::Instant;

mod gang;
mod team;
pub use team::{refuses, Counts, TeamTree};

use super::{spread_factor, terminal_value, Board, Config, Edge as OldEdge, Evaluator, Node as OldNode, SearchReport, Tree, NO_CHILD};
use crate::simd::prefetch;
use chesscore::hugemem::HugeBuf;
use chesscore::Move;

/// The setting of `cfg` that this search does not follow, if any.
pub fn unsupported(cfg: &Config) -> Option<&'static str> {
    // No `..` here: a new setting does not compile until it is refused below or followed.
    #[rustfmt::skip]
    let Config {
        root_puct, full_gumbel_interior, graph, best_mix, lcb, proven_mean, rep_count, max_nodes, clock_from, fpu_mean, mate1, solver,
        // followed
        simulations: _, cpuct: _, cgrow: _, cbase: _, fpu: _, ptemp: _, root_ptemp: _, twin: _, quick: _, sub: _, sub_at: _, sub_w: _, sub_scale: _, batch: _, batch_at: _, deadline: _, early_stop: _, stop_share: _, vspread: _, vref: _,
        // the summary of the root (`Tree::finish`)
        maxvisit_init: _, value_scale: _, use_mixed_value: _, rescale_values: _, seed: _, gumbel_scale,
        // details of refused settings
        max_considered: _, best_k: _, graph_eps: _, prune_by: _, halt: _,
    } = *cfg;
    [
        (!root_puct || full_gumbel_interior || gumbel_scale != 0.0, "Gumbel selection"),
        (graph, "the transposition graph"),
        (best_mix != 0.0, "best_mix"),
        (lcb != 0.0, "lcb"),
        (proven_mean, "proven_mean"),
        (rep_count, "rep_count"),
        (max_nodes != 0, "a memory limit"),
        (clock_from < 100.0, "clock_from"),
        (fpu_mean, "fpu_mean"),
        (mate1, "mate1"),
        (!solver, "no solver"),
    ]
    .iter()
    .find(|x| x.0)
    .map(|x| x.1)
}

/// A growing array in huge pages. It keeps its memory when emptied.
struct Pool<T: Copy> {
    buf: HugeBuf<T>,
    len: usize,
}

impl<T: Copy> Pool<T> {
    /// # Safety
    /// All-zero bytes must be a valid `T`.
    unsafe fn new(cap: usize) -> Self {
        // SAFETY: the caller's promise.
        Pool { buf: unsafe { HugeBuf::zeroed(cap) }, len: 0 }
    }

    /// Room for `n` more (and 8 behind them, for reading in vectors); the index of the first.
    #[inline(always)]
    fn take(&mut self, n: usize) -> usize {
        let at = self.len;
        if at + n + 8 > self.buf.len() {
            self.grow(at + n + 8);
        }
        self.len += n;
        at
    }

    #[cold]
    fn grow(&mut self, need: usize) {
        // SAFETY: as in `new`.
        let mut b = unsafe { HugeBuf::zeroed((2 * self.buf.len()).max(need)) };
        b[..self.len].copy_from_slice(&self.buf[..self.len]);
        self.buf = b;
    }

    #[inline(always)]
    fn at(&self, i: usize) -> &T {
        debug_assert!(i < self.len);
        // SAFETY: every index in the tree was given out by `take`.
        unsafe { self.buf.get_unchecked(i) }
    }

    #[inline(always)]
    fn at_mut(&mut self, i: usize) -> &mut T {
        debug_assert!(i < self.len);
        // SAFETY: as in `at`.
        unsafe { self.buf.get_unchecked_mut(i) }
    }
}

/// Words of a block of `n` moves as it is given out: a multiple of 8, so that it fits more others when it comes back.
/// (Behind the moves up to 7 words are read and not used: `rank_words`.)
const fn prior_words(n: usize) -> usize {
    (HEAD + n + n.div_ceil(2) + 7).next_multiple_of(8)
}

/// Elements for the nodes, the boards, and the words of `priors` and `more` of a tree of `limit` bytes, whatever it consists of:
/// the system gives the memory where it is used. With `false`: for a system that lends no memory, in the usual shares.
fn sizes(limit: Option<usize>, node: usize, lent: bool) -> [usize; 3] {
    // (64 million nodes, and as many words as 32 bits can name)
    let most = [1 << 26, u32::MAX as usize, u32::MAX as usize];
    let some = match (limit, lent) {
        (None, true) => most,
        (None, false) => [1 << 16, 1 << 21, 1 << 20],
        (Some(l), true) => [(l / node).max(1 << 12), (l / 4).max(1 << 17), (l / 4).max(1 << 16)],
        (Some(l), false) => [l / 100 * 74 / node, l / 400 * 20, l / 400 * 6],
    };
    [0, 1, 2].map(|i| (some[i] + 64).min(most[i]))
}

/// Blocks (place and size) to take out of `all`, each a run of neighbours of together `words` or more: their places in `all`, now sorted, and that size.
fn weld(all: &mut Vec<(u32, usize)>, words: usize) -> Vec<(Range<usize>, usize)> {
    all.sort_unstable();
    let (mut runs, mut from) = (Vec::new(), 0);
    while from < all.len() && runs.len() < 32 {
        let (mut to, mut size) = (from, 0);
        while to < all.len() && size < words && (to == from || all[to - 1].0 as usize + all[to - 1].1 == all[to].0 as usize) {
            size += all[to].1;
            to += 1;
        }
        if size >= words {
            runs.push((from..to, size));
            from = to;
        } else {
            from += 1;
        }
    }
    runs
}

const INLINE: usize = 4;
/// Top bits of a child's index: the child is proven lost, or won, for its side to move.
const LOST: u32 = 1 << 31;
const WON: u32 = 1 << 30;
const INDEX: u32 = WON - 1;
/// No child yet (`Node::go`).
const NEW: u32 = INDEX;
const MAX_NODES: usize = NEW as usize;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Node {
    key: u64,
    visits: u32,
    vsum: f32,
    vsq: f32,
    edge_visits: u32,
    /// The position's own evaluation, or the result of a finished game.
    value: f32,
    seen_prior: f32,
    /// Word of `priors` (0: no policy yet).
    moves: u32,
    /// Where the columns are: a word of `more`, a multiple of 32, plus the
    /// logarithm of their room. With room for `INLINE` they are in the node.
    slot: u32,
    /// Visited moves, and all moves (at most 218).
    seen: u8,
    n: u8,
    /// Place of `go` among the visited moves.
    edge: u8,
    proven: i8,
    terminal: bool,
    /// Some visited move has a proven child.
    any_proven: bool,
    /// The first unvisited move and its prior (-1: none, or no policy yet).
    next: f32,
    /// The next simulation that comes here goes to this child, or makes a new
    /// one (`NEW`). Found when the last one came back (`choose`): then all the
    /// nodes of its path are at hand and can be worked on side by side, while
    /// on the way down each would have to wait for the one above it.
    go: u32,
    next_move: Option<Move>,
    /// First move of a gaining capture line, for `Config::quick`.
    quick: Option<Move>,
    /// On the way of the simulation that is just being made (`Space::make_room`).
    held: u32,
    /// The columns of up to four visited moves.
    cols: [u32; 4 * INLINE],
}

impl Node {
    const NEW: Node = Node {
        key: 0, visits: 0, vsum: 0.0, vsq: 0.0, edge_visits: 0, value: 0.0, seen_prior: 0.0, moves: 0, slot: INLINE.trailing_zeros(),
        seen: 0, n: 0, edge: 0, proven: 0, terminal: false, any_proven: false, next: -1.0, go: NEW, next_move: None, quick: None, held: 0, cols: [0; 4 * INLINE],
    };

    /// Room of the columns.
    #[inline(always)]
    fn cap(&self) -> usize {
        1 << (self.slot & 31)
    }

    /// Word of `more` where the columns are, if `cap` is over `INLINE`.
    #[inline(always)]
    fn more(&self) -> u32 {
        self.slot & !31
    }
}
const _: () = assert!(std::mem::size_of::<Node>() == 128 && std::mem::offset_of!(Node, visits) == 8 && std::mem::offset_of!(Node, vsum) == 12 && std::mem::offset_of!(Node, cols) == 64);

/// Columns of a node's visited moves: prior, mean value, prior over visits + 1, child.
/// The visits of a move and the sum of its values are its child's own, the sum with
/// the other sign: the child has no other parent. The two columns that need a
/// division are kept up to date, for one move changes at a time and all are compared.
#[derive(Clone, Copy)]
struct Cols {
    p: *mut u32,
    cap: usize,
}

impl Cols {
    // SAFETY of all four: `p` points at `4 * cap` words of this tree and `i < cap`; the
    // borrow of the tree they came from ends before anything moves the memory.
    #[inline(always)]
    fn prior(self, i: usize) -> *mut f32 {
        unsafe { self.p.add(i) as *mut f32 }
    }
    #[inline(always)]
    fn mean(self, i: usize) -> *mut f32 {
        unsafe { self.p.add(self.cap + i) as *mut f32 }
    }
    #[inline(always)]
    fn share(self, i: usize) -> *mut f32 {
        unsafe { self.p.add(2 * self.cap + i) as *mut f32 }
    }
    #[inline(always)]
    fn child(self, i: usize) -> *mut u32 {
        unsafe { self.p.add(3 * self.cap + i) }
    }
}

/// The highest of the scores of `0..n` and the first place that has it, `L` (4 or 8) at a time.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
fn best_of<const L: usize>(n: usize, score: impl Fn(usize) -> f32) -> (f32, usize) {
    let (mut max, mut at) = ([f32::NEG_INFINITY; L], [0u32; L]);
    for k in (0..n).step_by(L) {
        let s: [f32; L] = std::array::from_fn(|l| score(k + l));
        for l in 0..L {
            let more = (s[l] > max[l]) & (((k + l) as u32) < n as u32);
            max[l] = if more { s[l] } else { max[l] };
            at[l] = if more { (k + l) as u32 } else { at[l] };
        }
    }
    // halves: the higher one, on ties the earlier place
    let mut w = L / 2;
    while w > 0 {
        for l in 0..w {
            let up = (max[l + w] > max[l]) | ((max[l + w] == max[l]) & (at[l + w] < at[l]));
            max[l] = if up { max[l + w] } else { max[l] };
            at[l] = if up { at[l + w] } else { at[l] };
        }
        w /= 2;
    }
    (max[0], at[0] as usize)
}

/// `best_of` the scores in `FastTree::pick`, four at a time.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn best_neon(c: Cols, n: usize, explore: f32) -> (f32, usize) {
    use std::arch::aarch64::*;
    // SAFETY: per the caller; a block has a multiple of 4 places.
    unsafe {
        let (mut max, mut at) = (vdupq_n_f32(f32::NEG_INFINITY), vdupq_n_u32(0));
        let mut ids = vld1q_u32([0u32, 1, 2, 3].as_ptr());
        let end = vdupq_n_u32(n as u32);
        for k in (0..n).step_by(4) {
            let s = vaddq_f32(vld1q_f32(c.mean(k)), vmulq_n_f32(vld1q_f32(c.share(k)), explore));
            let more = vandq_u32(vcgtq_f32(s, max), vcltq_u32(ids, end));
            max = vbslq_f32(more, s, max);
            at = vbslq_u32(more, ids, at);
            ids = vaddq_u32(ids, vdupq_n_u32(4));
        }
        let top = vmaxvq_f32(max);
        let best = vminvq_u32(vbslq_u32(vceqq_f32(max, vdupq_n_f32(top)), at, vdupq_n_u32(u32::MAX)));
        (top, best as usize)
    }
}

/// Words before the priors of a block: key (2), number of moves and (high half) of those in place, the nodes that use it, its
/// size with (high half) a number for `walk`, and a node with this position, the first or the most visited one (`twin`).
const HEAD: usize = 6;

/// What a position needs that depends on nothing else.
#[derive(Clone, Copy)]
#[repr(C)]
struct Entry {
    key: u64,
    value: f32,
    /// Block of `priors`, 0 if there is none; checked against the key there,
    /// for blocks are used again.
    moves: u32,
}

/// The table of positions with `seen` entries, or as many as fit into an eighth of `limit`; and what is left of that (at least what a few nodes need).
fn room_for_seen(limit: Option<usize>, seen: usize) -> (Seen, Option<usize>) {
    let limit = limit.map(|l| l.max(8 << 20));
    let seen = Seen::new(limit.map_or(seen, |l| seen.min((l / 8 / 16 + 1).next_power_of_two() / 2)));
    let left = limit.map(|l| l - seen.buf.len() * std::mem::size_of::<[Entry; 4]>());
    (seen, left)
}

struct Seen {
    buf: HugeBuf<[Entry; 4]>,
}

impl Seen {
    fn new(entries: usize) -> Seen {
        // SAFETY: zeroes are an entry of key 0.
        Seen { buf: unsafe { HugeBuf::zeroed((entries / 4).next_power_of_two()) } }
    }

    #[inline(always)]
    fn set(&mut self, key: u64) -> &mut [Entry; 4] {
        let i = key as usize & (self.buf.len() - 1);
        // SAFETY: a power of two, at least 1, and `i` below it.
        unsafe { self.buf.get_unchecked_mut(i) }
    }

    #[inline(always)]
    fn get(&mut self, key: u64) -> Option<&mut Entry> {
        self.set(key).iter_mut().find(|e| e.key == key)
    }

    /// The newest entry of a set is its first, the oldest goes.
    #[inline(always)]
    fn put(&mut self, e: Entry) {
        let s = self.set(e.key);
        s.copy_within(0..3, 1);
        s[0] = e;
    }
}

/// `Space::rank` of the block of `n` moves at `block`, the first `done` of them in place: how many are now.
#[inline(always)]
unsafe fn rank_words(block: *mut u32, n: usize, mut done: usize, k: usize) -> usize {
    // SAFETY: the caller's block, with room for 8 more words behind it.
    unsafe {
        let p = block.add(HEAD) as *mut f32;
        let m = p.add(n) as *mut Move;
        while done <= k {
            // (read in eights: what lies behind the priors is read too and not used, though threads may be writing there)
            let past = |i: usize| cfg!(feature = "race-check") && done + i >= n;
            let best = done + best_of::<8>(n - done, |i| if past(i) { 0.0 } else { *p.add(done + i) }).1;
            std::ptr::swap(p.add(done), p.add(best));
            std::ptr::swap(m.add(done), m.add(best));
            done += 1;
        }
    }
    done
}

/// The legal moves of a position and their priors, in the order of the moves.
fn priors_of(cfg: &Config, board: &chesscore::Position, eval: &dyn Evaluator, priors: &mut [f32; 256]) -> chesscore::MoveList {
    let legal = board.legal_list();
    // (an only move has prior 1 whatever the policy says)
    let logits = if legal.len() == 1 { vec![0.0] } else { eval.policy(&Board::from_core_plain(*board), &legal) };
    // `softmax_shifted` of the logits over `ptemp`
    let priors = &mut priors[..legal.len()];
    let temp = cfg.ptemp;
    priors.iter_mut().zip(&logits).for_each(|(p, &l)| *p = if temp == 1.0 { l } else { l / temp });
    let max = priors.iter().fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
    priors.iter_mut().for_each(|p| *p = (*p - max).exp());
    let sum: f32 = priors.iter().sum();
    priors.iter_mut().for_each(|p| *p /= sum);
    legal
}

/// A value of a column.
#[inline(always)]
unsafe fn read(p: *mut u32) -> u32 {
    // SAFETY: the caller's.
    unsafe { *p }
}

/// What `pick` needs of a node beside its columns.
struct At {
    /// `spread_factor`, or 1 without `vspread`.
    spread: f32,
    edge_visits: u32,
    value: f32,
    seen_prior: f32,
    next: f32,
    seen: usize,
    n: usize,
    any_proven: bool,
}

/// `Tree::pick_puct_edge`: the visited move to follow, or the number of
/// visited moves for the next new one.
#[inline(always)]
fn pick(cfg: &Config, node: &At, cols: Cols) -> usize {
    let n = node.seen;
    let mut c = cfg.cpuct;
    if cfg.cgrow != 0.0 {
        c += cfg.cgrow * (1.0 + node.edge_visits as f32 / cfg.cbase).ln();
    }
    let c = c * node.spread * (node.edge_visits.max(1) as f32).sqrt();
    let fpu = node.value - cfg.fpu * node.seen_prior.sqrt();
    // SAFETY: `n` visited moves have their columns filled.
    let score = |k: usize| unsafe { f32::from_bits(read(cols.mean(k).cast())) + c * f32::from_bits(read(cols.share(k).cast())) };
    let (mut best, mut top) = (0usize, f32::NEG_INFINITY);
    if node.any_proven {
        for k in 0..n {
            let mut s = score(k);
            // SAFETY: as above.
            match unsafe { read(cols.child(k)) } & !INDEX {
                LOST => return k,
                WON => s -= 1e9,
                _ => {}
            }
            if s > top {
                (top, best) = (s, k);
            }
        }
    } else {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: the columns of `n` visited moves; NEON is baseline.
        {
            (top, best) = unsafe { best_neon(cols, n, c) };
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            // (a block has a multiple of 4, or of 8, places; those past `n` hold anything)
            (top, best) = if cols.cap == INLINE { best_of::<4>(n, score) } else { best_of::<8>(n, score) };
        }
    }
    if n < node.n && fpu + c * node.next > top {
        best = n;
    }
    best
}

struct Space {
    nodes: Pool<Node>,
    boards: Pool<chesscore::Position>,
    priors: Pool<u32>,
    more: Pool<u32>,
    /// Blocks of `more` to be used again, by the logarithm of their room; those of `priors`, by their size in 8 words.
    free: [Vec<u32>; 9],
    blocks: Vec<Vec<u32>>,
    /// Blocks of `priors` that a node has changed for one of its own (`settle`): other nodes with the position may still want them in this search.
    later: Vec<u32>,
    /// Places of nodes that hold nothing, and nodes that nothing leads to any more with all that hangs below them: those are
    /// taken apart when a place is needed (`salvage`).
    slots: Vec<u32>,
    fallen: Vec<u32>,
    /// Bytes for the tree and how many of them are not taken; no limit: `usize::MAX`.
    limit: usize,
    left: usize,
    /// Bytes that only blocks may take (`spare`).
    spare: usize,
    /// Nodes of the tree (too many after `make_room`, until the next `walk`).
    live: usize,
    /// Number of the last `walk`, which the blocks of the tree bear.
    round: u32,
    /// Visits below which nodes were last emptied.
    below: u32,
    /// The way of the simulation that is being made (nodes and moves), and the node it is at.
    path: Vec<(u32, u32)>,
    now: u32,
}

/// Bytes of a node with its board.
/// Bytes that only blocks may take, most of them only blocks of `more`: if nodes took all, a block could be had only by emptying many nodes.
const SPARE: usize = 1 << 20;
/// The same for a large limit: 7% of it. (With 16 and 32 MB, and up to 15 times more simulations than fit, blocks of `more` took 4 to 8%; with 1 MB for any
/// limit they ran out in long games, and branches fell until two thirds of the places of nodes were empty.)
fn spare(limit: usize) -> usize {
    (limit / 100 * 7).max(SPARE)
}
const NODE: usize = std::mem::size_of::<Node>() + std::mem::size_of::<chesscore::Position>();

impl Space {
    fn new(limit: Option<usize>) -> Space {
        let [n, p, m] = sizes(limit, NODE, true);
        // SAFETY: all of them plain numbers; `boards` is only read where it was written.
        let (nodes, boards, priors, more) = unsafe {
            if let (Some(a), Some(b), Some(c), Some(d)) = (HugeBuf::reserved(n), HugeBuf::reserved(n), HugeBuf::reserved(p), HugeBuf::reserved(m)) {
                (Pool { buf: a, len: 0 }, Pool { buf: b, len: 0 }, Pool { buf: c, len: 0 }, Pool { buf: d, len: 0 })
            } else {
                let [n, p, m] = sizes(limit, NODE, false);
                (Pool::new(n), Pool::new(n), Pool::new(p), Pool::new(m))
            }
        };
        let limit = limit.unwrap_or(usize::MAX);
        let mut s = Space { nodes, boards, priors, more, free: Default::default(), blocks: vec![Vec::new(); prior_words(218) / 8 + 1], later: Vec::new(), slots: Vec::new(), fallen: Vec::new(), limit, left: 0, spare: if limit == usize::MAX { 0 } else { spare(limit) }, live: 0, round: 1, below: 3, path: Vec::new(), now: 0 };
        s.clear();
        s
    }

    fn clear(&mut self) {
        self.nodes.len = 0;
        self.boards.len = 0;
        self.priors.len = 16; // block 0 means none
        self.more.len = 0;
        self.free.iter_mut().for_each(Vec::clear);
        self.blocks.iter_mut().for_each(Vec::clear);
        self.later.clear();
        self.slots.clear();
        self.fallen.clear();
        self.path.clear();
        (self.left, self.live, self.below, self.now) = (self.limit, 0, 3, 0);
        // (the table of positions still names blocks)
        self.round = self.round % 0xffff + 1;
    }

    /// `n` elements of new memory, `bytes` in all, if there are so many.
    #[inline(always)]
    fn fresh<T: Copy>(pool: &mut Pool<T>, left: &mut usize, n: usize, bytes: usize, most: usize) -> Option<usize> {
        if bytes > *left || pool.len + n + 8 > most {
            return None;
        }
        if *left != usize::MAX {
            *left -= bytes;
        }
        Some(pool.take(n))
    }

    /// The branches of node `i` fall, its blocks are free.
    #[inline(always)]
    fn strip(&mut self, i: usize) {
        let c = self.cols(i);
        let n = self.nodes.at(i);
        let (seen, cap, more, moves) = (n.seen as usize, n.cap(), n.more(), n.moves);
        // SAFETY: visited moves.
        self.fallen.extend((0..seen).map(|e| unsafe { *c.child(e) } & INDEX));
        if cap > INLINE {
            self.free[cap.trailing_zeros() as usize].push(more);
        }
        if moves != 0 {
            self.part(moves);
        }
    }

    /// One user of a block of priors less.
    #[inline(always)]
    fn part(&mut self, block: u32) {
        let b = block as usize;
        self.priors.buf[b + 3] -= 1;
        if self.priors.buf[b + 3] == 0 {
            self.blocks[(self.priors.buf[b + 4] & 0xffff) as usize / 8].push(block);
        }
    }

    fn part_later(&mut self) {
        while let Some(b) = self.later.pop() {
            self.part(b);
        }
    }

    /// The place of a fallen node, whose branches fall in its stead and whose blocks are free.
    #[inline(always)]
    fn salvage(&mut self) -> Option<usize> {
        let i = self.fallen.pop()? as usize;
        self.strip(i);
        if let Some(&next) = self.fallen.last() {
            prefetch(self.nodes.buf.as_ptr().wrapping_add(next as usize), 1);
        }
        Some(i)
    }

    /// A place for a node: what fell is used before new memory, and when there is neither the least visited branches fall.
    #[inline(always)]
    fn node(&mut self) -> usize {
        self.live += 1;
        loop {
            if let Some(i) = self.slots.pop() {
                return i as usize;
            }
            if let Some(i) = self.salvage() {
                return i;
            }
            if self.left >= NODE + self.spare && self.boards.len < MAX_NODES.min(1 << 26) - 64 {
                if let Some(i) = Self::fresh(&mut self.nodes, &mut self.left, 1, NODE, usize::MAX) {
                    self.boards.take(1);
                    return i;
                }
            }
            self.make_room();
        }
    }

    /// A block of `priors` for `n` moves, used by one node, its head written but for the number of moves in place (0).
    fn moves(&mut self, key: u64, n: usize, node: usize) -> usize {
        let words = prior_words(n);
        let at = loop {
            if let Some(b) = self.blocks[words / 8].pop() {
                break b as usize;
            }
            if self.left >= 4 * words + self.spare / 8 * 7 {
                if let Some(b) = Self::fresh(&mut self.priors, &mut self.left, words, 4 * words, u32::MAX as usize) {
                    self.priors.buf[b + 4] = words as u32;
                    break b;
                }
            }
            if let Some(b) = self.blocks[words / 8 + 1..].iter_mut().find_map(Vec::pop) {
                break b as usize;
            }
            if let Some(i) = self.salvage() {
                self.slots.push(i as u32);
                continue;
            }
            // (smaller ones side by side)
            let mut all = Vec::new();
            self.blocks.iter_mut().enumerate().for_each(|(k, l)| all.extend(l.drain(..).map(|b| (b, 8 * k))));
            for (run, size) in weld(&mut all, words) {
                let b = all[run.start].0;
                all[run].iter_mut().for_each(|x| x.1 = 0);
                all.push((b, words));
                all.push((b + words as u32, size - words));
            }
            for (b, n) in all.into_iter().filter(|x| x.1 > 0) {
                let at = b as usize;
                (self.priors.buf[at], self.priors.buf[at + 1], self.priors.buf[at + 3], self.priors.buf[at + 4]) = (0, 0, 0, n as u32);
                self.blocks[n / 8].push(b);
            }
            if self.blocks[words / 8].is_empty() {
                self.make_room();
            }
        };
        let b = &mut self.priors.buf[at..at + HEAD];
        (b[0], b[1], b[2], b[3], b[4], b[5]) = (key as u32, (key >> 32) as u32, n as u32, 1, b[4] & 0xffff | self.round << 16, node as u32);
        at
    }

    /// A block of `more` for `cap` moves.
    fn block(&mut self, cap: usize) -> u32 {
        let k = cap.trailing_zeros() as usize;
        loop {
            if let Some(b) = self.free[k].pop() {
                return b;
            }
            if let Some(b) = Self::fresh(&mut self.more, &mut self.left, 4 * cap, 16 * cap, u32::MAX as usize) {
                return b as u32;
            }
            // (half of a larger one, or two of half the size)
            if let Some(j) = (k + 1..self.free.len()).find(|&j| !self.free[j].is_empty()) {
                let b = self.free[j].pop().unwrap();
                (k..j).for_each(|j| self.free[j].push(b + (4u32 << j)));
                return b;
            }
            if let Some(i) = self.salvage() {
                self.slots.push(i as u32);
                continue;
            }
            let mut all = Vec::new();
            self.free.iter_mut().enumerate().for_each(|(k, l)| all.extend(l.drain(..).map(|b| (b, 4usize << k))));
            let runs = weld(&mut all, 4 * cap);
            for (run, size) in runs {
                let b = all[run.start].0;
                all[run].iter_mut().for_each(|x| x.1 = 0);
                all.push((b, 4 * cap));
                // (what is left over, in blocks of 32 words and their doubles)
                let (mut at, mut rest) = (b + 4 * cap as u32, size - 4 * cap);
                while rest > 0 {
                    let n = 1 << rest.ilog2();
                    all.push((at, n));
                    (at, rest) = (at + n as u32, rest - n);
                }
            }
            all.into_iter().filter(|x| x.1 > 0).for_each(|(b, n)| self.free[n.trailing_zeros() as usize - 2].push(b));
            if self.free[k].is_empty() {
                self.make_room();
            }
        }
    }

    /// The branches with the fewest visits fall, about a tenth of the tree or more: their topmost node keeps its visits and its value and is a leaf again.
    /// Not the nodes that the simulation under way has passed.
    #[cold]
    fn make_room(&mut self) {
        self.part_later();
        let path: Vec<u32> = self.path.iter().map(|p| p.0).chain([self.now]).collect();
        path.iter().for_each(|&i| self.nodes.at_mut(i as usize).held = 1);
        let goal = (self.nodes.len / 10).max(1);
        let mut below = self.below.max(3);
        loop {
            let (mut freed, mut todo) = (0usize, vec![0u32]);
            while let Some(i) = todo.pop() {
                let c = self.cols(i as usize);
                for e in 0..self.nodes.at(i as usize).seen as usize {
                    // SAFETY: a visited move.
                    let k = (unsafe { *c.child(e) } & INDEX) as usize;
                    let n = self.nodes.at(k);
                    if n.visits >= below {
                        todo.push(k as u32);
                    } else if n.seen > 0 && n.held == 0 {
                        freed += n.visits as usize - 1;
                        self.strip(k);
                        let n = self.nodes.at_mut(k);
                        // (not proven any more: the move that proved it is gone, and the node may become the root. What its parent knows stays.)
                        *n = Node { key: n.key, visits: n.visits, vsum: n.vsum, vsq: n.vsq, edge_visits: n.edge_visits, value: n.value, ..Node::NEW };
                    }
                }
            }
            if freed >= goal || below > 1 << 24 {
                assert!(!self.fallen.is_empty(), "no room for one simulation");
                // (next time where it was enough, or a little lower)
                self.below = if freed > 3 * goal { below * 2 / 3 } else { below };
                break;
            }
            below += below.div_ceil(2);
        }
        path.iter().for_each(|&i| self.nodes.at_mut(i as usize).held = 0);
    }

    /// Every node of the tree, level by level.
    fn all(&mut self) -> Vec<u32> {
        let mut out = if self.live > 0 { vec![0u32] } else { Vec::new() };
        let mut at = 0;
        while at < out.len() {
            let i = out[at] as usize;
            let c = self.cols(i);
            // SAFETY: visited moves.
            out.extend((0..self.nodes.at(i).seen as usize).map(|e| unsafe { *c.child(e) } & INDEX));
            at += 1;
        }
        out
    }

    #[inline(always)]
    fn cols(&mut self, i: usize) -> Cols {
        let n = self.nodes.at_mut(i);
        let cap = n.cap();
        if cap == INLINE {
            Cols { p: n.cols.as_mut_ptr(), cap }
        } else {
            let at = n.more() as usize;
            debug_assert!(at + 4 * cap <= self.more.len);
            // SAFETY: a block given out by `block`.
            Cols { p: unsafe { self.more.buf.as_mut_ptr().add(at) }, cap }
        }
    }

    /// Append a visited move to node `i`.
    #[inline(always)]
    fn append(&mut self, i: usize, prior: f32, child: u32) {
        let n = self.nodes.at(i);
        if n.seen as usize == n.cap() {
            self.widen(i);
        }
        let k = self.nodes.at(i).seen as usize;
        let c = self.cols(i);
        // SAFETY: `k` is below the capacity.
        unsafe {
            *c.prior(k) = prior;
            // (the first value fills them)
            *c.mean(k) = 0.0;
            *c.share(k) = prior;
            *c.child(k) = child;
        }
        let n = self.nodes.at_mut(i);
        n.seen += 1;
        n.seen_prior += prior;
        self.set_next(i);
    }

    /// `next` of node `i`, after a move was visited or the moves were found.
    #[inline(always)]
    fn set_next(&mut self, i: usize) {
        let n = self.nodes.at(i);
        let (block, k) = (n.moves, n.seen as usize);
        let next = if n.seen < n.n {
            self.rank(block, k);
            (Some(self.move_of(block, k)), self.prior_of(block, k))
        } else {
            (None, -1.0)
        };
        let n = self.nodes.at_mut(i);
        (n.next_move, n.next) = next;
    }

    #[cold]
    fn widen(&mut self, i: usize) {
        let (cap, n) = (self.nodes.at(i).cap(), self.nodes.at(i).seen as usize);
        let new = self.block(2 * cap);
        let from = self.cols(i);
        // SAFETY: two different blocks (or the node), both of their full size.
        unsafe {
            let to = Cols { p: self.more.buf.as_mut_ptr().add(new as usize), cap: 2 * cap };
            for c in 0..4 {
                std::ptr::copy_nonoverlapping(from.p.add(c * cap), to.p.add(c * 2 * cap), n);
            }
        }
        let old = self.nodes.at(i).more();
        if cap > INLINE {
            self.free[cap.trailing_zeros() as usize].push(old);
        }
        let n = self.nodes.at_mut(i);
        n.slot = new | (n.slot & 31) + 1;
    }

    /// Puts the moves of a block up to number `k` in their places by falling
    /// prior: each time the best of the rest (the first of equals) changes
    /// places with the first of the rest, as in `Tree`. Most nodes need only
    /// their first few moves, so they are not all sorted.
    #[inline(always)]
    fn rank(&mut self, block: u32, k: usize) {
        let b = block as usize;
        let (n, done) = ((self.priors.buf[b + 2] & 0xffff) as usize, (self.priors.buf[b + 2] >> 16) as usize);
        if k < done {
            return;
        }
        debug_assert!(k < n && b + Self::words(n) + 8 <= self.priors.buf.len());
        // SAFETY: a block of `n` moves, with room for 8 more words behind it (`Pool::take`).
        let done = unsafe { rank_words(self.priors.buf.as_mut_ptr().add(b), n, done, k) };
        self.priors.buf[b + 2] = (n | done << 16) as u32;
    }

    #[inline(always)]
    fn prior_of(&self, block: u32, i: usize) -> f32 {
        f32::from_bits(*self.priors.at(block as usize + HEAD + i))
    }

    fn move_of(&self, block: u32, i: usize) -> Move {
        let n = (*self.priors.at(block as usize + 2) & 0xffff) as usize;
        debug_assert!(i < n);
        // SAFETY: the moves follow the `n` priors, two to a word.
        unsafe { *(self.priors.buf.as_ptr().add(block as usize + HEAD + n) as *const Move).add(i) }
    }

    /// (Of a block that was in the tree when the search began, or was made since.)
    fn is_block_of(&self, block: u32, key: u64) -> bool {
        let b = block as usize;
        b >= 16 && b + HEAD <= self.priors.len && self.priors.buf[b] == key as u32 && self.priors.buf[b + 1] == (key >> 32) as u32 && self.priors.buf[b + 3] > 0 && self.priors.buf[b + 4] >> 16 == self.round
    }

    /// Words of a block of `n` moves: head, priors, moves.
    fn words(n: usize) -> usize {
        HEAD + n + n.div_ceil(2)
    }
}

/// A tree and all its memory, kept for the whole game.
pub struct FastTree {
    cfg: Config,
    s: Space,
    seen: Seen,
    keys: Vec<u64>,
    history: Vec<u64>,
    leaf_evals: u32,
    next_sim: usize,
    start: Instant,
    /// Positions whose value, and whose policy, had to be computed (profiling).
    pub computed: (u64, u64),
    /// Nodes kept from the search before (profiling).
    pub kept: usize,
    /// For `Config::sub`, made when first used.
    probe: Option<Box<crate::probe::Probe>>,
    /// Small searches done, their nodes and their time in ns (profiling).
    pub subs: (u64, u64, u64),
}

impl Default for FastTree {
    fn default() -> Self {
        Self::new()
    }
}

impl FastTree {
    pub fn new() -> FastTree {
        FastTree::with(None)
    }

    /// `limit`: bytes for all of the tree and the table of positions.
    pub fn with(limit: Option<usize>) -> FastTree {
        let (seen, limit) = room_for_seen(limit, 1 << 19);
        FastTree {
            cfg: Config::default(),
            s: Space::new(limit),
            seen,
            keys: Vec::new(),
            history: Vec::new(),
            leaf_evals: 0,
            next_sim: 0,
            start: Instant::now(),
            computed: (0, 0),
            kept: 0,
            probe: None,
            subs: (0, 0, 0),
        }
    }

    /// Forget the game and the evaluations.
    pub fn clear(&mut self) {
        self.s.clear();
        for b in self.seen.buf.iter_mut() {
            *b = [Entry { key: 0, value: 0.0, moves: 0 }; 4];
        }
    }

    /// Simulations of the last search.
    pub fn sims_done(&self) -> usize {
        self.next_sim
    }

    pub fn root_visits(&self) -> u32 {
        if self.is_empty() { 0 } else { self.s.nodes.at(0).visits }
    }

    /// Nodes of the tree.
    pub fn len(&self) -> usize {
        self.s.live
    }

    pub fn is_empty(&self) -> bool {
        self.s.live == 0
    }

    /// Bytes held for the tree, used or to be used again.
    pub fn bytes(&self) -> usize {
        self.s.nodes.len * NODE + 4 * (self.s.priors.len + self.s.more.len)
    }

    /// `TeamTree::usage`.
    pub fn usage(&mut self) -> ([usize; 5], [usize; 6]) {
        let all = self.s.all();
        let s = &self.s;
        let mut h = [0; 6];
        for &i in &all {
            let n = s.nodes.at(i as usize);
            h[match n.seen { 0 => 0, 1..=4 => 1, 5..=8 => 2, 9..=16 => 3, _ => 4 }] += 1;
            h[5] += (n.moves != 0) as usize;
        }
        ([all.len(), s.nodes.len * std::mem::size_of::<Node>(), s.boards.len * std::mem::size_of::<chesscore::Position>(), 4 * s.priors.len, 4 * s.more.len], h)
    }

    /// Nodes on two plies below the root, as `Tree::reuse` looks for the new
    /// root: same position, same fifty-move clock.
    fn find(&mut self, root: &Board) -> Option<usize> {
        if self.is_empty() {
            return None;
        }
        let (key, clock) = (root.hash(), root.halfmove_clock());
        let mut frontier = vec![0usize];
        for _ in 0..2 {
            let mut next = Vec::new();
            for &i in &frontier {
                let c = self.s.cols(i);
                for e in 0..self.s.nodes.at(i).seen as usize {
                    // SAFETY: below the number of visited moves.
                    next.push((unsafe { *c.child(e) } & INDEX) as usize);
                }
            }
            let found = next.iter().find(|&&c| {
                let n = self.s.nodes.at(c);
                !n.terminal && n.key == key && self.s.boards.at(c).halfmove_clock() == clock
            });
            if let Some(&c) = found {
                return Some(c);
            }
            frontier = next;
        }
        None
    }

    /// Keep what hangs below node `root`, which becomes node 0. Nothing moves but that node; the rest falls.
    fn reroot(&mut self, root: usize) {
        let s = &mut self.s;
        s.path.clear();
        s.now = 0;
        for _ in 0..2 {
            let before = s.fallen.len();
            // (the way to the new root does not fall, but the nodes on it are free)
            let (top, mut on) = (s.now as usize, None);
            s.strip(top);
            for k in before..s.fallen.len() {
                let c = s.fallen[k] as usize;
                let cols = s.cols(c);
                // SAFETY: visited moves.
                if c == root || (0..s.nodes.at(c).seen as usize).any(|e| (unsafe { *cols.child(e) } & INDEX) as usize == root) {
                    on = Some(k);
                    break;
                }
            }
            let c = s.fallen.swap_remove(on.expect("the new root is in the tree"));
            if top != 0 {
                s.slots.push(top as u32);
            }
            s.now = c;
            if c as usize == root {
                break;
            }
        }
        s.now = 0;
        *s.nodes.at_mut(0) = *s.nodes.at(root);
        *s.boards.at_mut(0) = *s.boards.at(root);
        s.slots.push(root as u32);
    }

    /// The blocks of the tree get a new number and their places in the table of positions: a position that only fell has no moves, as if it
    /// had never been there. Level by level: of two blocks of a position the one met last counts.
    fn walk(&mut self) {
        let s = &mut self.s;
        s.part_later();
        s.round = s.round % 0xffff + 1;
        let (mut now, mut then, mut count) = (vec![0u32], Vec::new(), 0);
        while !now.is_empty() {
            count += now.len();
            for &i in &now {
                let n = *s.nodes.at(i as usize);
                if n.moves != 0 {
                    let b = n.moves as usize;
                    if s.priors.buf[b + 4] >> 16 != s.round {
                        s.priors.buf[b + 4] = s.priors.buf[b + 4] & 0xffff | s.round << 16;
                        s.priors.buf[b + 5] = i;
                        if let Some(e) = self.seen.get(n.key) {
                            e.moves = n.moves;
                        }
                    } else if n.visits > s.nodes.at(s.priors.buf[b + 5] as usize).visits {
                        s.priors.buf[b + 5] = i;
                    }
                }
                if n.seen > 0 {
                    let c = s.cols(i as usize);
                    for e in 0..n.seen as usize {
                        // SAFETY: a visited move.
                        let k = unsafe { *c.child(e) } & INDEX;
                        prefetch(s.nodes.buf.as_ptr().wrapping_add(k as usize), 1);
                        then.push(k);
                    }
                }
            }
            std::mem::swap(&mut now, &mut then);
            then.clear();
        }
        s.live = count;
    }

    /// A new node for `board`; true if it needs an evaluation.
    #[inline(always)]
    fn add_node(&mut self, board: chesscore::Position, key: u64, repeated: bool) -> (usize, bool) {
        let first = self.is_empty();
        let i = self.s.node();
        // (a position that was evaluated once has moves)
        let known = self.seen.get(key).is_some();
        let stuck = !known && !board.has_legal_move();
        let draw = !stuck && !first && (repeated || board.halfmove_clock() >= 100 || board.insufficient_material());
        let value = if stuck { terminal_value(&Board::from_core_plain(board)) } else { 0.0 };
        let terminal = stuck || draw;
        *self.s.boards.at_mut(i) = board;
        *self.s.nodes.at_mut(i) = Node { key, value, terminal, proven: if terminal && value <= -1.0 { -1 } else { 0 }, ..Node::NEW };
        (i, !terminal)
    }

    /// Fills in the value of node `i`, from the table or from `eval`. Returns
    /// what its first simulation is worth: that value or, with `twin`, the mean
    /// of a node with the same position that was searched already (transposition
    /// values after Czech et al., "Monte-Carlo Graph Search for AlphaZero", 2020,
    /// without sharing the node).
    #[inline(always)]
    fn evaluate(&mut self, i: usize, eval: &dyn Evaluator) -> f32 {
        self.leaf_evals += 1;
        let key = self.s.nodes.at(i).key;
        let mut twin = 0;
        let v = match self.seen.get(key) {
            Some(e) => {
                twin = e.moves;
                e.value
            }
            None => {
                self.computed.0 += 1;
                let value = eval.evaluate(&Board::from_core_plain(*self.s.boards.at(i)), &[]).value;
                self.seen.put(Entry { key, value, moves: 0 });
                if self.cfg.quick > 0 {
                    self.s.nodes.at_mut(i).quick = eval.first_capture().filter(|c| c.1 >= self.cfg.quick).map(|c| c.0);
                }
                value
            }
        };
        let v = v.clamp(-1.0, 1.0);
        self.s.nodes.at_mut(i).value = v;
        if self.cfg.twin > 0 && twin != 0 && self.s.is_block_of(twin, key) {
            let t = self.s.nodes.at(self.s.priors.buf[twin as usize + 5] as usize);
            // (its place may be another's by now)
            if t.key != key {
                return v;
            }
            if t.proven != 0 {
                let p = t.proven;
                self.s.nodes.at_mut(i).proven = p;
                return p as f32;
            }
            if t.visits >= self.cfg.twin {
                return t.vsum / t.visits as f32;
            }
        }
        v
    }

    /// Give node `i` its moves: those of the same position elsewhere, or from the policy.
    fn expand(&mut self, i: usize, eval: &dyn Evaluator) {
        let key = self.s.nodes.at(i).key;
        let known = self.seen.get(key).map_or(0, |e| e.moves);
        if self.s.is_block_of(known, key) {
            let n = self.s.priors.buf[known as usize + 2] as u8;
            self.s.priors.buf[known as usize + 3] += 1;
            let node = self.s.nodes.at_mut(i);
            (node.moves, node.n) = (known, n);
            self.s.set_next(i);
            return;
        }
        self.computed.1 += 1;
        let board = *self.s.boards.at(i);
        let mut priors = [0f32; 256];
        let legal = priors_of(&self.cfg, &board, eval, &mut priors);
        let n = legal.len();
        let at = self.s.moves(key, n, i);
        let b = &mut self.s.priors.buf[at..];
        b[HEAD..HEAD + n].iter_mut().zip(&priors).for_each(|(b, p)| *b = p.to_bits());
        // SAFETY: `words` has the room; moves are two bytes.
        unsafe {
            let m = b.as_mut_ptr().add(HEAD + n) as *mut Move;
            std::ptr::copy_nonoverlapping(legal.as_ptr(), m, n);
        }
        let node = self.s.nodes.at_mut(i);
        (node.moves, node.n) = (at as u32, n as u8);
        self.s.set_next(i);
        match self.seen.get(key) {
            Some(e) => e.moves = at as u32,
            None => {
                let value = self.s.nodes.at(i).value;
                self.seen.put(Entry { key, value, moves: at as u32 });
            }
        }
    }

    /// The capture for the second visit of node `i`, if it goes there without the policy.
    #[inline(always)]
    fn quick(&mut self, i: usize) -> Option<Move> {
        let n = self.s.nodes.at(i);
        let (Some(mv), true, key) = (n.quick, n.seen == 0 && i != 0, n.key) else { return None };
        let known = self.seen.get(key).map_or(0, |e| e.moves);
        (!self.s.is_block_of(known, key)).then_some(mv)
    }

    /// Node `i` went to its capture first and has its moves now: that one
    /// takes the first place, in a block of its own if it is not the best.
    #[cold]
    fn settle(&mut self, i: usize) {
        let n = self.s.nodes.at(i);
        let (from, mv, count) = (n.moves, n.quick, n.n as usize);
        let at = (0..count).find(|&k| Some(self.s.move_of(from, k)) == mv).expect("the capture is a legal move");
        if at > 0 {
            let to = self.s.moves(self.s.nodes.at(i).key, count, i);
            self.s.priors.buf.copy_within(from as usize + HEAD..from as usize + Space::words(count), to + HEAD);
            self.s.later.push(from);
            // SAFETY: the block's `count` priors and moves.
            unsafe {
                let p = self.s.priors.buf.as_mut_ptr().add(to + HEAD);
                std::ptr::swap(p, p.add(at));
                let m = p.add(count) as *mut Move;
                std::ptr::swap(m, m.add(at));
            }
            self.s.nodes.at_mut(i).moves = to as u32;
        }
        let block = self.s.nodes.at(i).moves;
        self.s.priors.buf[block as usize + 2] = count as u32 | (self.s.priors.buf[block as usize + 2] >> 16).max(1) << 16;
        let p = self.s.prior_of(block, 0);
        let c = self.s.cols(i);
        // SAFETY: the one visited move.
        unsafe {
            let v = self.s.nodes.at((*c.child(0) & INDEX) as usize).visits as f32;
            *c.prior(0) = p;
            *c.share(0) = p / (1.0 + v);
        }
        self.s.nodes.at_mut(i).seen_prior = p;
        self.s.set_next(i);
        self.choose(i);
    }

    /// `Config::root_ptemp`: the root's priors at that temperature, softmax(l / t) being softmax(l / T) to the power
    /// T / t. In a block of its own: other nodes with this position keep theirs. (Once for each root: `find` never
    /// gives the root itself, and the next search does not see its block.)
    #[cold]
    fn temper_root(&mut self, eval: &dyn Evaluator) {
        if self.s.nodes.at(0).moves == 0 {
            self.expand(0, eval);
            if self.s.nodes.at(0).seen == 1 {
                self.settle(0); // it was visited once, by its capture
            }
        }
        let (from, n, seen) = (self.s.nodes.at(0).moves as usize, self.s.nodes.at(0).n as usize, self.s.nodes.at(0).seen as usize);
        let to = self.s.moves(self.s.nodes.at(0).key, n, 0);
        self.s.priors.buf.copy_within(from + HEAD..from + Space::words(n), to + HEAD);
        self.s.priors.buf[to + 2] = self.s.priors.buf[from + 2];
        self.s.part(from as u32);
        let power = self.cfg.ptemp / self.cfg.root_ptemp;
        let priors = &mut self.s.priors.buf[to + HEAD..to + HEAD + n];
        let sum: f32 = priors.iter().map(|&p| f32::from_bits(p).powf(power)).sum();
        priors.iter_mut().for_each(|p| *p = (f32::from_bits(*p).powf(power) / sum).to_bits());
        self.s.nodes.at_mut(0).moves = to as u32;
        let c = self.s.cols(0);
        let mut mass = 0.0;
        for k in 0..seen {
            // (a visited move has the same number in the block and in the columns)
            let p = self.s.prior_of(to as u32, k);
            mass += p;
            // SAFETY: visited moves.
            unsafe {
                *c.prior(k) = p;
                *c.share(k) = p / (1.0 + self.s.nodes.at((*c.child(k) & INDEX) as usize).visits as f32);
            }
        }
        self.s.nodes.at_mut(0).seen_prior = mass;
        self.s.set_next(0);
        self.choose(0);
    }

    #[inline(always)]
    fn pick(&mut self, i: usize) -> usize {
        let cols = self.s.cols(i);
        let n = self.s.nodes.at(i);
        let at = At {
            spread: if self.cfg.vspread > 0.0 { spread_factor(&self.cfg, n.visits, n.vsum, n.vsq) } else { 1.0 },
            edge_visits: n.edge_visits, value: n.value, seen_prior: n.seen_prior, next: n.next, seen: n.seen as usize, n: n.n as usize, any_proven: n.any_proven,
        };
        pick(&self.cfg, &at, cols)
    }

    /// `Tree::backup_from`.
    #[inline(always)]
    fn backup(&mut self, leaf: usize, value: f32) {
        let mut v = value;
        let l = self.s.nodes.at_mut(leaf);
        l.visits += 1;
        l.vsum += v;
        l.vsq += v * v;
        let mut proven = l.proven;
        // the visits and the sum of the node below
        let (mut n, mut sum) = (l.visits as f32, l.vsum);
        for k in (0..self.s.path.len()).rev() {
            let (i, e) = (self.s.path[k].0 as usize, self.s.path[k].1 as usize);
            v = -v;
            let c = self.s.cols(i);
            // SAFETY: a visited move of the node.
            unsafe {
                *c.mean(e) = (0.0 - sum) / n;
                *c.share(e) = *c.prior(e) / (1.0 + n);
            }
            let node = self.s.nodes.at_mut(i);
            node.visits += 1;
            node.edge_visits += 1;
            node.vsum += v;
            node.vsq += v * v;
            (n, sum) = (node.visits as f32, node.vsum);
            if proven != 0 {
                // SAFETY: as above.
                unsafe {
                    let x = c.child(e);
                    *x = *x & INDEX | if proven == -1 { LOST } else { WON };
                }
                node.any_proven = true;
                if node.proven != 0 {
                    proven = 0; // known already, and so is what follows above it
                } else if proven == -1 {
                    node.proven = 1;
                    proven = 1;
                // SAFETY: as above.
                } else if node.seen == node.n && (0..node.n as usize).all(|x| unsafe { *c.child(x) } & !INDEX == WON) {
                    node.proven = -1;
                    proven = -1;
                } else {
                    proven = 0;
                }
            }
        }
        // In a loop of its own: read as vectors right after single values in
        // them were written, the columns would have to wait for the cache.
        for k in 0..self.s.path.len() {
            self.choose(self.s.path[k].0 as usize);
        }
    }

    /// `Config::sub`, after a backup: the nodes of the path that have just
    /// reached `sub_at` visits, the lowest first. Not the root.
    #[inline(never)]
    fn small_searches(&mut self) {
        let mut changed = false;
        for k in (1..self.s.path.len()).rev() {
            let n = self.s.nodes.at(self.s.path[k].0 as usize);
            if n.visits == self.cfg.sub_at && n.proven == 0 {
                changed |= self.small_search(k);
            }
        }
        if changed {
            for k in 0..self.s.path.len() {
                self.choose(self.s.path[k].0 as usize);
            }
        }
    }

    /// A small search at node `k` of the path; false if it gave no score.
    fn small_search(&mut self, k: usize) -> bool {
        let t = Instant::now();
        let i = self.s.path[k].0 as usize;
        let board = Board::from_core_plain(*self.s.boards.at(i));
        // the positions before this one: the game's, and the path's
        let mut before = self.history.clone();
        before.extend_from_slice(&self.keys[..k]);
        let probe = self.probe.get_or_insert_with(Default::default);
        let Some(r) = probe.run(&board, &before, self.cfg.sub, None) else { return false };
        self.subs = (self.subs.0 + 1, self.subs.1 + r.nodes, self.subs.2 + t.elapsed().as_nanos() as u64);
        let v = if r.score.abs() > 20_000 { r.score.signum() as f32 } else { (r.score as f32 / self.cfg.sub_scale).tanh() };
        let n = self.s.nodes.at(i);
        let mut delta = self.cfg.sub_w * (v * n.visits as f32 - n.vsum);
        self.shift(i, delta);
        for j in (0..k).rev() {
            let (p, e) = (self.s.path[j].0 as usize, self.s.path[j].1 as usize);
            let child = self.s.nodes.at(self.s.path[j + 1].0 as usize);
            let mean = (0.0 - child.vsum) / child.visits as f32;
            // SAFETY: a visited move of the node.
            unsafe { *self.s.cols(p).mean(e) = mean };
            delta = -delta;
            self.shift(p, delta);
        }
        true
    }

    /// Add `delta` to the sum of values of node `i`, as if each of its values
    /// had moved by the same amount (their spread stays).
    fn shift(&mut self, i: usize, delta: f32) {
        let n = self.s.nodes.at_mut(i);
        n.vsq += delta * (2.0 * n.vsum + delta) / n.visits as f32;
        n.vsum += delta;
    }

    /// Where the next simulation goes from node `i`: after each change of it.
    #[inline(always)]
    fn choose(&mut self, i: usize) {
        let e = self.pick(i);
        // SAFETY: a visited move.
        let (go, few) = if e < self.s.nodes.at(i).seen as usize {
            let c = self.s.cols(i);
            // (about: the child has at most four visits)
            unsafe { (*c.child(e) & INDEX, 5.5 * *c.share(e) >= *c.prior(e)) }
        } else {
            (NEW, true)
        };
        // what the next simulation needs, if it comes this way
        let next = if go == NEW { i } else { go as usize };
        prefetch(self.s.nodes.buf.as_ptr().wrapping_add(next), 1);
        if few {
            prefetch(self.s.boards.buf.as_ptr().wrapping_add(next), 1);
        }
        let n = self.s.nodes.at_mut(i);
        (n.go, n.edge) = (go, e as u8);
    }

    /// One simulation; true if it evaluated a leaf.
    #[inline(always)]
    fn simulate(&mut self, eval: &dyn Evaluator) -> bool {
        self.s.path.clear();
        self.keys.clear();
        let mut i = 0usize;
        loop {
            let mut first = None;
            if self.s.nodes.at(i).moves == 0 {
                self.s.now = i as u32;
                first = self.quick(i);
                if first.is_none() {
                    self.expand(i, eval);
                    if self.s.nodes.at(i).seen == 1 {
                        self.settle(i);
                    }
                }
            }
            let node = self.s.nodes.at(i);
            let (e, go) = (node.edge as usize, node.go);
            self.s.path.push((i as u32, e as u32));
            self.keys.push(node.key);
            if go != NEW {
                i = go as usize;
                prefetch(self.s.nodes.buf.as_ptr().wrapping_add(i), 1);
                if self.s.nodes.at(i).terminal {
                    self.backup(i, self.s.nodes.at(i).value);
                    if self.cfg.sub > 0 {
                        self.small_searches();
                    }
                    return false;
                }
                continue;
            }
            let node = self.s.nodes.at(i);
            let (Some(mv), prior) = first.map_or((node.next_move, node.next), |m| (Some(m), 0.0)) else { unreachable!("a new child without a move") };
            let board = self.s.boards.at(i).play(mv);
            let key = board.hash();
            prefetch(self.seen.set(key), 1);
            let repeated = self.history.contains(&key) || self.keys.contains(&key);
            let (child, open) = self.add_node(board, key, repeated);
            self.s.append(i, prior, child as u32);
            let v = if open { self.evaluate(child, eval) } else { self.s.nodes.at(child).value };
            self.backup(child, v);
            if self.cfg.sub > 0 {
                self.small_searches();
            }
            return open;
        }
    }

    /// Every simulation's end below the root moves with at least `least` of the
    /// visits, for scoring other evaluations on this tree (without `twin` a
    /// move's value is the mean over them): per move the move, its visits, the
    /// sum of the finished games' results (for the side to move at the root), and
    /// the open positions, each with whether the root's side is to move there.
    #[allow(clippy::type_complexity)]
    pub fn ends(&mut self, least: f32) -> Vec<(Move, u32, f32, Vec<(chesscore::Position, bool)>)> {
        let root = *self.s.nodes.at(0);
        let c = self.s.cols(0);
        let mut out = Vec::new();
        for k in 0..root.seen as usize {
            // SAFETY: a visited move.
            let child = unsafe { *c.child(k) & INDEX };
            let n = self.s.nodes.at(child as usize).visits;
            if (n as f32) < least * root.edge_visits as f32 {
                continue;
            }
            let (mut done, mut open, mut todo) = (0.0, Vec::new(), vec![(child, false)]);
            while let Some((i, ours)) = todo.pop() {
                let node = *self.s.nodes.at(i as usize);
                if node.terminal {
                    done += node.visits as f32 * if ours { node.value } else { -node.value };
                } else {
                    open.push((*self.s.boards.at(i as usize), ours));
                }
                let c = self.s.cols(i as usize);
                // SAFETY: visited moves.
                todo.extend((0..node.seen as usize).map(|e| (unsafe { *c.child(e) } & INDEX, !ours)));
            }
            out.push((self.s.move_of(root.moves, k), n, done, open));
        }
        out
    }

    /// The tree of one search backed up again by other rules (a measurement, after a search from an empty tree with one thread). For the root and each
    /// visited move of it (with its visits; `None`: the root): the values for the side to move at the root by
    /// 0 the mean, as the search has it; 1 the best visited move everywhere; 2 the most visited move everywhere; 3, 4, 5 the best move at nodes with 16, 64
    /// and 256 visits and the mean below; 6, 7 half the mean and half the best move at nodes with 16 and 64 visits; 8 the position's own value.
    /// For 3 to 7 a move counts as best only with a twentieth of the node's visits, and two at least.
    pub fn backed(&mut self) -> Vec<(Option<Move>, u32, [f32; 9])> {
        let n = self.len();
        let mut v = vec![[0f32; 9]; n];
        // (a child always stands behind its parent)
        for i in (0..n).rev() {
            let node = *self.s.nodes.at(i);
            let mean = node.vsum / node.visits.max(1) as f32;
            let mut x = [mean, node.value, node.value, mean, mean, mean, mean, mean, node.value];
            if node.seen > 0 && !node.terminal {
                let c = self.s.cols(i);
                // SAFETY: visited moves.
                let kids: Vec<usize> = (0..node.seen as usize).map(|k| (unsafe { *c.child(k) } & INDEX) as usize).collect();
                assert!(kids.iter().all(|&k| k > i));
                let visits = |k: usize| self.s.nodes.at(k).visits;
                let best = |r: usize, least: u32| kids.iter().filter(|&&k| visits(k) >= least).map(|&k| -v[k][r]).fold(f32::NEG_INFINITY, f32::max);
                x[1] = best(1, 1);
                x[2] = -v[*kids.iter().max_by_key(|&&k| visits(k)).expect("a move")][2];
                let least = (node.visits / 20).max(2);
                // the mean of the node's own value and its moves, these by the rule
                let again = |r: usize| (node.value + kids.iter().map(|&k| -v[k][r] * visits(k) as f32).sum::<f32>()) / (1 + kids.iter().map(|&k| visits(k)).sum::<u32>()) as f32;
                for (r, busy, lean) in [(3, 16, 1.0), (4, 64, 1.0), (5, 256, 1.0), (6, 16, 0.5), (7, 64, 0.5)] {
                    let b = best(r, least);
                    x[r] = if node.visits >= busy && b > f32::NEG_INFINITY { lean * b + (1.0 - lean) * again(r) } else { again(r) };
                }
            }
            if node.proven != 0 {
                x = [node.proven as f32; 9];
                x[0] = mean;
            }
            v[i] = x;
        }
        let root = *self.s.nodes.at(0);
        let c = self.s.cols(0);
        let mut out = vec![(None, root.visits, v[0])];
        // SAFETY: visited moves.
        out.extend((0..root.seen as usize).map(|k| { let j = (unsafe { *c.child(k) } & INDEX) as usize; (Some(self.s.move_of(root.moves, k)), self.s.nodes.at(j).visits, v[j].map(|x| -x)) }));
        out
    }

    /// Nodes that have their moves and at least `least` visits below them.
    pub fn busy(&mut self, least: u32) -> usize {
        self.s.all().into_iter().map(|i| i as usize).filter(|&i| self.s.nodes.at(i).moves != 0 && self.s.nodes.at(i).edge_visits >= least).count()
    }

    /// The visits of each move at the nodes with `least` visits or more, by position (of equal positions the most visited).
    pub fn shares(&mut self, least: u32) -> std::collections::HashMap<u64, Vec<(Move, u32)>> {
        let mut out = std::collections::HashMap::<u64, (u32, Vec<(Move, u32)>)>::new();
        for i in self.s.all().into_iter().map(|i| i as usize) {
            let node = *self.s.nodes.at(i);
            if node.moves == 0 || node.edge_visits < least || out.get(&node.key).is_some_and(|x| x.0 >= node.edge_visits) {
                continue;
            }
            let c = self.s.cols(i);
            // SAFETY: visited moves.
            let v = (0..node.seen as usize).map(|k| (self.s.move_of(node.moves, k), self.s.nodes.at((unsafe { *c.child(k) } & INDEX) as usize).visits)).collect();
            out.insert(node.key, (node.edge_visits, v));
        }
        out.into_iter().map(|(k, v)| (k, v.1)).collect()
    }

    /// `Tree::decided`.
    fn decided(&mut self) -> bool {
        let root = *self.s.nodes.at(0);
        if root.proven != 0 {
            return true;
        }
        let c = self.s.cols(0);
        let (mut a, mut b) = (0u32, 0u32);
        for k in 0..root.seen as usize {
            // SAFETY: a visited move.
            let v = self.s.nodes.at((unsafe { *c.child(k) } & INDEX) as usize).visits;
            if v > a {
                b = a;
                a = v;
            } else if v > b {
                b = v;
            }
        }
        let left = match self.cfg.deadline {
            Some(d) => {
                let now = Instant::now();
                let done = now.duration_since(self.start).as_secs_f64().max(1e-6);
                (self.next_sim as f64 / done * d.saturating_duration_since(now).as_secs_f64()) as u32
            }
            None => (self.cfg.simulations as usize).saturating_sub(self.next_sim) as u32,
        };
        a > b.saturating_add((left as f64 * self.cfg.stop_share as f64) as u32)
    }

    /// `search_reuse`. `reuse`: go on from the last search if `root` is in its tree.
    pub fn search(&mut self, cfg: Config, root: &Board, history: &[u64], eval: &dyn Evaluator, reuse: bool) -> SearchReport {
        assert!(unsupported(&cfg).is_none());
        let same = self.prepare(cfg, root, history, eval, reuse);
        if !same {
            self.s.all().into_iter().for_each(|i| if self.s.nodes.at(i as usize).moves != 0 { self.choose(i as usize) });
        }
        if self.s.nodes.at(0).terminal {
            return self.report();
        }
        if self.cfg.root_ptemp != 0.0 && self.cfg.root_ptemp != self.cfg.ptemp {
            self.temper_root(eval);
        }
        let (early, deadline, halt) = (self.cfg.early_stop, self.cfg.deadline, self.cfg.halt);
        let mut evals = 0u32;
        while self.next_sim < self.cfg.simulations as usize {
            if self.next_sim % 64 == 63 && halt.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            if let Some(d) = deadline {
                if self.next_sim % 64 == 63 && (Instant::now() >= d || self.s.nodes.at(0).proven != 0) {
                    break;
                }
            }
            let evaluated = self.simulate(eval);
            self.next_sim += 1;
            if evaluated {
                evals += 1;
                if evals % 16 == 0 && deadline.is_some_and(|d| Instant::now() >= d) || early && self.next_sim % 64 == 0 && self.decided() {
                    break;
                }
            }
        }
        self.report()
    }

    /// Settings, history and a tree with an evaluated root for a search; true if
    /// the settings that a choice depends on are those of the last search.
    fn prepare(&mut self, cfg: Config, root: &Board, history: &[u64], eval: &dyn Evaluator, reuse: bool) -> bool {
        assert!(eval.lazy());
        self.start = Instant::now();
        let rules = |c: &Config| [c.cpuct, c.cgrow, c.cbase, c.fpu, c.vspread, c.vref].map(f32::to_bits);
        let same = rules(&self.cfg) == rules(&cfg);
        self.cfg = cfg;
        self.history.clear();
        self.history.extend_from_slice(history);
        (self.leaf_evals, self.next_sim) = (0, 0);
        match if reuse { self.find(root) } else { None } {
            Some(i) => {
                self.reroot(i);
                self.walk();
                self.kept = self.len();
                self.start = Instant::now();
            }
            None => {
                self.kept = 0;
                self.s.clear();
                if self.add_node(*root.core(), root.hash(), false).1 {
                    self.evaluate(0, eval);
                }
            }
        }
        same
    }

    /// `Tree::finish` on a tree that has only this root.
    fn report(&mut self) -> SearchReport {
        let root = *self.s.nodes.at(0);
        if root.n > 0 {
            self.s.rank(root.moves, root.n as usize - 1);
        }
        let c = self.s.cols(0);
        let edges = (0..root.n as usize)
            .map(|k| {
                let (mv, prior) = (self.s.move_of(root.moves, k), self.s.prior_of(root.moves, k));
                let mut e = OldEdge { mv, prior, visits: 0, value_sum: 0.0, mean: 0.0, pu: prior, child: NO_CHILD, proven: 0, vl: 0 };
                if k < root.seen as usize {
                    // SAFETY: a visited move.
                    unsafe {
                        let child = self.s.nodes.at((*c.child(k) & INDEX) as usize);
                        (e.visits, e.value_sum) = (child.visits, 0.0 - child.vsum);
                        e.proven = match *c.child(k) & !INDEX { LOST => -1, WON => 1, _ => 0 };
                    }
                    e.mean = e.value_sum / e.visits.max(1) as f32;
                }
                e
            })
            .collect::<Vec<_>>();
        let mut t = Tree::new(Config { simulations: 0, ..self.cfg.clone() }, &Board::from_core_plain(*self.s.boards.at(0)));
        t.gumbels = vec![0.0; edges.len()];
        t.leaf_evals = self.leaf_evals;
        t.start = self.start;
        if let Some(n) = t.nodes.first_mut() {
            *n = OldNode { edges, value: root.value, visits: root.visits, edge_visits: root.edge_visits, proven: root.proven, vsum: root.vsum, vsq: root.vsq, ..std::mem::replace(n, OldNode::empty()) };
        }
        let mut r = t.finish();
        r.nodes = self.len();
        r
    }
}

#[cfg(test)]
mod tests {
    use super::super::tree_rules::{cfg, noise};
    use super::*;

    /// (The report's priors are another softmax, summed in the order of the moves: last bits differ.)
    fn visits(r: &SearchReport) -> Vec<(String, u32, u32)> {
        let mut v: Vec<_> = r.edges.iter().filter(|e| e.visits > 0).map(|e| (Board::uci(e.mv), e.visits, e.q_value.to_bits())).collect();
        v.sort();
        v
    }

    /// Whole games with the tree kept from move to move: every search gives the
    /// move, the visits, the values and the node count of `search_reuse`.
    #[test]
    fn same_searches_as_the_tree() {
        let starts = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "8/8/8/4k3/8/3K4/4Q3/8 w - - 90 1",
            "7k/8/8/8/8/8/R7/1R5K w - - 0 1",
            "8/8/4k3/8/2q5/8/1p6/1K6 w - - 0 1",
        ];
        let eval = noise(true);
        for (g, fen) in starts.iter().enumerate() {
            for sims in [60, 700, 5000] {
                let mut board = Board::from_fen_plain(fen).unwrap();
                let (mut old, mut fast, mut hist): (Option<Tree>, _, Vec<u64>) = (None, FastTree::new(), Vec::new());
                for ply in 0..if sims > 1000 { 24 } else { 80 } {
                    let c = Config { cgrow: [0.0, 0.4, -0.3][g % 3], cbase: 1000.0, vspread: 1.0, vref: 0.25, ptemp: 1.2, fpu: 0.3, cpuct: 1.8, solver: true, gumbel_scale: 0.0, early_stop: ply % 3 != 0, ..cfg(sims) };
                    assert_eq!(unsupported(&c), None);
                    let prior = old.take().and_then(|t| Tree::reuse(t, c.clone(), &board));
                    let (want, tree) = super::super::search_reuse(c.clone(), &board, hist.clone(), &eval, prior);
                    let got = fast.search(c, &board, &hist, &eval, true);
                    if !fast.s.nodes.at(0).terminal { check(&mut fast); }
                    let at = format!("game {g}, {sims} simulations, ply {ply}, {}", board.to_fen());
                    assert_eq!(got.best_move.map(Board::uci), want.best_move.map(Board::uci), "{at}");
                    assert_eq!(visits(&got), visits(&want), "{at}");
                    assert_eq!((got.nodes, got.leaf_evals, fast.sims_done()), (want.nodes, want.leaf_evals, tree.sims_done()), "{at}");
                    old = Some(tree);
                    let Some(mv) = want.best_move else { break };
                    hist.push(board.hash());
                    board = board.play(mv);
                    if board.halfmove_clock() == 0 {
                        hist.clear();
                    }
                    if board.legal_moves().is_empty() {
                        break;
                    }
                }
            }
        }
    }

    /// The root of every search of a game has its priors at `root_ptemp`, once, also where the
    /// tree is kept; no other node has them.
    #[test]
    fn root_at_its_own_temperature() {
        let (eval, mut fast, mut hist) = (noise(true), FastTree::new(), Vec::new());
        let mut board = Board::from_fen_plain("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
        let c = Config { vspread: 1.0, vref: 0.25, ptemp: 1.2, root_ptemp: 1.8, fpu: 0.3, cpuct: 1.8, solver: true, gumbel_scale: 0.0, quick: 100, ..cfg(3000) };
        let mut kept = 0;
        for ply in 0..16 {
            let r = fast.search(c.clone(), &board, &hist, &eval, true);
            kept += (r.nodes > 3001) as u32;
            let mut want = [0f32; 256];
            let priors = |t: f32, out: &mut [f32; 256]| priors_of(&Config { ptemp: t, ..c.clone() }, board.core(), &eval, out);
            let legal = priors(1.8, &mut want);
            for e in &r.edges {
                let k = legal.iter().position(|&m| m == e.mv).unwrap();
                assert!((e.prior - want[k]).abs() < 1e-5, "ply {ply}, {}: {} for {}", Board::uci(e.mv), e.prior, want[k]);
            }
            // the columns, and the sums that `pick` reads
            let root = *fast.s.nodes.at(0);
            let cols = fast.s.cols(0);
            let mut mass = 0.0;
            for k in 0..root.seen as usize {
                // SAFETY: visited moves.
                let (p, share, child) = unsafe { (*cols.prior(k), *cols.share(k), *cols.child(k) & INDEX) };
                assert_eq!(p, fast.s.prior_of(root.moves, k), "ply {ply}, move {k}");
                assert_eq!(share, p / (1.0 + fast.s.nodes.at(child as usize).visits as f32), "ply {ply}, move {k}");
                mass += p;
            }
            assert!((mass - root.seen_prior).abs() < 1e-5);
            // a child of the root with moves: at the temperature of the tree
            for k in 0..root.seen as usize {
                // SAFETY: a visited move.
                let i = (unsafe { *cols.child(k) } & INDEX) as usize;
                let child = *fast.s.nodes.at(i);
                if child.moves != 0 && child.n > 1 {
                    let legal = priors_of(&c, fast.s.boards.at(i), &eval, &mut want);
                    let m = fast.s.move_of(child.moves, 0);
                    let at = legal.iter().position(|&x| x == m).unwrap();
                    assert!((fast.s.prior_of(child.moves, 0) - want[at]).abs() < 1e-5);
                }
            }
            let Some(mv) = r.best_move else { break };
            hist.push(board.hash());
            board = board.play(mv);
        }
        assert!(kept > 8, "the tree was kept in {kept} searches");
    }

    /// Every node's numbers follow from its children's, blocks have as many users as they count, and nothing is there twice.
    fn check(t: &mut FastTree) -> usize {
        let limited = t.s.limit != usize::MAX;
        let (all, mut met, mut users) = (t.s.all(), std::collections::HashSet::new(), std::collections::HashMap::<u32, u32>::new());
        t.s.later.iter().for_each(|&b| *users.entry(b).or_default() += 1);
        let mut below = t.s.fallen.clone();
        for &i in &all {
            let n = *t.s.nodes.at(i as usize);
            let c = t.s.cols(i as usize);
            let (mut visits, mut sum) = (0, 0f64);
            for k in 0..n.seen as usize {
                // SAFETY: visited moves.
                let (x, mean, share, prior) = unsafe { (*c.child(k), *c.mean(k), *c.share(k), *c.prior(k)) };
                let m = t.s.nodes.at((x & INDEX) as usize);
                assert_eq!((mean, share), ((0.0 - m.vsum) / m.visits as f32, prior / (1.0 + m.visits as f32)));
                assert_eq!(t.s.boards.at((x & INDEX) as usize).hash(), m.key);
                if n.moves != 0 {
                    assert_eq!(t.s.boards.at(i as usize).play(t.s.move_of(n.moves, k)).hash(), m.key);
                }
                visits += m.visits;
                sum -= m.vsum as f64;
            }
            assert!(n.edge_visits == visits || limited && n.edge_visits > visits);
            assert!(n.terminal || t.cfg.twin > 0 || n.edge_visits > visits || (n.vsum as f64 - sum - (n.visits - visits) as f64 * n.value as f64).abs() < 0.02 * (1.0 + (n.visits as f64).sqrt()), "{i} {} {visits} {} {} {sum} {} twin {}", n.visits, n.edge_visits, n.vsum, n.value, t.cfg.twin);
            let marks: Vec<u32> = (0..n.seen as usize).map(|k| unsafe { *c.child(k) } & !INDEX).collect();
            // (with `twin` the proof can be another node's)
            assert!(n.terminal || t.cfg.twin > 0 || n.proven == 0 || if n.proven == 1 { marks.contains(&LOST) } else { n.seen == n.n && marks.iter().all(|&m| m == WON) }, "proven {} without a reason", n.proven);
            assert!(n.go == NEW || (0..n.seen as usize).any(|k| unsafe { *c.child(k) } & INDEX == n.go));
        }
        let mut todo = all.clone();
        todo.append(&mut below);
        todo.extend(&t.s.slots);
        let (mut at, tree) = (0, all.len());
        while at < todo.len() {
            let i = todo[at];
            assert!(met.insert(i), "a node met twice");
            let slot = at >= tree + t.s.fallen.len() && at < tree + t.s.fallen.len() + t.s.slots.len();
            at += 1;
            if slot {
                continue;
            }
            let n = *t.s.nodes.at(i as usize);
            if n.moves != 0 {
                *users.entry(n.moves).or_default() += 1;
            }
            if n.cap() > INLINE {
                assert!(met.insert(1 << 31 | n.more()), "a block met twice");
            }
            if at > tree {
                let c = t.s.cols(i as usize);
                // SAFETY: visited moves.
                todo.extend((0..n.seen as usize).map(|k| unsafe { *c.child(k) } & INDEX));
            }
        }
        t.s.free.iter().flatten().for_each(|b| assert!(met.insert(1 << 31 | b), "a free block is used"));
        users.iter().for_each(|(&b, &n)| assert_eq!(t.s.priors.buf[b as usize + 3], n, "users of a block"));
        let mut once = std::collections::HashSet::new();
        assert!(t.s.blocks.iter().flatten().all(|b| !users.contains_key(b) && once.insert(*b)), "a free block is used");
        assert!(met.iter().filter(|&&i| i >> 31 == 0).count() == t.s.nodes.len, "a node is lost");
        tree
    }

    /// With a limit all simulations are made, the tree stays sound, and the limit is kept; whole games, the tree kept.
    #[test]
    fn a_limit_is_kept() {
        for (mb, twin) in [(8, 0), (16, 3), (128, 0)] {
            let (eval, mut fast, mut free) = (noise(true), FastTree::with(Some(mb << 20)), FastTree::new());
            let (mut board, mut hist, mut emptied) = (Board::from_fen_plain("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8").unwrap(), Vec::new(), 0);
            for ply in 0..30 {
                let sims = [150_000, 2_000, 60_000][ply % 3];
                let c = Config { vspread: 1.0, vref: 0.25, ptemp: 1.2, fpu: 0.3, cpuct: 1.8, cgrow: 0.5, solver: true, gumbel_scale: 0.0, early_stop: false, twin, ..cfg(sims) };
                let r = fast.search(c.clone(), &board, &hist, &eval, true);
                if fast.s.nodes.at(0).terminal {
                    break;
                }
                assert!(fast.sims_done() == sims as usize);
                assert!(fast.bytes() + fast.seen.buf.len() * 64 <= mb << 20);
                let n = check(&mut fast);
                emptied += (fast.root_visits() as usize > 2 * n) as u32;
                if mb == 128 {
                    let want = free.search(c, &board, &hist, &eval, true);
                    assert_eq!(visits(&r), visits(&want));
                }
                let Some(mv) = r.best_move else { break };
                hist.push(board.hash());
                board = board.play(mv);
                if board.legal_moves().is_empty() {
                    break;
                }
            }
            assert!(emptied > 0 || mb > 16);
        }
    }

    /// A node that was emptied has lost the move that proved it, so it is not proven any more: when the game gets there, the mate must be found again
    /// and not some move played because "it is won".
    #[test]
    fn an_emptied_win_is_played() {
        let start = Board::from_fen_plain("r1b2rk1/ppp2ppp/8/8/3Q4/2B5/PPP2PPP/R3R1K1 b - - 0 1").unwrap();
        for reply in ["f7f5", "c8e6", "a7a5", "h7h6", "b7b6"] {
            {
                let mut t = FastTree::with(Some(8 << 20));
                let c = |sims| Config { vspread: 1.0, vref: 0.25, ptemp: 1.2, fpu: 0.3, cpuct: 1.8, cgrow: 0.5, solver: true, gumbel_scale: 0.0, early_stop: false, ..cfg(sims) };
                t.search(c(100_000), &start, &[], &noise(true), true);
                check(&mut t);
                let mv = start.legal_moves().into_iter().find(|&m| Board::uci(m) == reply).unwrap();
                let next = start.play(mv);
                let r = t.search(c(3_000), &next, &[start.hash()], &noise(true), true);
                check(&mut t);
                let after = next.play(r.best_move.unwrap());
                assert!(after.legal_moves().is_empty() && terminal_value(&after) < 0.0, "{reply}: {:?}", r.best_move.map(Board::uci));
            }
        }
    }

    /// A limited tree goes on using its memory: it must not let branches fall for want of one kind of block while the places of nodes lie empty.
    #[test]
    fn a_limited_tree_stays_full() {
        let mut t = FastTree::with(Some(64 << 20));
        let (mut sizes, mut ply) = (Vec::new(), 0);
        let (mut board, mut hist) = (Board::from_fen_plain("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8").unwrap(), Vec::new());
        while ply < 14 {
            let c = Config { vspread: 1.0, vref: 0.25, ptemp: 1.2, fpu: 0.3, cpuct: 1.8, cgrow: 0.5, solver: true, gumbel_scale: 0.0, early_stop: false, ..cfg(350_000) };
            let r = t.search(c, &board, &hist, &noise(true), true);
            ply += 1;
            // (a small tree that was just begun fills it only after a while)
            if ply > 2 {
                let n = check(&mut t);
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
