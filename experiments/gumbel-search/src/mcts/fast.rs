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

    /// Room for `n` more without moving again. Memory is taken where it is used.
    fn reserve(&mut self, n: usize) {
        let need = self.len + n + 8;
        if need > self.buf.len() {
            // SAFETY: as in `new`.
            // (more than asked for: used pages stay with a buffer that stays)
            let mut b = unsafe { HugeBuf::reserved(2 * need) }.unwrap_or_else(|| {
                // Zeroed memory is used at once, all of it: 256 MB more at most.
                // A search that needs more ends early.
                let more = (n + 8).min((256 << 20) / std::mem::size_of::<T>());
                // SAFETY: as in `new`.
                unsafe { HugeBuf::zeroed(self.len + more) }
            });
            b[..self.len].copy_from_slice(&self.buf[..self.len]);
            self.buf = b;
        }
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
    /// (the columns are a cache line)
    _free: u32,
    /// The columns of up to four visited moves.
    cols: [u32; 4 * INLINE],
}

impl Node {
    const NEW: Node = Node {
        key: 0, visits: 0, vsum: 0.0, vsq: 0.0, edge_visits: 0, value: 0.0, seen_prior: 0.0, moves: 0, slot: INLINE.trailing_zeros(),
        seen: 0, n: 0, edge: 0, proven: 0, terminal: false, any_proven: false, next: -1.0, go: NEW, next_move: None, quick: None, _free: 0, cols: [0; 4 * INLINE],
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

/// Words before the priors of a block: key (2), number of moves and (high half) of those in place, new place while
/// copying, and a node with this position, the first or the most visited one (`twin`).
const HEAD: usize = 5;

/// Bit of a block's word 2, above the number of moves in place: its priors are the big net's (`FastTree::ask_big`).
const BIG: u32 = 1 << 31;
/// Another: the block is one node's own, with its visited moves in front; a new node with this position takes a copy that is not ranked yet (`expand`).
const OWN: u32 = 1 << 30;

/// What a position needs that depends on nothing else.
#[derive(Clone, Copy)]
#[repr(C)]
struct Entry {
    key: u64,
    value: f32,
    /// Block of `priors`, 0 if there is none; checked against the key there,
    /// for the blocks move when the tree does.
    moves: u32,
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
    priors_from(cfg, board, priors, |b, m| eval.policy(b, m))
}

/// `priors_of` from any policy.
#[inline(always)]
fn priors_from(cfg: &Config, board: &chesscore::Position, priors: &mut [f32; 256], policy: impl FnOnce(&Board, &[Move]) -> Vec<f32>) -> chesscore::MoveList {
    let legal = board.legal_list();
    // (an only move has prior 1 whatever the policy says)
    let logits = if legal.len() == 1 { vec![0.0] } else { policy(&Board::from_core_plain(*board), &legal) };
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
    /// Freed blocks of `more`, by the logarithm of their size.
    free: [Vec<u32>; 9],
}

impl Space {
    fn new() -> Space {
        // SAFETY: all of them plain numbers; `boards` is only read where it was written.
        unsafe { Space { nodes: Pool::new(1 << 16), boards: Pool::new(1 << 16), priors: Pool::new(1 << 21), more: Pool::new(1 << 20), free: Default::default() } }
    }

    fn clear(&mut self) {
        self.nodes.len = 0;
        self.boards.len = 0;
        self.priors.len = 16; // block 0 means none
        self.more.len = 0;
        self.free.iter_mut().for_each(Vec::clear);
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

    fn block(&mut self, cap: usize) -> u32 {
        self.free[cap.trailing_zeros() as usize].pop().unwrap_or_else(|| self.more.take(4 * cap) as u32)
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
        let word = self.priors.buf[b + 2];
        let (n, done) = ((word & 0xffff) as usize, ((word & !(BIG | OWN)) >> 16) as usize);
        if k < done {
            return;
        }
        debug_assert!(k < n && b + Self::words(n) + 8 <= self.priors.buf.len());
        // SAFETY: a block of `n` moves, with room for 8 more words behind it (`Pool::take`).
        let done = unsafe { rank_words(self.priors.buf.as_mut_ptr().add(b), n, done, k) };
        self.priors.buf[b + 2] = (n | done << 16) as u32 | word & (BIG | OWN);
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

    fn is_block_of(&self, block: u32, key: u64) -> bool {
        let b = block as usize;
        b >= 16 && b + HEAD <= self.priors.len && self.priors.buf[b] == key as u32 && self.priors.buf[b + 1] == (key >> 32) as u32
    }

    fn is_big(&self, block: u32) -> bool {
        self.priors.at(block as usize + 2) & BIG != 0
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
    /// The other set, empty between moves.
    spare: Space,
    seen: Seen,
    path: Vec<(u32, u32)>,
    keys: Vec<u64>,
    history: Vec<u64>,
    leaf_evals: u32,
    next_sim: usize,
    start: Instant,
    /// Positions whose value, and whose policy, had to be computed (profiling).
    pub computed: (u64, u64),
    /// The pair of policy nets (`MCTS_BIGAT`, or `MCTS_LATE` for measurements): a node has `Evaluator::early_policy` until it has this many visits, then `Evaluator::policy`, the big
    /// net, once (`ask_big`); the root has the big net at once. 0: off, one net. `u32::MAX`: the big net is never asked, for the root neither.
    big_at: u32,
    /// The visits at which `simulate` asks (`u32::MAX`: never).
    ask_at: u32,
    /// What the big net said about a position serves every new node with it. (Off in a test: the older tree without a cache does not do it.)
    share_big: bool,
    /// `MCTS_SETTLE=0`, for the match of question 109 only: as until then, a capture that one node went to first stands in front for new nodes too.
    share_own: bool,
    /// Positions the big net had to work out (profiling).
    pub asked: u64,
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
        let mut s = Space::new();
        s.clear();
        FastTree {
            cfg: Config::default(),
            s,
            spare: Space::new(),
            seen: Seen::new(1 << 19),
            path: Vec::new(),
            keys: Vec::new(),
            history: Vec::new(),
            leaf_evals: 0,
            next_sim: 0,
            start: Instant::now(),
            computed: (0, 0),
            big_at: 0,
            ask_at: u32::MAX,
            share_big: true,
            share_own: std::env::var("MCTS_SETTLE").map_or(true, |v| v != "0"),
            asked: 0,
            probe: None,
            subs: (0, 0, 0),
        }
    }

    /// The visits at which a node asks the big net (see `big_at`), before a search.
    pub fn set_pair(&mut self, at: u32) {
        (self.big_at, self.ask_at) = (at, if at == 0 { u32::MAX } else { at });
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
        if self.s.nodes.len == 0 { 0 } else { self.s.nodes.at(0).visits }
    }

    pub fn len(&self) -> usize {
        self.s.nodes.len
    }

    pub fn is_empty(&self) -> bool {
        self.s.nodes.len == 0
    }

    /// Nodes on two plies below the root, as `Tree::reuse` looks for the new
    /// root: same position, same fifty-move clock.
    fn find(&mut self, root: &Board) -> Option<usize> {
        if self.s.nodes.len == 0 {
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

    /// Keep what hangs below node `root`, which becomes node 0; the rest goes.
    fn reroot(&mut self, root: usize) {
        let (old, new) = (&mut self.s, &mut self.spare);
        new.clear();
        let copy = |old: &Space, new: &mut Space, i: usize| {
            let (a, b) = (new.nodes.take(1), new.boards.take(1));
            debug_assert_eq!(a, b);
            *new.nodes.at_mut(a) = *old.nodes.at(i);
            *new.boards.at_mut(b) = *old.boards.at(i);
            a
        };
        copy(old, new, root);
        let mut i = 0;
        while i < new.nodes.len {
            let n = *new.nodes.at(i);
            if n.moves != 0 {
                let b = n.moves as usize;
                let k = Space::words(n.n as usize);
                if old.priors.buf[b + 3] == 0 {
                    let to = new.priors.take(k);
                    new.priors.buf[to..to + k].copy_from_slice(&old.priors.buf[b..b + k]);
                    old.priors.buf[b + 3] = to as u32;
                    (new.priors.buf[to + 3], new.priors.buf[to + 4]) = (0, i as u32);
                    if let Some(e) = self.seen.get(n.key).filter(|_| old.priors.buf[b + 2] & OWN == 0 || self.share_own && (self.share_big || old.priors.buf[b + 2] & BIG == 0)) {
                        e.moves = to as u32;
                    }
                }
                let to = old.priors.buf[b + 3];
                new.nodes.at_mut(i).moves = to;
                let twin = new.priors.buf[to as usize + 4] as usize;
                if n.visits > new.nodes.at(twin).visits {
                    new.priors.buf[to as usize + 4] = i as u32;
                }
            }
            if n.cap() > INLINE {
                let k = 4 * n.cap();
                let to = new.block(n.cap());
                new.more.buf[to as usize..to as usize + k].copy_from_slice(&old.more.buf[n.more() as usize..n.more() as usize + k]);
                new.nodes.at_mut(i).slot = to | n.slot & 31;
            }
            for e in 0..n.seen as usize {
                // SAFETY: a visited move; the columns are read again after each node
                // is added, for that can move the nodes.
                unsafe {
                    let c = *new.cols(i).child(e);
                    let to = copy(old, new, (c & INDEX) as usize) as u32;
                    let cols = new.cols(i);
                    *cols.child(e) = to | (c & !INDEX);
                    if c & INDEX == n.go {
                        new.nodes.at_mut(i).go = to;
                    }
                }
            }
            i += 1;
        }
        std::mem::swap(&mut self.s, &mut self.spare);
    }

    /// A new node for `board`; true if it needs an evaluation.
    #[inline(always)]
    fn add_node(&mut self, board: chesscore::Position, key: u64, repeated: bool) -> (usize, bool) {
        let first = self.s.nodes.len == 0;
        let (i, j) = (self.s.nodes.take(1), self.s.boards.take(1));
        debug_assert_eq!(i, j);
        assert!(i < MAX_NODES, "the tree is full");
        // (a position that was evaluated once has moves)
        let known = self.seen.get(key).is_some();
        let stuck = !known && !board.has_legal_move();
        let draw = !stuck && !first && (repeated || board.halfmove_clock() >= 100 || board.insufficient_material());
        let value = if stuck { terminal_value(&Board::from_core_plain(board)) } else { 0.0 };
        let terminal = stuck || draw;
        *self.s.boards.at_mut(j) = board;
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
            let t = self.s.nodes.at(self.s.priors.buf[twin as usize + 4] as usize);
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
        let big = i == 0 && self.big_at != 0 && self.big_at != u32::MAX;
        if self.s.is_block_of(known, key) && (!big || self.s.is_big(known)) {
            let known = if self.s.priors.buf[known as usize + 2] & OWN != 0 { self.unranked(i, known) } else { known };
            let n = self.s.priors.buf[known as usize + 2] as u8;
            let node = self.s.nodes.at_mut(i);
            (node.moves, node.n) = (known, n);
            self.s.set_next(i);
            return;
        }
        let at = if self.big_at == 0 || big { self.new_block(i, big, |b, m| eval.policy(b, m)) } else { self.new_block(i, false, |b, m| eval.early_policy(b, m)) };
        let node = self.s.nodes.at_mut(i);
        (node.moves, node.n) = (at as u32, (self.s.priors.buf[at + 2] & 0xffff) as u8);
        self.s.set_next(i);
        if !big || self.share_big {
            self.remember(i, at as u32);
        }
    }

    /// A block with the moves of node `i` and their priors by `policy`, in the order of the moves.
    #[inline(always)]
    fn new_block(&mut self, i: usize, big: bool, policy: impl FnOnce(&Board, &[Move]) -> Vec<f32>) -> usize {
        self.computed.1 += 1;
        self.asked += big as u64;
        let (key, board) = (self.s.nodes.at(i).key, *self.s.boards.at(i));
        let mut priors = [0f32; 256];
        let legal = priors_from(&self.cfg, &board, &mut priors, policy);
        let n = legal.len();
        let at = self.s.priors.take(Space::words(n)); // (no gaps: an old block's key could be left in one)
        let b = &mut self.s.priors.buf[at..];
        (b[0], b[1], b[2], b[3], b[4]) = (key as u32, (key >> 32) as u32, n as u32 | if big { BIG } else { 0 }, 0, i as u32);
        b[HEAD..HEAD + n].iter_mut().zip(&priors).for_each(|(b, p)| *b = p.to_bits());
        // SAFETY: `words` has the room; moves are two bytes.
        unsafe {
            let m = b.as_mut_ptr().add(HEAD + n) as *mut Move;
            std::ptr::copy_nonoverlapping(legal.as_ptr(), m, n);
        }
        at
    }

    /// A copy of a block that is another node's own, for node `i` and all new ones with this position: no move has its place yet.
    #[cold]
    fn unranked(&mut self, i: usize, block: u32) -> u32 {
        let (from, n) = (block as usize, (self.s.priors.buf[block as usize + 2] & 0xffff) as usize);
        let to = self.s.priors.take(Space::words(n));
        self.s.priors.buf.copy_within(from..from + Space::words(n), to);
        (self.s.priors.buf[to + 2], self.s.priors.buf[to + 4]) = (n as u32 | self.s.priors.buf[from + 2] & BIG, i as u32);
        self.remember(i, to as u32);
        to as u32
    }

    /// New nodes with the position of node `i` take their moves from `block`.
    #[inline(always)]
    fn remember(&mut self, i: usize, block: u32) {
        let (key, value) = (self.s.nodes.at(i).key, self.s.nodes.at(i).value);
        match self.seen.get(key) {
            Some(e) => e.moves = block,
            None => self.seen.put(Entry { key, value, moves: block }),
        }
    }

    /// Node `i` has come to `ask_at` visits: from here on its priors are the big net's. In a block of its own, for its visited moves keep their
    /// places in front, and other nodes with this position have visited others; what the net said is kept for new nodes as well (`share_big`).
    #[inline(never)]
    fn ask_big(&mut self, i: usize, eval: &dyn Evaluator) {
        let (old, key, seen, n) = { let x = self.s.nodes.at(i); (x.moves, x.key, x.seen as usize, x.n as usize) };
        if self.s.is_big(old) {
            return; // a new node with this position since the net was asked
        }
        let known = self.seen.get(key).map_or(0, |e| e.moves);
        let from = if self.s.is_block_of(known, key) && self.s.is_big(known) {
            known as usize
        } else {
            let b = self.new_block(i, true, |b, m| eval.policy(b, m));
            if self.share_big {
                self.remember(i, b as u32);
            }
            b
        };
        // the node's moves in the order they have, with the new priors
        let to = self.s.priors.take(Space::words(n));
        self.s.priors.buf.copy_within(old as usize..old as usize + Space::words(n), to);
        (self.s.priors.buf[to + 2], self.s.priors.buf[to + 4]) = ((n | seen << 16) as u32 | BIG | OWN, i as u32);
        for k in 0..n {
            let mv = self.s.move_of(old, k);
            let j = (0..n).find(|&j| self.s.move_of(from as u32, j) == mv).expect("the same moves");
            self.s.priors.buf[to + HEAD + k] = self.s.priors.buf[from + HEAD + j];
        }
        let cols = self.s.cols(i);
        let mut mass = 0.0;
        for k in 0..seen {
            // (a visited move has the same number in the block and in the columns)
            let p = self.s.prior_of(to as u32, k);
            mass += p;
            // SAFETY: visited moves.
            unsafe {
                *cols.prior(k) = p;
                *cols.share(k) = p / (1.0 + self.s.nodes.at((*cols.child(k) & INDEX) as usize).visits as f32);
            }
        }
        let node = self.s.nodes.at_mut(i);
        (node.moves, node.seen_prior) = (to as u32, mass);
        self.s.set_next(i);
        self.choose(i);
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
            let to = self.s.priors.take(Space::words(count));
            self.s.priors.buf.copy_within(from as usize..from as usize + Space::words(count), to);
            self.s.priors.buf[to + 2] = count as u32 | self.s.priors.buf[from as usize + 2] & BIG | if self.share_own { OWN } else { 0 };
            self.s.priors.buf[to + 4] = i as u32;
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
        let word = self.s.priors.buf[block as usize + 2];
        self.s.priors.buf[block as usize + 2] = count as u32 | ((word & !(BIG | OWN)) >> 16).max(1) << 16 | word & (BIG | OWN);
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
        let to = self.s.priors.take(Space::words(n));
        self.s.priors.buf.copy_within(from..from + Space::words(n), to);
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
        for k in (0..self.path.len()).rev() {
            let (i, e) = (self.path[k].0 as usize, self.path[k].1 as usize);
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
        for k in 0..self.path.len() {
            self.choose(self.path[k].0 as usize);
        }
    }

    /// `Config::sub`, after a backup: the nodes of the path that have just
    /// reached `sub_at` visits, the lowest first. Not the root.
    #[inline(never)]
    fn small_searches(&mut self) {
        let mut changed = false;
        for k in (1..self.path.len()).rev() {
            let n = self.s.nodes.at(self.path[k].0 as usize);
            if n.visits == self.cfg.sub_at && n.proven == 0 {
                changed |= self.small_search(k);
            }
        }
        if changed {
            for k in 0..self.path.len() {
                self.choose(self.path[k].0 as usize);
            }
        }
    }

    /// A small search at node `k` of the path; false if it gave no score.
    fn small_search(&mut self, k: usize) -> bool {
        let t = Instant::now();
        let i = self.path[k].0 as usize;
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
            let (p, e) = (self.path[j].0 as usize, self.path[j].1 as usize);
            let child = self.s.nodes.at(self.path[j + 1].0 as usize);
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
        self.path.clear();
        self.keys.clear();
        let mut i = 0usize;
        loop {
            let mut first = None;
            if self.s.nodes.at(i).moves == 0 {
                first = self.quick(i);
                if first.is_none() {
                    self.expand(i, eval);
                    if self.s.nodes.at(i).seen == 1 {
                        self.settle(i);
                    }
                }
            }
            if self.s.nodes.at(i).visits == self.ask_at && first.is_none() {
                self.ask_big(i, eval);
            }
            let node = self.s.nodes.at(i);
            let (e, go) = (node.edge as usize, node.go);
            self.path.push((i as u32, e as u32));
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
    pub fn busy(&self, least: u32) -> usize {
        (0..self.len()).filter(|&i| self.s.nodes.at(i).moves != 0 && self.s.nodes.at(i).edge_visits >= least).count()
    }

    /// The visits of each move at the nodes with `least` visits or more, by position (of equal positions the most visited).
    pub fn shares(&mut self, least: u32) -> std::collections::HashMap<u64, Vec<(Move, u32)>> {
        let mut out = std::collections::HashMap::<u64, (u32, Vec<(Move, u32)>)>::new();
        for i in 0..self.len() {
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
            (0..self.s.nodes.len).for_each(|i| if self.s.nodes.at(i).moves != 0 { self.choose(i) });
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
                self.start = Instant::now();
            }
            None => {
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
        r.nodes = self.s.nodes.len;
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

    impl FastTree {
        fn with_pair(mut self, at: u32) -> FastTree {
            self.set_pair(at);
            self
        }
    }

    /// Two policies that have little to do with each other.
    struct Pair<E>(E);
    impl<E: Evaluator> Evaluator for Pair<E> {
        fn evaluate(&self, b: &Board, m: &[Move]) -> super::super::EvalOut {
            self.0.evaluate(b, m)
        }
        fn lazy(&self) -> bool {
            true
        }
        // (no two moves alike: nodes with one position share a block, so between equal priors this tree may take another move than the older one)
        fn policy(&self, b: &Board, m: &[Move]) -> Vec<f32> {
            self.0.policy(b, m).iter().enumerate().map(|(i, l)| l + i as f32 * 3e-6).collect()
        }
        fn early_policy(&self, b: &Board, m: &[Move]) -> Vec<f32> {
            self.0.policy(b, m).iter().enumerate().map(|(i, l)| (i as f32 * 1.7).sin() - 0.6 * l).collect()
        }
    }

    /// The pair of nets over whole games, the tree kept from move to move: the searches of the older tree (`MCTS_LATE` there), whatever the number of
    /// visits; and with the big net never asked those of the small one alone.
    #[test]
    fn pair_searches_as_the_older_tree() {
        let eval = Pair(noise(true));
        struct Small<'a, E>(&'a Pair<E>);
        impl<E: Evaluator> Evaluator for Small<'_, E> {
            fn evaluate(&self, b: &Board, m: &[Move]) -> super::super::EvalOut {
                self.0.evaluate(b, m)
            }
            fn lazy(&self) -> bool {
                true
            }
            fn policy(&self, b: &Board, m: &[Move]) -> Vec<f32> {
                self.0.early_policy(b, m)
            }
        }
        for (g, fen) in ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"].iter().enumerate() {
            for (at, sims) in [(2, 700), (16, 3000), (64, 5000), (u32::MAX, 3000)] {
                let mut board = Board::from_fen_plain(fen).unwrap();
                let (mut old, mut fast, mut hist): (Option<Tree>, _, Vec<u64>) = (None, FastTree { share_big: false, ..FastTree::new() }.with_pair(at), Vec::new());
                let mut alone = FastTree::new().with_pair(0);
                for ply in 0..24 {
                    let c = Config { cgrow: 0.4, cbase: 1000.0, vspread: 1.0, vref: 0.25, ptemp: 1.2, fpu: 0.3, cpuct: 1.8, solver: true, gumbel_scale: 0.0, early_stop: ply % 3 != 0, ..cfg(sims) };
                    let mut prior = old.take().and_then(|t| Tree::reuse(t, c.clone(), &board)).unwrap_or_else(|| Tree::new(c.clone(), &board));
                    prior.late_at = at;
                    let (want, tree) = super::super::search_reuse(c.clone(), &board, hist.clone(), &eval, Some(prior));
                    let asked = fast.asked;
                    let got = fast.search(c.clone(), &board, &hist, &eval, true);
                    let name = format!("game {g}, asked from {at}, {sims} simulations, ply {ply}, {}", board.to_fen());
                    assert_eq!(got.best_move.map(Board::uci), want.best_move.map(Board::uci), "{name}");
                    assert_eq!(visits(&got), visits(&want), "{name}");
                    assert_eq!((got.nodes, got.leaf_evals, fast.sims_done()), (want.nodes, want.leaf_evals, tree.sims_done()), "{name}");
                    if at == u32::MAX {
                        let one = alone.search(c, &board, &hist, &Small(&eval), true);
                        assert_eq!((visits(&got), got.nodes, fast.asked), (visits(&one), one.nodes, 0), "{name}");
                    } else {
                        assert!(fast.asked > asked || got.nodes < 100 || ply > 0, "{name}");
                    }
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
                assert!(at == u32::MAX || fast.asked > 100, "{} asked", fast.asked);
            }
        }
    }

    /// Offers a move at every position it values, as if it were a winning capture.
    struct Captures<E>(Pair<E>, std::cell::Cell<Option<Move>>);
    impl<E: Evaluator> Evaluator for Captures<E> {
        fn evaluate(&self, b: &Board, m: &[Move]) -> super::super::EvalOut {
            let legal = b.core().legal_list();
            self.1.set((b.core().hash() % 3 != 0 && legal.len() > 0).then(|| legal[b.core().hash() as usize % legal.len()]));
            self.0.evaluate(b, m)
        }
        fn first_capture(&self) -> Option<(Move, i32)> {
            self.1.get().map(|m| (m, 900))
        }
        fn lazy(&self) -> bool {
            true
        }
        fn policy(&self, b: &Board, m: &[Move]) -> Vec<f32> {
            self.0.policy(b, m)
        }
        fn early_policy(&self, b: &Board, m: &[Move]) -> Vec<f32> {
            self.0.early_policy(b, m)
        }
    }

    /// As played (answers of the big net shared, the capture first): every node has the priors of one net whole, the big one's from `ask_at` visits on, its
    /// visited moves in front with the same numbers as their columns, and no position is asked about twice in one search.
    #[test]
    fn pair_keeps_the_blocks_in_order() {
        for at in [0, 2, 16, 64] {
            assert_eq!(blocks_in_order(at, true), 0);
        }
        // (the fault is there without the mend, so the check above sees it)
        assert!(blocks_in_order(16, false) > 0);
    }

    fn blocks_in_order(at: u32, share_own: bool) -> u32 {
        let (eval, mut fast, mut hist) = (Captures(Pair(noise(true)), Default::default()), FastTree { share_own, ..FastTree::new() }.with_pair(at), Vec::new());
        let mut board = Board::from_fen_plain("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
        let c = Config { vspread: 1.0, vref: 0.25, ptemp: 1.2, fpu: 0.3, cpuct: 1.8, solver: true, gumbel_scale: 0.0, quick: 100, ..cfg(4000) };
        let (mut early, mut late, mut quick, mut others) = (0, 0, 0, 0);
        for ply in 0..14 {
            let before = fast.asked;
            let r = fast.search(c.clone(), &board, &hist, &eval, true);
            let mut positions = std::collections::HashSet::new();
            for i in 0..fast.len() {
                let n = *fast.s.nodes.at(i);
                quick += (n.quick.is_some() && n.seen > 0) as u32;
                if n.moves == 0 || n.n < 2 {
                    continue;
                }
                let big = fast.s.is_big(n.moves);
                if big { positions.insert(n.key); late += 1 } else { early += 1 }
                assert!(big || at == 0 || i != 0 && n.visits <= at, "ply {ply}, node {i}: {} visits", n.visits);
                let (b, mut want) = (*fast.s.boards.at(i), [0f32; 256]);
                let legal = if big || at == 0 { priors_from(&c, &b, &mut want, |b, m| eval.policy(b, m)) } else { priors_from(&c, &b, &mut want, |b, m| eval.early_policy(b, m)) };
                // the first move is the node's own capture or, by the net it had then, the best
                if n.seen > 0 && !big && n.n > 1 {
                    let (m, p) = (fast.s.move_of(n.moves, 0), fast.s.prior_of(n.moves, 0));
                    others += (Some(m) != n.quick && p < (1..n.n as usize).map(|k| fast.s.prior_of(n.moves, k)).fold(0f32, f32::max)) as u32;
                }
                let (cols, mut mass) = (fast.s.cols(i), 0.0);
                let mut met = std::collections::HashSet::new();
                for k in 0..n.n as usize {
                    let (m, p) = (fast.s.move_of(n.moves, k), fast.s.prior_of(n.moves, k));
                    assert!(met.insert(Board::uci(m)));
                    assert_eq!(p, want[legal.iter().position(|&x| x == m).unwrap()], "ply {ply}, node {i}, move {k}");
                    if k < n.seen as usize {
                        // SAFETY: a visited move.
                        let (q, s, child) = unsafe { (*cols.prior(k), *cols.share(k), (*cols.child(k) & INDEX) as usize) };
                        assert_eq!((q, s), (p, p / (1.0 + fast.s.nodes.at(child).visits as f32)), "ply {ply}, node {i}, move {k}");
                        assert_eq!(fast.s.boards.at(child).hash(), b.play(m).hash());
                        mass += p;
                    }
                }
                assert!((mass - n.seen_prior).abs() < 1e-5);
                if n.seen < n.n {
                    let rest = (n.seen as usize..n.n as usize).map(|k| fast.s.prior_of(n.moves, k)).fold(0f32, f32::max);
                    assert_eq!((n.next, n.next_move), (rest, Some(fast.s.move_of(n.moves, n.seen as usize))), "ply {ply}, node {i}");
                }
            }
            assert!(fast.asked - before <= positions.len() as u64, "{} asked for {} positions", fast.asked - before, positions.len());
            let Some(mv) = r.best_move else { break };
            hist.push(board.hash());
            board = board.play(mv);
        }
        assert!(early > 1000 && (at == 0 || late > 100) && quick > 1000, "{early} {late} {quick}");
        assert_eq!(others, if fast.share_own { 0 } else { others.max(1) }, "nodes that went first to the capture of another");
        others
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
}
