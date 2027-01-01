//! Tree-parallel PUCT search: several simulations work on one shared tree at
//! once, from one thread or many. No global lock: statistics are atomics, a
//! node belongs to the simulation that claimed it until its evaluation is
//! published, and simulations in flight count as visits in the selection rule
//! (`Setup::vloss` also lowers their value), so they spread out.
//!
//! The rules are those of [`super::Tree`] with a PUCT root. With one
//! simulation in flight the two searches make the same choices (see the tests).
//! Not supported (see `unsupported`): Gumbel selection, the graph, `best_mix`,
//! `lcb`.
//!
//! `vspread` needs the count, sum and sum of squares of the values through a
//! node. The edge to the node already has the first two (sign flipped), so the
//! squares are kept there too, on a cache line every backup writes anyway; only
//! the root, which has no such edge, has a line of its own (`Root`). The
//! squares are a second atomic: no update is lost, but while others back up a
//! thread can read squares that are a few visits behind (or ahead of) the count.

use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
use std::cell::UnsafeCell;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicI8, AtomicPtr, AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::Mutex;
use std::time::Instant;

use super::{softmax_shifted, spread_factor, terminal_value, Board, Config, Cut, EvalOut, Evaluator, KeyMap, Move, SearchReport, NO_CHILD};

/// Parallel settings beside [`Config`].
#[derive(Clone, Copy, Debug)]
pub struct Setup {
    pub threads: usize,
    /// Simulations in flight at once when `threads` is 1: they take turns on
    /// one thread, which imitates that many threads (for games on one core).
    pub inflight: usize,
    /// Value taken off the mean of an edge for a visit in flight (0 = it only
    /// counts as a visit).
    pub vloss: f32,
}

#[repr(C)]
struct Edge {
    /// Visits (high half) and the f32 sum of their values from the node's side
    /// to move (low half): one atomic, so the two always belong together.
    stat: AtomicU64,
    /// Cached for selection: sum / visits and prior / (1 + visits), f32 bits.
    mean: AtomicU32,
    pu: AtomicU32,
    child: AtomicU32,
    /// Simulations in flight through this edge.
    fly: AtomicU16,
    /// The child's `proven` state.
    proven: AtomicI8,
    prior: f32,
    /// f32 bits. Until the edge is handed out: the prior mass of the edges
    /// before this one. After that, with `vspread`: the sum of the squares of
    /// the values in `stat` (without it the prior mass stays and nobody reads it).
    before_or_sq: AtomicU32,
}

/// With `vspread`: the values backed up through the root from its side to move
/// (as `Edge::stat`) and the sum of their squares. Its own evaluation is among
/// them if the root was once a node further down, as in the sequential tree.
#[derive(Default)]
#[repr(align(64))]
struct Root {
    stat: AtomicU64,
    sq: AtomicU32,
}

impl Edge {
    /// Change visits and sum together, then the caches: (before, after).
    fn update(&self, change: impl Fn(u32, f32) -> (u32, f32)) -> ((u32, f32), (u32, f32)) {
        let done = update(&self.stat, change);
        self.refresh();
        done
    }

    /// The caches follow `stat`; a thread that finds a newer count after its
    /// own stores writes again. A value one visit old can survive a race until
    /// the next visit; `stat` is always right.
    #[inline(always)]
    fn refresh(&self) {
        loop {
            let x = self.stat.load(Relaxed);
            let (k, sum) = unpack(x);
            self.mean.store((sum / k.max(1) as f32).to_bits(), Relaxed);
            self.pu.store((self.prior / (1.0 + k as f32)).to_bits(), Relaxed);
            if self.stat.load(Relaxed) == x {
                return;
            }
        }
    }
}

const _: () = assert!(std::mem::size_of::<Edge>() == 40 || std::mem::size_of::<Edge>() == 32);

const WAITS_VALUE: u8 = 0; // the simulation that created the node evaluates it
const HAS_VALUE: u8 = 1; // no edges yet
const WAITS_POLICY: u8 = 2; // one simulation computes the policy
const OPEN: u8 = 3; // edges ready
const TERMINAL: u8 = 4;
/// Terminal, but only by a repetition (`Node::repeated` of the sequential
/// tree); used with `rep_count` only.
const REPEATED: u8 = 5;

#[repr(C, align(64))]
struct Node {
    edges: AtomicPtr<Edge>,
    /// f32 bits, from the side to move; written before `state` leaves WAITS_VALUE.
    value: AtomicU32,
    n_edges: AtomicU16,
    /// Edges handed out so far; they are the first ones (sorted by prior).
    seen: AtomicU16,
    state: AtomicU8,
    /// As `Node::proven` of the sequential tree.
    proven: AtomicI8,
    /// Size class of the block at `edges` (it may be larger than needed).
    class: AtomicU8,
    cold: UnsafeCell<Cold>,
}

/// Written only by the simulation that owns the node (creation, expansion);
/// readable by others once `state` says so. The key comes first: it shares
/// the cache line of the fields above, which every descent reads.
#[repr(C)]
struct Cold {
    key: u64,
    board: Option<Board>,
    /// Legal moves, from the time the policy is asked for (most leaves are
    /// never visited again); in the order of the edges once there are edges.
    moves: Vec<Move>,
}

/// Nodes come in blocks of this many, each used by one thread.
pub const CHUNK: usize = 1 << 13;
const MAX_CHUNKS: usize = 1 << 14;
/// Edge blocks are cut from slabs of this size.
const SLAB: usize = 4 << 20;

/// Uninitialised memory in huge pages where Linux grants them.
fn huge(bytes: usize) -> (*mut u8, Layout) {
    let layout = Layout::from_size_align(bytes, 2 << 20).unwrap();
    // SAFETY: `bytes` is not 0; the advice covers only this allocation and a
    // refusal is harmless.
    unsafe {
        let p = alloc(layout);
        if p.is_null() {
            handle_alloc_error(layout);
        }
        #[cfg(target_os = "linux")]
        {
            extern "C" {
                fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
            }
            madvise(p as *mut std::ffi::c_void, bytes >> 21 << 21, 14); // MADV_HUGEPAGE
        }
        (p, layout)
    }
}

/// Nodes by index, in chunks that never move.
struct Arena {
    chunks: Box<[AtomicPtr<Node>]>,
    used: AtomicUsize,
    /// Most chunks to allocate.
    limit: usize,
    /// Everything `huge` gave: chunks and slabs, freed with the arena.
    blocks: Mutex<Vec<(*mut u8, Layout)>>,
}

// SAFETY: nodes are shared under the protocol above: atomics, and `cold`
// written only by the owner before a Release store that readers Acquire.
// Boards in `cold` never carry NNUE state (asserted in `ParTree::new`), which
// is the only part of a Board that is not thread-safe (it holds an Rc).
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    fn new(max_nodes: usize) -> Self {
        let limit = max_nodes.div_ceil(CHUNK).clamp(1, MAX_CHUNKS);
        Arena { chunks: (0..limit).map(|_| AtomicPtr::new(null_mut())).collect(), used: AtomicUsize::new(0), limit, blocks: Mutex::default() }
    }

    #[inline(always)]
    fn get(&self, i: u32) -> &Node {
        let c = self.chunks[i as usize / CHUNK].load(Acquire);
        debug_assert!(!c.is_null());
        // SAFETY: an index is handed out only after its chunk was published.
        unsafe { &*c.add(i as usize % CHUNK) }
    }

    fn take(&self, bytes: usize) -> *mut u8 {
        let b = huge(bytes);
        self.blocks.lock().unwrap().push(b);
        b.0
    }

    /// A new chunk's index range, or `None` when the arena is full.
    fn grow(&self) -> Option<std::ops::Range<u32>> {
        let k = self.used.fetch_add(1, Relaxed);
        if k >= self.limit {
            self.used.fetch_sub(1, Relaxed);
            return None;
        }
        let p = self.take(CHUNK * std::mem::size_of::<Node>()) as *mut Node;
        for i in 0..CHUNK {
            let n = Node {
                edges: AtomicPtr::new(null_mut()),
                value: AtomicU32::new(0),
                n_edges: AtomicU16::new(0),
                seen: AtomicU16::new(0),
                state: AtomicU8::new(WAITS_VALUE),
                proven: AtomicI8::new(0),
                class: AtomicU8::new(0),
                cold: UnsafeCell::new(Cold { key: 0, board: None, moves: Vec::new() }),
            };
            // SAFETY: the block holds CHUNK nodes and is ours until the store below.
            unsafe { p.add(i).write(n) };
        }
        self.chunks[k].store(p, Release);
        Some((k * CHUNK) as u32..((k + 1) * CHUNK) as u32)
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // SAFETY: published chunks hold CHUNK initialised nodes; edges need no
        // drop; every block came from `huge` with this layout.
        unsafe {
            for c in self.chunks.iter().map(|c| c.load(Relaxed)).filter(|c| !c.is_null()) {
                std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(c, CHUNK));
            }
            for &(p, layout) in self.blocks.get_mut().unwrap_or_else(|e| e.into_inner()).iter() {
                dealloc(p, layout);
            }
        }
    }
}

/// Edge blocks come in multiples of 8 edges (up to 218 moves: 28 classes), so
/// that they can be reused.
fn class(n: usize) -> usize {
    n.div_ceil(8)
}

/// What one thread keeps for allocation: unused indices, discarded nodes
/// (whole subtrees by their top node) and free edge blocks by size class.
/// Discarded subtrees are taken apart one node per allocation, so moving to a
/// new root costs nothing up front and no thread has to do it alone.
#[derive(Default)]
struct Store {
    fresh: std::ops::Range<u32>,
    discarded: Vec<u32>,
    blocks: Vec<Vec<*mut Edge>>,
    /// The rest of the current slab: next free place and edges left.
    slab: Slab,
}

struct Slab(*mut Edge, usize);

impl Default for Slab {
    fn default() -> Self {
        Slab(null_mut(), 0)
    }
}

// SAFETY: the blocks and the slab are used by this Store alone (their memory
// belongs to the arena beside it in the ParTree).
unsafe impl Send for Store {}
// SAFETY: every method takes `&mut self`.
unsafe impl Sync for Store {}

impl Store {
    /// An index whose node nobody else can reach.
    fn node(&mut self, a: &Arena) -> Option<u32> {
        if let Some(i) = self.discarded.pop() {
            let n = a.get(i);
            let p = n.edges.swap(null_mut(), Relaxed);
            if !p.is_null() {
                for e in 0..n.seen.load(Relaxed) as usize {
                    // SAFETY: n_edges edges were initialised, seen <= n_edges.
                    let c = unsafe { &*p.add(e) }.child.load(Relaxed);
                    if c != NO_CHILD {
                        self.discarded.push(c);
                    }
                }
                let k = n.class.load(Relaxed) as usize;
                self.blocks.resize_with(self.blocks.len().max(k + 1), Vec::new);
                self.blocks[k].push(p);
            }
            return Some(i);
        }
        if self.fresh.is_empty() {
            self.fresh = a.grow()?;
        }
        self.fresh.next()
    }

    /// Room for `n` edges, uninitialised, and the class of the block. A larger
    /// free block comes before new memory: positions with few moves and with
    /// many take turns in a game, and each class would keep its peak.
    fn edge_block(&mut self, a: &Arena, n: usize) -> (*mut Edge, u8) {
        let k = class(n);
        for c in k..self.blocks.len() {
            if let Some(p) = self.blocks[c].pop() {
                return (p, c as u8);
            }
        }
        if self.slab.1 < k * 8 {
            self.slab = Slab(a.take(SLAB) as *mut Edge, SLAB / std::mem::size_of::<Edge>());
        }
        let p = self.slab.0;
        // SAFETY: at least k * 8 edges are left in the slab.
        self.slab = Slab(unsafe { p.add(k * 8) }, self.slab.1 - k * 8);
        (p, k as u8)
    }
}

/// The shared tree, kept from move to move.
pub struct ParTree {
    arena: Arena,
    root: u32,
    through: Root,
    /// The tree was searched with `vspread`: its edges hold sums of squares.
    squares: bool,
    /// As `Tree::prune_ns`.
    prune_ns: f64,
    stores: Vec<Store>,
    /// Counters of the last search.
    pub stats: Stats,
}

/// Where threads lost work to each other, over one search.
#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub sims: u64,
    pub evals: u64,
    pub policies: u64,
    /// Times a simulation reached a node another one was evaluating, and the
    /// time spent waiting for it (summed over threads).
    pub waits: u64,
    pub wait_ns: u64,
    pub depth: u64,
}

/// One simulation: where it stands and the edges it has taken.
#[derive(Default)]
pub struct Sim {
    path: Vec<(u32, u16)>,
    /// Read off the edge it came by; not used at the root.
    below: Below,
    keys: Vec<u64>,
    at: u32,
    running: bool,
}

/// About the node a simulation stands at.
#[derive(Default, Clone, Copy)]
struct Below {
    /// Visits of its edges, those in flight included.
    visits: u32,
    /// With `vspread`: finished visits of the node, their values (the sign does
    /// not matter) and the squares.
    done: u32,
    sum: f32,
    sq: f32,
}

/// What a simulation needs next.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    /// The value of the new node `Sim::position`: answer with `give_value`.
    Value,
    /// The policy of `Sim::position`: answer with `give_policy`, then `descend` again.
    Policy,
    /// Another simulation is evaluating the node: `descend` again later, or `cancel`.
    Busy,
    /// Finished in a known result (already backed up).
    Done,
    /// No memory for another node; the simulation was cancelled.
    Full,
}

/// Visits of the node's edges. For nodes at rest: no search is running.
fn visits(n: &Node) -> u32 {
    if n.state.load(Acquire) != OPEN {
        return 0;
    }
    // SAFETY: an open node has `seen` initialised edges.
    (0..n.seen.load(Relaxed) as usize).map(|i| unpack(unsafe { &*n.edges.load(Relaxed).add(i) }.stat.load(Relaxed)).0).sum()
}

fn f(x: &AtomicU32) -> f32 {
    f32::from_bits(x.load(Relaxed))
}

fn unpack(s: u64) -> (u32, f32) {
    ((s >> 32) as u32, f32::from_bits(s as u32))
}

/// Add a visit with value `v` to a count and sum.
#[inline(always)]
fn add_visit(stat: &AtomicU64, v: f32) {
    let mut now = stat.load(Relaxed);
    loop {
        let (k, sum) = unpack(now);
        let new = ((k + 1) as u64) << 32 | (sum + v).to_bits() as u64;
        match stat.compare_exchange_weak(now, new, Relaxed, Relaxed) {
            Ok(_) => return,
            Err(x) => now = x,
        }
    }
}

#[inline(always)]
fn add_square(sq: &AtomicU32, v: f32) {
    add(sq, v * v)
}

/// Add to an f32.
#[inline(always)]
fn add(to: &AtomicU32, x: f32) {
    let mut now = to.load(Relaxed);
    while let Err(y) = to.compare_exchange_weak(now, (f32::from_bits(now) + x).to_bits(), Relaxed, Relaxed) {
        now = y;
    }
}

/// Change a count and sum together: (before, after).
fn update(stat: &AtomicU64, change: impl Fn(u32, f32) -> (u32, f32)) -> ((u32, f32), (u32, f32)) {
    let mut now = stat.load(Relaxed);
    loop {
        let old = unpack(now);
        let new = change(old.0, old.1);
        match stat.compare_exchange_weak(now, (new.0 as u64) << 32 | new.1.to_bits() as u64, Relaxed, Relaxed) {
            Ok(_) => return (old, new),
            Err(x) => now = x,
        }
    }
}

/// The search of one position on a [`ParTree`]; shared by all threads.
pub struct Search<'a> {
    pub tree: &'a ParTree,
    pub cfg: &'a Config,
    pub history: &'a [u64],
    pub vloss: f32,
}

impl Search<'_> {
    fn node(&self, i: u32) -> &Node {
        self.tree.arena.get(i)
    }

    fn edges<'n>(&self, n: &'n Node) -> &'n [Edge] {
        // SAFETY: called for nodes whose state is OPEN (loaded with Acquire):
        // the block holds n_edges initialised edges and lives until the node
        // is discarded, which needs `&mut ParTree`.
        unsafe { std::slice::from_raw_parts(n.edges.load(Relaxed), n.n_edges.load(Relaxed) as usize) }
    }

    fn cold<'n>(&self, n: &'n Node) -> &'n Cold {
        // SAFETY: after a Release/Acquire hand-over the cold part is only read,
        // except by the simulation that owns the node (see `cold_mut`).
        unsafe { &*n.cold.get() }
    }

    /// Generate the moves of the node that `s`, and no other simulation, works on.
    fn load_moves(&self, s: &Sim) {
        // SAFETY: `s` set the node to WAITS_VALUE or WAITS_POLICY, so it alone
        // uses `moves` until it publishes the node with a Release store.
        let cold = unsafe { &mut *self.node(s.at).cold.get() };
        cold.moves.clear();
        cold.moves.extend_from_slice(&cold.board.as_ref().expect("a node in use has a board").core().legal_list());
    }

    /// The position the simulation wants evaluated, and its moves (none yet
    /// for `Step::Value`, unless `load_moves` came first).
    pub fn position(&self, s: &Sim) -> (&Board, &[Move]) {
        let c = self.cold(self.node(s.at));
        (c.board.as_ref().expect("a node in use has a board"), &c.moves)
    }

    /// Take the simulation (new, or stopped at Policy or Busy) down the tree.
    pub fn descend(&self, s: &mut Sim, store: &mut Stores) -> Step {
        if !s.running {
            s.running = true;
            s.path.clear();
            s.keys.clear();
            s.at = self.tree.root;
        }
        loop {
            let node = self.node(s.at);
            match node.state.load(Acquire) {
                OPEN => {}
                TERMINAL => {
                    self.backup(s, f(&node.value));
                    return Step::Done;
                }
                REPEATED => {
                    let key = self.cold(node).key;
                    if self.cfg.drawn_by(self.history, key) || s.keys.contains(&key) {
                        self.backup(s, 0.0);
                        return Step::Done;
                    }
                    if node.state.compare_exchange(REPEATED, WAITS_VALUE, AcqRel, Relaxed).is_ok() {
                        self.reopen(s);
                        return Step::Value;
                    }
                    continue;
                }
                HAS_VALUE => {
                    if node.state.compare_exchange(HAS_VALUE, WAITS_POLICY, AcqRel, Relaxed).is_ok() {
                        self.load_moves(s);
                        return Step::Policy;
                    }
                    continue;
                }
                _ => return Step::Busy,
            }
            let edges = self.edges(node);
            let cold = self.cold(node);
            let all = if s.path.is_empty() { None } else { Some(s.below) };
            let (i, first) = self.pick(node, edges, all);
            let e = &edges[i];
            let take = |s: &mut Sim| {
                s.path.push((s.at, i as u16));
                s.keys.push(cold.key);
            };
            if !first {
                let c = e.child.load(Acquire);
                if c == NO_CHILD {
                    return Step::Busy; // handed out a moment ago; the child appears shortly
                }
                // all visits through the edge but the one that evaluated the child
                let fly = e.fly.fetch_add(1, Relaxed) as u32;
                let (done, sum) = unpack(e.stat.load(Relaxed));
                s.below = Below { visits: (done + fly).saturating_sub(1), done, sum, sq: if self.cfg.vspread > 0.0 { f(&e.before_or_sq) } else { 0.0 } };
                take(s);
                s.at = c;
                continue;
            }
            let Some(c) = store.0.node(&self.tree.arena) else {
                self.cancel(s);
                return Step::Full;
            };
            // in flight before the others can see it
            e.fly.fetch_add(1, Relaxed);
            if node.seen.compare_exchange(i as u16, i as u16 + 1, AcqRel, Relaxed).is_err() {
                e.fly.fetch_sub(1, Release); // another simulation took it
                store.0.discarded.push(c);
                continue;
            }
            if self.cfg.vspread > 0.0 {
                // Ours alone until the child is published below. Release: who
                // reads this 0 (or a sum built on it) also sees the new `seen`.
                e.before_or_sq.store(0, Release);
            }
            take(s);
            let board = cold.board.as_ref().expect("a node in use has a board").play(cold.moves[i]);
            let key = board.hash();
            let repeated = self.cfg.drawn_by(self.history, key) || s.keys.contains(&key);
            let open = create(&self.tree.arena, c, board, repeated, false, self.cfg.rep_count);
            s.at = c;
            e.child.store(c, Release);
            if open {
                return Step::Value;
            }
            self.backup(s, f(&self.node(c).value));
            return Step::Done;
        }
    }

    /// PUCT choice: (edge, is it the first visit). Same rule as
    /// `Tree::pick_puct_edge`, with the simulations in flight counted in.
    /// `below`: not known at the root.
    fn pick(&self, node: &Node, edges: &[Edge], below: Option<Below>) -> (usize, bool) {
        let mut n = node.seen.load(Acquire) as usize;
        let mass = loop {
            let Some(e) = edges.get(n) else { break 1.0 };
            let before = f32::from_bits(e.before_or_sq.load(Acquire));
            if self.cfg.vspread <= 0.0 {
                break before;
            }
            // handed out in the meantime? Then this may be a sum of squares.
            let now = node.seen.load(Acquire) as usize;
            if now == n {
                break before;
            }
            n = now;
        };
        #[cfg(test)]
        assert!((mass - edges[..n].iter().map(|e| e.prior).sum::<f32>()).abs() < 1e-3, "{mass} is not the prior mass of the first {n} edges");
        // (not counted in the node: one atomic less that every simulation
        // through the node would have to write)
        let visits = below.map(|b| b.visits).unwrap_or_else(|| edges[..n].iter().map(|e| unpack(e.stat.load(Relaxed)).0 + e.fly.load(Relaxed) as u32).sum());
        let mut c = self.cfg.cpuct;
        if self.cfg.cgrow != 0.0 {
            c += self.cfg.cgrow * (1.0 + visits as f32 / self.cfg.cbase).ln();
        }
        if self.cfg.vspread > 0.0 {
            // finished visits only: those in flight have no value yet
            let (done, sum, sq) = match below {
                Some(b) => (b.done, b.sum, b.sq),
                None => {
                    let (done, sum) = unpack(self.tree.through.stat.load(Relaxed));
                    (done, sum, f(&self.tree.through.sq))
                }
            };
            c *= spread_factor(self.cfg, done, sum, sq);
        }
        let c = c * (visits.max(1) as f32).sqrt();
        let base = if self.cfg.fpu_mean {
            let (k, sum) = edges[..n].iter().fold((0, 0.0), |(k, sum), e| {
                let (a, b) = unpack(e.stat.load(Relaxed));
                (k + a, sum + b)
            });
            (f(&node.value) + sum) / (1 + k) as f32
        } else {
            f(&node.value)
        };
        let fpu = base - self.cfg.fpu * mass.sqrt();
        let mut best = 0usize;
        let mut top = f32::NEG_INFINITY;
        for (i, e) in edges[..n].iter().enumerate() {
            let fly = e.fly.load(Acquire);
            let mut score = if fly == 0 {
                f(&e.mean) + c * f(&e.pu)
            } else {
                let (k, sum) = unpack(e.stat.load(Relaxed));
                let all = (k + fly as u32) as f32;
                let mean = if k > 0 { sum / k as f32 } else { fpu };
                mean - self.vloss * fly as f32 / all + c * (e.prior / (1.0 + all))
            };
            if self.cfg.solver {
                match e.proven.load(Relaxed) {
                    -1 => return (i, false),
                    1 => score -= 1e9,
                    _ => {}
                }
            }
            if score > top {
                top = score;
                best = i;
            }
        }
        if let Some(e) = edges.get(n) {
            if fpu + c * e.prior > top {
                return (n, true);
            }
        }
        (best, false)
    }

    /// Answer to `Step::Value`: finishes the simulation.
    pub fn give_value(&self, s: &mut Sim, eval: &EvalOut, store: &mut Stores) {
        let node = self.node(s.at);
        let v = self.cfg.fade(eval.value.clamp(-1.0, 1.0), self.position(s).0);
        node.value.store(v.to_bits(), Relaxed);
        if eval.logits.is_empty() {
            node.state.store(HAS_VALUE, Release);
        } else {
            if self.position(s).1.is_empty() {
                self.load_moves(s); // a cached policy came with the value
            }
            self.open(s.at, &eval.logits, store);
        }
        self.backup(s, v);
    }

    /// Answer to `Step::Policy`: `descend` goes on from the node.
    pub fn give_policy(&self, s: &mut Sim, logits: &[f32], store: &mut Stores) {
        self.open(s.at, logits, store);
    }

    /// Give a node its edges; the caller's simulation owns it.
    fn open(&self, at: u32, logits: &[f32], store: &mut Stores) {
        let node = self.node(at);
        // SAFETY: the state is WAITS_VALUE or WAITS_POLICY and this simulation
        // set it, so it alone uses `moves`; the Release store below publishes.
        let cold = unsafe { &mut *node.cold.get() };
        let mut only = Vec::new();
        let mut logits = logits;
        if self.cfg.mate1 {
            let b = cold.board.as_ref().expect("a node in use has a board");
            let checks = chesscore::checking_flags(b.core().board(), &cold.moves);
            if let Some(i) = (0..cold.moves.len()).find(|&i| checks[i] && b.play(cold.moves[i]).legal_moves_mut().is_empty()) {
                only.resize(logits.len(), -30.0);
                only[i] = 0.0;
                logits = &only;
            }
        }
        let t = self.cfg.ptemp;
        let priors = if t == 1.0 { softmax_shifted(logits) } else { softmax_shifted(&logits.iter().map(|l| l / t).collect::<Vec<_>>()) };
        let n = priors.len();
        assert_eq!(n, cold.moves.len());
        // By prior, highest first (as integers: positive floats sort like their
        // bits), each with its place in the move list.
        let mut order: Vec<u64> = priors.iter().enumerate().map(|(i, p)| (p.to_bits() as u64) << 32 | i as u64).collect();
        order.sort_unstable_by(|a, b| b.cmp(a));
        if order.windows(2).any(|w| w[0] >> 32 == w[1] >> 32) {
            // Equal priors (rare) end up as `Tree::pick_puct_edge` leaves them.
            order = priors.iter().enumerate().map(|(i, p)| (p.to_bits() as u64) << 32 | i as u64).collect();
            for i in 0..n {
                let m = (i..n).rev().max_by_key(|&j| order[j] >> 32).unwrap();
                order.swap(i, m);
            }
        }
        let moves: Vec<Move> = order.iter().map(|&o| cold.moves[o as u32 as usize]).collect();
        cold.moves.copy_from_slice(&moves);
        let (p, class) = store.0.edge_block(&self.tree.arena, n);
        let mut before = 0.0f32;
        for (i, &o) in order.iter().enumerate() {
            let prior = f32::from_bits((o >> 32) as u32);
            // SAFETY: the block has room for n edges and nobody else sees it.
            unsafe {
                p.add(i).write(Edge {
                    stat: AtomicU64::new(0),
                    mean: AtomicU32::new(0),
                    pu: AtomicU32::new(prior.to_bits()),
                    child: AtomicU32::new(NO_CHILD),
                    fly: AtomicU16::new(0),
                    proven: AtomicI8::new(0),
                    prior,
                    before_or_sq: AtomicU32::new(before.to_bits()),
                });
            }
            before += prior;
        }
        node.n_edges.store(n as u16, Relaxed);
        node.class.store(class, Relaxed);
        node.edges.store(p, Relaxed);
        node.state.store(OPEN, Release);
    }

    /// Add the simulation's result `v` (from the side to move at its last
    /// node) to the path and take its virtual visits off.
    fn backup(&self, s: &mut Sim, mut v: f32) {
        let squares = self.cfg.vspread > 0.0;
        for &(n, i) in s.path.iter().rev() {
            v = -v;
            let node = self.node(n);
            let e = &self.edges(node)[i as usize];
            add_visit(&e.stat, v);
            if squares {
                add_square(&e.before_or_sq, v);
            }
            e.refresh();
            e.fly.fetch_sub(1, Release);
        }
        if squares && !s.path.is_empty() {
            // (the evaluation of a new root is not a visit)
            add_visit(&self.tree.through.stat, v);
            add_square(&self.tree.through.sq, v);
        }
        if self.cfg.solver {
            self.prove(&s.path);
        }
        s.running = false;
    }

    /// As `Tree::reopen`, for the node where `s` stands and which it now owns.
    /// A visit another thread is still backing up may be taken off the nodes
    /// above before it arrives there; a count never goes below 0.
    fn reopen(&self, s: &Sim) {
        let edge = |&(n, i): &(u32, u16)| &self.edges(self.node(n))[i as usize];
        let (last, above) = s.path.split_last().expect("the root is no repetition");
        let ((k, _), _) = edge(last).update(|_, sum| (0, sum));
        for x in above {
            edge(x).update(|n, sum| (n.saturating_sub(k), sum));
        }
        // (the squares are 0 like the values)
        if self.cfg.vspread > 0.0 {
            update(&self.tree.through.stat, |n, sum| (n.saturating_sub(k), sum));
        }
    }

    /// Carry a proven result up the path. SeqCst: when two threads prove the
    /// last two moves of a node, at least one of them sees both.
    fn prove(&self, path: &[(u32, u16)]) {
        for (at, &(n, i)) in path.iter().enumerate().rev() {
            let node = self.node(n);
            let edges = self.edges(node);
            let e = &edges[i as usize];
            let cp = self.node(e.child.load(Acquire)).proven.load(SeqCst);
            if cp == 0 {
                return;
            }
            e.proven.store(cp, SeqCst);
            if node.proven.load(SeqCst) != 0 {
                return;
            }
            if cp == -1 {
                node.proven.store(1, SeqCst);
            } else if edges.iter().all(|x| x.proven.load(SeqCst) == 1) {
                node.proven.store(-1, SeqCst);
            } else {
                if self.cfg.proven_mean {
                    self.discount(&path[..=at]);
                }
                return;
            }
        }
    }

    /// As `Tree::discount`. Every change of a move's sum goes up its path, so
    /// the totals stay consistent whatever other threads add meanwhile; what
    /// they add to a lost move keeps its value until the next such call.
    fn discount(&self, path: &[(u32, u16)]) {
        let (&(at, _), above) = path.split_last().expect("a move");
        let node = self.node(at);
        let edges = self.edges(node);
        let (k, sum) = edges.iter().filter(|e| e.proven.load(SeqCst) != 1).fold((0, 0.0), |(k, sum), e| {
            let (a, b) = unpack(e.stat.load(Relaxed));
            (k + a, sum + b)
        });
        let mean = (f(&node.value) + sum) / (1 + k) as f32;
        let squares = self.cfg.vspread > 0.0;
        // (an edge not handed out holds its prior mass there)
        let sq: f32 = if squares { edges.iter().filter(|e| e.proven.load(SeqCst) != 1 && unpack(e.stat.load(Relaxed)).0 > 0).map(|e| f(&e.before_or_sq)).sum() } else { 0.0 };
        let mean_sq = (f(&node.value) * f(&node.value) + sq) / (1 + k) as f32;
        let (mut change, mut change_sq) = (0.0, 0.0);
        for e in edges.iter().filter(|e| e.proven.load(SeqCst) == 1) {
            let ((_, old), (k, new)) = e.update(|k, _| (k, mean * k as f32));
            change += new - old;
            if squares {
                let new = mean_sq * k as f32;
                change_sq += new - f32::from_bits(e.before_or_sq.swap(new.to_bits(), Relaxed));
            }
        }
        for &(n, i) in above.iter().rev() {
            change = -change;
            let e = &self.edges(self.node(n))[i as usize];
            e.update(|k, sum| (k, sum + change));
            if squares {
                add(&e.before_or_sq, change_sq);
            }
        }
        if squares {
            let root = &self.tree.through;
            update(&root.stat, |k, sum| (k, sum + change));
            add(&root.sq, change_sq);
        }
    }

    /// Drop a simulation that stopped at Busy: its virtual visits come off,
    /// nothing else changes. (Leaving it as it is keeps the next ones away.)
    pub fn cancel(&self, s: &mut Sim) {
        for &(n, i) in &s.path {
            self.edges(self.node(n))[i as usize].fly.fetch_sub(1, Release);
        }
        s.running = false;
    }

    /// As `Tree::decided`: the most visited root move cannot be overtaken in
    /// the `left` simulations to come.
    fn decided(&self, left: u32) -> bool {
        let r = self.node(self.tree.root);
        if r.state.load(Acquire) != OPEN {
            return false;
        }
        if r.proven.load(Relaxed) != 0 {
            return true;
        }
        let (mut a, mut b) = (0u32, 0u32);
        for e in self.edges(r) {
            let k = unpack(e.stat.load(Relaxed)).0;
            if k > a {
                b = a;
                a = k;
            } else if k > b {
                b = k;
            }
        }
        a > b.saturating_add((left as f64 * self.cfg.stop_share as f64) as u32)
    }
}

/// Fill the fresh node `c`, which nobody else can reach yet. True if it needs
/// an evaluation. The root is searched even if it could be claimed drawn.
/// `recount`: a draw that is only a repetition is marked as such.
fn create(arena: &Arena, c: u32, board: Board, repeated: bool, root: bool, recount: bool) -> bool {
    let node = arena.get(c);
    // SAFETY: the index came from a Store and is not linked into the tree yet.
    let cold = unsafe { &mut *node.cold.get() };
    cold.moves.clear();
    let mated = !board.core().has_legal_move(); // or stalemated
    let draw = !mated && !root && (repeated || board.halfmove_clock() >= 100 || board.insufficient_material());
    let value = if mated { terminal_value(&board) } else { 0.0 };
    let terminal = mated || draw;
    let ends = if recount && draw && board.halfmove_clock() < 100 && !board.insufficient_material() { REPEATED } else { TERMINAL };
    cold.key = board.hash();
    cold.board = Some(board);
    node.edges.store(null_mut(), Relaxed);
    node.value.store(value.to_bits(), Relaxed);
    node.n_edges.store(0, Relaxed);
    node.seen.store(0, Relaxed);
    node.proven.store(if terminal && value <= -1.0 { -1 } else { 0 }, Relaxed);
    node.state.store(if terminal { ends } else { WAITS_VALUE }, Release);
    !terminal
}

/// One thread's allocator state (opaque).
#[derive(Default)]
pub struct Stores(Store);

impl ParTree {
    /// `max_nodes` bounds the memory (about 1 KB a node): a search that needs
    /// more nodes ends early, with the result so far.
    pub fn new(root: &Board, max_nodes: usize) -> Self {
        assert!(!root.has_net(), "the parallel tree needs positions without NNUE state");
        let arena = Arena::new(max_nodes);
        let mut store = Store::default();
        let i = store.node(&arena).expect("an empty arena has room");
        create(&arena, i, root.clone(), false, true, false);
        ParTree { arena, root: i, through: Root::default(), squares: false, prune_ns: Cut::NS, stores: vec![store], stats: Stats::default() }
    }

    /// Make the position `board` the root: the node within two plies of the
    /// old root if there is one (its subtree is kept), else a new node.
    /// Everything else is discarded. True if a subtree was kept.
    pub fn advance_to(&mut self, board: &Board) -> bool {
        assert!(!board.has_net(), "the parallel tree needs positions without NNUE state");
        let (key, clock) = (board.hash(), board.halfmove_clock());
        let kids = |t: &ParTree, n: u32| -> Vec<u32> {
            let nd = t.arena.get(n);
            if nd.state.load(Acquire) != OPEN {
                return Vec::new();
            }
            // SAFETY: an open node has `seen` initialised edges; `&mut self` is held.
            (0..nd.seen.load(Relaxed) as usize).map(|i| unsafe { &*nd.edges.load(Relaxed).add(i) }.child.load(Relaxed)).filter(|&c| c != NO_CHILD).collect()
        };
        let usable = |t: &ParTree, n: u32| {
            let nd = t.arena.get(n);
            // SAFETY: `&mut self` is held, no search is running.
            matches!(nd.state.load(Acquire), OPEN | HAS_VALUE) && {
                let cold = unsafe { &*nd.cold.get() };
                cold.key == key && cold.board.as_ref().is_some_and(|b| b.halfmove_clock() == clock)
            }
        };
        let old = self.root;
        let (mut found, mut parent) = (None, old);
        let first = kids(self, old);
        if let Some(&c) = first.iter().find(|&&c| usable(self, c)) {
            found = Some(c);
        } else {
            for &p in &first {
                if let Some(c) = kids(self, p).into_iter().find(|&c| usable(self, c)) {
                    (found, parent) = (Some(c), p);
                    break;
                }
            }
        }
        if self.stores.is_empty() {
            self.stores.push(Store::default());
        }
        if let Some(c) = found {
            // cut it out, so that it is not discarded with the old root
            let nd = self.arena.get(parent);
            for i in 0..nd.seen.load(Relaxed) as usize {
                // SAFETY: as in `kids`.
                let e = unsafe { &*nd.edges.load(Relaxed).add(i) };
                if e.child.load(Relaxed) == c {
                    // what the edge knows of the node goes with it (`squares`
                    // says if the last part means anything)
                    let (k, sum) = unpack(e.stat.load(Relaxed));
                    self.through = Root { stat: AtomicU64::new((k as u64) << 32 | (-sum).to_bits() as u64), sq: AtomicU32::new(e.before_or_sq.load(Relaxed)) };
                    e.child.store(NO_CHILD, Relaxed);
                }
            }
            self.root = c;
            self.stores[0].discarded.push(old);
        } else {
            self.reset(board);
        }
        found.is_some()
    }

    /// Forget everything and start from `board`; the memory is kept.
    pub fn reset(&mut self, board: &Board) {
        assert!(!board.has_net(), "the parallel tree needs positions without NNUE state");
        if self.stores.is_empty() {
            self.stores.push(Store::default());
        }
        self.stores[0].discarded.push(self.root);
        self.root = self.stores[0].node(&self.arena).expect("the old root is free");
        create(&self.arena, self.root, board.clone(), false, true, false);
        self.through = Root::default();
        self.prune_ns = Cut::NS;
    }

    /// As `Tree::prune`, and everything free goes to one store: `share` it
    /// before the next search.
    fn prune(&mut self, keep: usize) -> bool {
        let start = Instant::now();
        let ParTree { arena, stores, root, prune_ns, .. } = self;
        let kids = |n: &Node| -> &[Edge] {
            if n.state.load(Acquire) != OPEN {
                return &[];
            }
            // SAFETY: an open node has `seen` initialised edges with a child
            // each; no search is running (`&mut self`).
            unsafe { std::slice::from_raw_parts(n.edges.load(Relaxed), n.seen.load(Relaxed) as usize) }
        };
        let fixed = |i: u32| i == *root || arena.get(i).proven.load(Relaxed) != 0;
        let mut cut = Cut::new();
        let mut stack = vec![(*root, 0)];
        while let Some((i, visits)) = stack.pop() {
            let e = kids(arena.get(i));
            cut.count(visits, fixed(i), e.len());
            stack.extend(e.iter().map(|e| (e.child.load(Relaxed), unpack(e.stat.load(Relaxed)).0)));
        }
        cut.choose(keep);
        let before = 1 + cut.fixed + cut.by_visits.iter().sum::<usize>();
        let mut spare: Vec<u32> = stores.iter_mut().flat_map(|s| std::mem::take(&mut s.fresh)).collect();
        let free = &mut stores[0];
        let mut kept = 0;
        stack.push((*root, 0));
        while let Some((i, visits)) = stack.pop() {
            kept += 1;
            let n = arena.get(i);
            let e = kids(n);
            if !cut.strips(visits, fixed(i)) {
                stack.extend(e.iter().map(|e| (e.child.load(Relaxed), unpack(e.stat.load(Relaxed)).0)));
            } else if n.state.load(Relaxed) == OPEN {
                spare.extend(e.iter().map(|e| e.child.load(Relaxed)));
                let k = n.class.load(Relaxed) as usize;
                free.blocks.resize_with(free.blocks.len().max(k + 1), Vec::new);
                free.blocks[k].push(n.edges.swap(null_mut(), Relaxed));
                n.n_edges.store(0, Relaxed);
                n.seen.store(0, Relaxed);
                n.state.store(HAS_VALUE, Release);
            }
        }
        free.discarded.append(&mut spare);
        *prune_ns = Cut::cost(start, before);
        Cut::enough(kept, keep)
    }

    /// Hand every thread a share of the discarded subtrees and of the free
    /// edge blocks.
    fn share(&mut self, threads: usize) {
        let mut all: Vec<u32> = self.stores.iter_mut().flat_map(|s| std::mem::take(&mut s.discarded)).collect();
        self.stores.resize_with(self.stores.len().max(threads), Store::default);
        // open up subtrees until there are enough pieces of similar size
        let mut done = Vec::new();
        while threads > 1 && !all.is_empty() && all.len() < 256 * threads {
            let mut next = Vec::new();
            for i in all.drain(..) {
                self.stores[0].discarded.push(i);
                let i = self.stores[0].node(&self.arena).expect("a discarded node");
                next.append(&mut self.stores[0].discarded);
                done.push(i);
            }
            all = next;
        }
        // Nodes in `done` are bare: they can be handed out like the others.
        for (k, i) in done.into_iter().chain(all).enumerate() {
            self.stores[k % threads].discarded.push(i);
        }
        // All free blocks, not only those of `done`: a thread left with more
        // than it needs would make the others take new memory at every move.
        for k in 0..self.stores.iter().map(|s| s.blocks.len()).max().unwrap_or(0) {
            let mut free: Vec<*mut Edge> = self.stores.iter_mut().filter_map(|s| s.blocks.get_mut(k)).flat_map(std::mem::take).collect();
            let each = free.len().div_ceil(threads);
            for s in &mut self.stores[..threads] {
                s.blocks.resize_with(s.blocks.len().max(k + 1), Vec::new);
                s.blocks[k] = free.split_off(free.len().saturating_sub(each));
            }
        }
    }

    /// Visits of the root's moves.
    pub fn root_visits(&self) -> u32 {
        visits(self.arena.get(self.root))
    }

    /// Chunk memory in use, in nodes.
    pub fn capacity(&self) -> usize {
        self.arena.used.load(Relaxed) * CHUNK
    }

    /// Bytes of nodes and edges taken from the system.
    pub fn bytes(&self) -> usize {
        self.arena.blocks.lock().unwrap().iter().map(|b| b.1.size()).sum()
    }

    /// The result of the search, by the rules of `Tree::finish`.
    pub fn report(&self, cfg: &Config) -> SearchReport {
        let r = self.arena.get(self.root);
        // SAFETY: no search is running (it holds `&mut self`), so reads only.
        let cold = unsafe { &*r.cold.get() };
        let mut t = super::Tree::new(Config { gumbel_scale: 0.0, lcb: 0.0, ..cfg.clone() }, cold.board.as_ref().expect("the root has a board"));
        t.leaf_evals = self.stats.evals as u32;
        if t.nodes.is_empty() {
            return t.finish();
        }
        t.nodes[0].value = f(&r.value);
        t.nodes[0].proven = r.proven.load(Relaxed);
        let n = if r.state.load(Acquire) == OPEN { r.n_edges.load(Relaxed) as usize } else { 0 };
        t.gumbels = vec![0.0; n];
        t.nodes[0].edges = (0..n)
            .map(|i| {
                // SAFETY: an open node has n initialised edges.
                let e = unsafe { &*r.edges.load(Relaxed).add(i) };
                let (visits, value_sum) = unpack(e.stat.load(Relaxed));
                super::Edge { mv: cold.moves[i], prior: e.prior, visits, value_sum, mean: f(&e.mean), pu: f(&e.pu), child: NO_CHILD, proven: e.proven.load(Relaxed), vl: 0 }
            })
            .collect();
        t.finish()
    }
}

/// Why the parallel tree cannot search with these settings, if it cannot.
pub fn unsupported(cfg: &Config) -> Option<&'static str> {
    // No `..` here: a new setting does not compile until it is either refused
    // below or listed as one this file follows (or that only matters with a refused one).
    #[rustfmt::skip]
    let Config {
        root_puct, full_gumbel_interior, graph, best_mix, lcb, twin, quick, sub, root_ptemp,
        // followed
        simulations: _, sub_at: _, sub_w: _, sub_scale: _, batch: _, batch_at: _, stay: _, shy: _, cpuct: _, cgrow: _, cbase: _, fpu: _, fpu_mean: _, ptemp: _, solver: _, proven_mean: _, clock_from: _, rep_count: _, max_nodes: _, prune_by: _, halt: _, mate1: _, deadline: _, early_stop: _, stop_share: _, vspread: _, vref: _,
        // Gumbel selection, and the summary of the root (`Tree::finish`)
        max_considered: _, maxvisit_init: _, value_scale: _, use_mixed_value: _, rescale_values: _, gumbel_scale: _, seed: _,
        // details of refused settings
        best_k: _, graph_eps: _,
    } = *cfg;
    [
        (!root_puct || full_gumbel_interior, "Gumbel selection"),
        (graph, "the transposition graph"),
        (best_mix != 0.0, "best_mix"),
        (lcb != 0.0, "lcb"),
        (twin != 0, "twin"),
        (quick != 0, "quick"),
        (sub != 0, "sub"),
        (root_ptemp != 0.0, "root_ptemp"),
    ]
    .iter()
    .find(|x| x.0)
    .map(|x| x.1)
}

/// Says so if its thread panics, so that the others do not wait for a node
/// that will never be finished.
struct Alarm<'a>(&'a AtomicBool);

impl Drop for Alarm<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Relaxed);
        }
    }
}

/// Search the root of `tree` (made by `ParTree::new` or `advance_to`) with
/// `setup.threads` threads. `mk` makes each thread its own evaluator.
/// `cfg.simulations`, `deadline` and `early_stop` as for `search_reuse`. If an
/// evaluator panics the other threads stop too and the panic goes on to the
/// caller; the tree must not be used after that.
pub fn search<E: Evaluator>(tree: &mut ParTree, cfg: &Config, setup: Setup, history: &[u64], mk: &(dyn Fn() -> E + Sync)) -> SearchReport {
    if let Some(x) = unsupported(cfg) {
        panic!("the parallel tree does not support {x}: check with `unsupported`");
    }
    let squares = cfg.vspread > 0.0;
    if matches!(tree.arena.get(tree.root).state.load(Acquire), OPEN | HAS_VALUE) {
        assert_eq!(tree.squares, squares, "vspread cannot be switched on or off on a tree that is kept: `reset` it");
    }
    tree.squares = squares;
    let threads = setup.threads.max(1);
    let start = Instant::now();
    let total = Mutex::new(Stats::default());
    let tickets = AtomicU32::new(0);
    // once, and again whenever the tree was full and has been pruned
    loop {
        tree.share(threads);
        let mut stores: Vec<Stores> = tree.stores.drain(..).map(Stores).collect();
        let spare = stores.split_off(threads);
        let (stop, full, dead) = (AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false));
        let s = Search { tree, cfg, history, vloss: setup.vloss };
        let work = |first: bool, store: &mut Stores| {
            let _alarm = Alarm(&dead);
            let eval = mk();
            let st = s.work(first, store, &eval, if threads == 1 { setup.inflight.max(1) } else { 1 }, threads, start, &tickets, &stop, &full, &dead);
            let mut t = total.lock().unwrap();
            t.sims += st.sims;
            t.evals += st.evals;
            t.policies += st.policies;
            t.waits += st.waits;
            t.wait_ns += st.wait_ns;
            t.depth += st.depth;
        };
        let (mine, others) = stores.split_first_mut().expect("at least one thread");
        std::thread::scope(|sc| {
            // also when a thread cannot be created: those that run wait for this
            // one to evaluate a new root
            let _alarm = Alarm(&dead);
            for o in others {
                sc.spawn(|| work(false, o));
            }
            work(true, mine);
        });
        tree.stores = stores.into_iter().chain(spare).map(|s| s.0).collect();
        let max = tree.arena.limit * CHUNK;
        if !(cfg.max_nodes > 0 && full.into_inner() && Cut::in_time(cfg, max, &mut tree.prune_ns) && tree.prune(max / 2)) {
            break;
        }
    }
    tree.stats = total.into_inner().unwrap();
    let mut rep = tree.report(cfg);
    rep.nodes = tree.capacity();
    rep.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    rep
}

impl Search<'_> {
    /// One thread: run simulations until the budget, the deadline or `stop`.
    /// `k` simulations are kept in flight, each evaluated only after the
    /// others have moved on.
    #[allow(clippy::too_many_arguments)]
    fn work(&self, first: bool, store: &mut Stores, eval: &dyn Evaluator, k: usize, threads: usize, start: Instant, tickets: &AtomicU32, stop: &AtomicBool, full: &AtomicBool, dead: &AtomicBool) -> Stats {
        let mut st = Stats::default();
        // The first thread evaluates a new root (it gets no visit); the others
        // wait for it like for any other node.
        let root = self.node(self.tree.root);
        if first && root.state.load(Acquire) == WAITS_VALUE {
            let mut s = Sim { at: self.tree.root, running: true, ..Sim::default() };
            self.load_moves(&s);
            let out = { let (b, m) = self.position(&s); eval.evaluate(b, m) };
            self.give_value(&mut s, &out, store);
            st.evals += 1;
        }
        if root.state.load(Acquire) == TERMINAL {
            return st;
        }
        let mut sims: std::collections::VecDeque<(Sim, Step)> = std::collections::VecDeque::new();
        let mut spare: Vec<Sim> = Vec::new();
        let budget = self.cfg.simulations;
        let early = self.cfg.early_stop;
        loop {
            if dead.load(Relaxed) {
                return st;
            }
            // start new simulations up to k
            while sims.len() < k && !stop.load(Relaxed) {
                let t = tickets.fetch_add(1, Relaxed);
                if t >= budget {
                    tickets.fetch_sub(1, Relaxed);
                    break;
                }
                let mut s = spare.pop().unwrap_or_default();
                let step = self.descend(&mut s, store);
                sims.push_back((s, step));
            }
            // finish the oldest
            let Some((mut s, mut step)) = sims.pop_front() else { return st };
            let mut evaluated = false;
            loop {
                match step {
                    Step::Value => {
                        if !eval.lazy() {
                            self.load_moves(&s);
                        }
                        let out = { let (b, m) = self.position(&s); eval.evaluate(b, m) };
                        self.give_value(&mut s, &out, store);
                        st.evals += 1;
                        evaluated = true;
                        break;
                    }
                    Step::Policy => {
                        let l = { let (b, m) = self.position(&s); eval.policy(b, m) };
                        self.give_policy(&mut s, &l, store);
                        st.policies += 1;
                        step = self.descend(&mut s, store);
                    }
                    Step::Busy => {
                        st.waits += 1;
                        if k > 1 {
                            // the simulation it waits for is another of ours
                            sims.push_back((s, step));
                            let (s2, step2) = sims.pop_front().expect("one was just added");
                            s = s2;
                            step = if step2 == Step::Busy { self.descend(&mut s, store) } else { step2 };
                            continue;
                        }
                        let t = Instant::now();
                        let mut spins = 0u32;
                        while step == Step::Busy {
                            if dead.load(Relaxed) {
                                return st;
                            }
                            spins += 1;
                            if spins % 64 == 0 {
                                std::thread::yield_now();
                            } else {
                                for _ in 0..16 {
                                    std::hint::spin_loop();
                                }
                            }
                            step = self.descend(&mut s, store);
                        }
                        st.wait_ns += t.elapsed().as_nanos() as u64;
                    }
                    Step::Done => break,
                    Step::Full => {
                        // this simulation is still to do
                        tickets.fetch_sub(1, Relaxed);
                        full.store(true, Relaxed);
                        stop.store(true, Relaxed);
                        break;
                    }
                }
            }
            if step != Step::Full {
                st.sims += 1;
                st.depth += s.path.len() as u64;
            }
            spare.push(s);
            let given = tickets.load(Relaxed);
            if st.sims % 64 == 0 && self.cfg.halt.is_some_and(|d| Instant::now() >= d) {
                stop.store(true, Relaxed);
            }
            if let Some(d) = self.cfg.deadline {
                if st.sims % 16 == 0 && (Instant::now() >= d || self.node(self.tree.root).proven.load(Relaxed) != 0) {
                    stop.store(true, Relaxed);
                }
            }
            // every 64 simulations of all threads together, as in `search_reuse`
            if early && (evaluated || threads * k > 1) && (st.sims * threads as u64) % 64 < threads as u64 {
                let flying = (threads * k) as u32 - 1;
                let left = flying
                    + match self.cfg.deadline {
                        Some(d) => {
                            let now = Instant::now();
                            let run = now.duration_since(start).as_secs_f64().max(1e-6);
                            (given as f64 / run * d.saturating_duration_since(now).as_secs_f64()) as u32
                        }
                        None => budget.saturating_sub(given),
                    };
                if self.decided(left) {
                    stop.store(true, Relaxed);
                }
            }
        }
    }
}

/// An evaluation cache for many threads: 64 locked shards, each cleared when
/// it is full. Same contents and use as `mcnet::CachedEval`.
pub struct SharedCache {
    shards: Vec<Mutex<KeyMap<EvalOut>>>,
    cap: usize,
}

impl SharedCache {
    pub fn new(cap: usize) -> Self {
        SharedCache { shards: (0..64).map(|_| Mutex::new(KeyMap::default())).collect(), cap: cap.div_ceil(64) }
    }

    /// Evaluations kept.
    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.lock().unwrap().len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        self.shards.iter().for_each(|s| s.lock().unwrap().clear());
    }

    /// The value kept for a position, if it is here.
    pub fn value(&self, key: u64) -> Option<f32> {
        self.shard(key).lock().unwrap().get(&key).map(|e| e.value)
    }

    /// (the map below takes its bucket from the low bits and its tag from the
    /// top seven, so the shard comes from the bits between)
    fn shard(&self, key: u64) -> &Mutex<KeyMap<EvalOut>> {
        &self.shards[(key >> 48) as usize % 64]
    }
}

pub struct Cached<'a, E> {
    pub inner: E,
    pub cache: &'a SharedCache,
}

impl<E: Evaluator> Evaluator for Cached<'_, E> {
    fn evaluate(&self, board: &Board, moves: &[Move]) -> EvalOut {
        let key = board.hash();
        let shard = self.cache.shard(key);
        if let Some(e) = shard.lock().unwrap().get(&key) {
            if self.inner.lazy() || e.logits.len() == moves.len() {
                return e.clone();
            }
        }
        let e = self.inner.evaluate(board, moves);
        let copy = e.clone();
        let mut c = shard.lock().unwrap();
        if c.len() >= self.cache.cap {
            c.clear();
        }
        c.insert(key, copy);
        e
    }

    fn lazy(&self) -> bool {
        self.inner.lazy()
    }

    fn policy(&self, board: &Board, moves: &[Move]) -> Vec<f32> {
        let key = board.hash();
        let shard = self.cache.shard(key);
        if let Some(e) = shard.lock().unwrap().get(&key) {
            if e.logits.len() == moves.len() {
                return e.logits.clone();
            }
        }
        let l = self.inner.policy(board, moves);
        let copy = l.clone();
        if let Some(e) = shard.lock().unwrap().get_mut(&key) {
            e.logits = copy;
        }
        l
    }
}

#[cfg(test)]
mod tests {
    use super::super::tree_rules::{cfg, noise, run, MID};
    use super::super::Tree;
    use super::*;

    const FENS: [&str; 5] = [
        MID,
        "2r2rk1/1bqnbppp/pp1ppn2/8/2PNP3/1PN1BP2/P2Q2PP/2RR1BK1 w - - 0 15",
        "8/5pk1/6p1/3P4/1p3P2/1P4P1/5K2/8 w - - 0 40",
        "7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", // mates and repetitions
        "4k3/8/8/8/8/8/3QP3/4K3 w - - 90 90", // the 50-move limit
    ];

    const NODES: usize = 1 << 22;

    fn setup(threads: usize, inflight: usize, vloss: f32) -> Setup {
        Setup { threads, inflight, vloss }
    }

    /// Over the node's visited edges: the sums of their values and squares.
    fn totals(n: &Node) -> (f32, f32) {
        if n.state.load(Acquire) != OPEN {
            return (0.0, 0.0);
        }
        let e = unsafe { std::slice::from_raw_parts(n.edges.load(Relaxed), n.seen.load(Relaxed) as usize) };
        (e.iter().map(|x| unpack(x.stat.load(Relaxed)).1).sum(), e.iter().map(|x| f(&x.before_or_sq)).sum())
    }

    /// Walk the tree: (nodes, evaluated nodes, visits that ended in terminal
    /// nodes); checks every count and sum on the way.
    fn check(t: &ParTree) -> (usize, u64, u64) {
        check_with(t, false, false)
    }

    /// `lost_differ`: moves proven lost do not have the sum of their subtree.
    /// `pruned`: nodes may have visits that their moves no longer show.
    fn check_with(t: &ParTree, lost_differ: bool, pruned: bool) -> (usize, u64, u64) {
        let (mut nodes, mut evaluated, mut ends) = (0, 0u64, 0u64);
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![t.root];
        while let Some(i) = stack.pop() {
            assert!(seen.insert(i), "node {i} has one parent");
            nodes += 1;
            let n = t.arena.get(i);
            let state = n.state.load(Acquire);
            assert!(matches!(state, OPEN | HAS_VALUE | TERMINAL | REPEATED), "nothing is left unfinished: {state}");
            evaluated += (state < TERMINAL) as u64;
            if state != OPEN {
                continue;
            }
            let (k, len) = (n.seen.load(Relaxed) as usize, n.n_edges.load(Relaxed) as usize);
            assert!(k <= len);
            let edges = unsafe { std::slice::from_raw_parts(n.edges.load(Relaxed), len) };
            let mut before = 0.0f32;
            for e in edges {
                if !t.squares || e.stat.load(Relaxed) == 0 {
                    assert_eq!(f(&e.before_or_sq).to_bits(), before.to_bits(), "the prior mass before an edge not visited, or without vspread");
                }
                before += e.prior;
            }
            if i == t.root && t.squares && !pruned {
                // all visits of the moves, and the root's own if it was once further down
                let (v, s) = unpack(t.through.stat.load(Relaxed));
                let own = v - visits(n);
                assert!(own <= 1);
                let (sum, sq) = totals(n);
                let x = f(&n.value);
                assert!((s - sum - own as f32 * x).abs() < 2e-3 * v as f32 + 1e-3, "root: {s} {sum}");
                assert!((f(&t.through.sq) - sq - own as f32 * x * x).abs() < 1e-3 * v as f32 + 1e-3, "root squares: {} {sq}", f(&t.through.sq));
            }
            for (j, e) in edges.iter().enumerate() {
                let (v, s) = unpack(e.stat.load(Relaxed));
                assert_eq!(e.fly.load(Relaxed), 0, "no virtual visit is left");
                assert_eq!(j < k, v > 0);
                assert_eq!(j < k, e.child.load(Relaxed) != NO_CHILD);
                if j >= k {
                    continue;
                }
                let c = t.arena.get(e.child.load(Relaxed));
                stack.push(e.child.load(Relaxed));
                assert_eq!(e.proven.load(Relaxed), c.proven.load(Relaxed));
                if c.state.load(Relaxed) >= TERMINAL {
                    ends += v as u64;
                    assert!((s + v as f32 * f(&c.value)).abs() < 1e-3 * v as f32);
                    if t.squares {
                        assert!((f(&e.before_or_sq) - v as f32 * f(&c.value).powi(2)).abs() < 1e-3 * v as f32);
                    }
                    continue;
                }
                // the child's own evaluation and its moves' visits
                if pruned && v > 1 + visits(c) {
                    continue;
                }
                assert_eq!(v, 1 + visits(c));
                if lost_differ && e.proven.load(Relaxed) == 1 {
                    continue; // a move proven lost may stand for the others: `discount`
                }
                let (below, below_sq) = totals(c);
                assert!((s + f(&c.value) + below).abs() < 2e-3 * v as f32 + 1e-3, "sums: {s} {below}");
                if t.squares {
                    let sq = f(&e.before_or_sq);
                    assert!((sq - f(&c.value).powi(2) - below_sq).abs() < 1e-3 * v as f32 + 1e-3, "squares: {sq} {below_sq}");
                    assert!(s * s <= sq * v as f32 * 1.001 + 1e-3, "no negative variance: {v} {s} {sq}");
                }
            }
            let p = |x: &Edge| x.proven.load(Relaxed);
            match n.proven.load(Relaxed) {
                1 => assert!(edges.iter().any(|e| p(e) == -1)),
                -1 => assert!(edges.iter().all(|e| p(e) == 1)),
                _ => assert!(!edges.iter().any(|e| p(e) == -1) && !edges.iter().all(|e| p(e) == 1), "a proof is carried up"),
            }
        }
        (nodes, evaluated, ends)
    }

    impl ParTree {
        pub(in super::super) fn same(&self, s: &Tree) {
            same_tree(self, s);
            check(self);
        }
    }

    /// Same edges, visits, sums (bit for bit), values and proofs everywhere;
    /// with `vspread` also the squares, and all three of the root.
    fn same_tree(t: &ParTree, s: &Tree) {
        if t.squares {
            let ((k, sum), m) = (unpack(t.through.stat.load(Relaxed)), &s.nodes[0]);
            assert_eq!((k, sum.to_bits(), f(&t.through.sq).to_bits()), (m.visits, m.vsum.to_bits(), m.vsq.to_bits()));
        }
        let mut stack = vec![(t.root, 0usize)];
        while let Some((i, j)) = stack.pop() {
            let (n, m) = (t.arena.get(i), &s.nodes[j]);
            assert_eq!(f(&n.value).to_bits(), m.value.to_bits());
            assert_eq!(n.proven.load(Relaxed), m.proven);
            assert_eq!(visits(n), m.edges.iter().map(|e| e.visits).sum::<u32>());
            let cold = unsafe { &*n.cold.get() };
            assert_eq!(cold.key, m.key);
            assert_eq!(n.state.load(Relaxed) == OPEN, !m.edges.is_empty());
            for k in 0..n.seen.load(Relaxed) as usize {
                let e = unsafe { &*n.edges.load(Relaxed).add(k) };
                let x = &m.edges[k];
                let (v, sum) = unpack(e.stat.load(Relaxed));
                assert_eq!((cold.moves[k], v, sum.to_bits(), e.prior.to_bits()), (x.mv, x.visits, x.value_sum.to_bits(), x.prior.to_bits()));
                if t.squares {
                    let c = &s.nodes[x.child as usize];
                    assert_eq!((v, sum, f(&e.before_or_sq).to_bits()), (c.visits, -c.vsum, c.vsq.to_bits()));
                }
                stack.push((e.child.load(Relaxed), x.child as usize));
            }
        }
    }

    /// `cfg` with exploration by value spread: off, half, and as it is played.
    fn spreads(sims: u32) -> [super::super::Config; 3] {
        [(0.0, 0.15), (0.5, 0.15), (1.0, 0.25)].map(|(vspread, vref)| super::super::Config { vspread, vref, ..cfg(sims) })
    }

    #[test]
    fn one_simulation_in_flight_is_the_sequential_search() {
        for fen in FENS {
            for lazy in [false, true] {
                for (early, stop_share) in [(false, 1.0), (true, 1.0), (true, 0.3)] {
                    for (mate1, fpu_mean, proven_mean, clock_from) in [(false, false, false, 100.0), (true, false, false, 100.0), (false, true, false, 100.0), (false, false, true, 100.0), (false, false, false, 2.0), (true, true, true, 2.0)] {
                        for c in spreads(6000) {
                            let ev = noise(lazy);
                            let b = Board::from_fen_plain(fen).unwrap();
                            let c = super::super::Config { early_stop: early, stop_share, mate1, fpu_mean, proven_mean, clock_from, ..c };
                            // `search_reuse` holds the stop rule
                            let (r, s) = super::super::search_reuse(c.clone(), &b, vec![], &ev, None);
                            let mut t = ParTree::new(&b, NODES);
                            let q = search(&mut t, &c, setup(1, 1, 0.0), &[], &|| noise(lazy));
                            same_tree(&t, &s);
                            check_with(&t, proven_mean, false);
                            assert_eq!(r.best_move, q.best_move);
                            assert_eq!(r.leaf_evals, q.leaf_evals);
                        }
                    }
                }
            }
        }
    }

    /// Lost moves taken out of the means by several threads at once: the sums
    /// still agree along every path (`check`).
    #[test]
    fn proven_means_add_up_with_threads() {
        for threads in [1, 2, 8] {
            for fen in [FENS[3], "rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2", "4k3/8/8/8/8/8/3QP3/4K3 w - - 90 90"] {
                for c in spreads(30_000) {
                    let mut t = ParTree::new(&Board::from_fen_plain(fen).unwrap(), NODES);
                    let c = super::super::Config { proven_mean: true, ..c };
                    search(&mut t, &c, setup(threads, 1, 0.0), &[], &|| noise(true));
                    check_with(&t, true, false);
                }
            }
        }
    }

    /// Repetition marks that end while several threads search: the counts and
    /// sums agree afterwards.
    #[test]
    fn repetition_marks_end_with_threads() {
        for (threads, c) in [1, 2, 8].into_iter().flat_map(|n| spreads(20_000).map(|c| (n, c))) {
            let mut b = Board::from_fen_plain("4k3/8/8/8/8/8/3Q4/4K3 w - - 4 40").unwrap();
            let mut t = ParTree::new(&b, NODES);
            let mut hist = vec![];
            for _ in 0..12 {
                let c = super::super::Config { rep_count: true, ..c.clone() };
                let r = search(&mut t, &c, setup(threads, 1, 0.0), &hist, &|| noise(true));
                check(&t);
                hist.push(b.hash());
                b = b.play(r.best_move.unwrap());
                t.advance_to(&b);
            }
        }
    }

    /// The spread changes the search at all (else the tests above show nothing).
    #[test]
    fn the_spread_changes_the_choices() {
        let b = Board::from_fen_plain(MID).unwrap();
        let seen = spreads(6000).map(|c| {
            let mut t = ParTree::new(&b, NODES);
            search(&mut t, &c, setup(1, 1, 0.0), &[], &|| noise(true));
            t.report(&c).edges.iter().map(|e| e.visits).collect::<Vec<_>>()
        });
        assert!(seen[0] != seen[1] && seen[1] != seen[2] && seen[0] != seen[2]);
    }

    /// A whole game with the tree kept, one or two plies at a time: the
    /// statistics move along with the root.
    #[test]
    fn a_game_with_reuse_is_the_sequential_game() {
        let all = |c: super::super::Config| [
            c.clone(),
            super::super::Config { proven_mean: true, ..c.clone() },
            super::super::Config { clock_from: 2.0, ..c.clone() },
            super::super::Config { rep_count: true, ..c.clone() },
            super::super::Config { proven_mean: true, clock_from: 2.0, rep_count: true, fpu_mean: true, ..c },
        ];
        for c in spreads(1500).into_iter().flat_map(all) {
            let ev = noise(true);
            let mut b = Board::from_fen_plain(MID).unwrap();
            let (mut t, mut s, mut hist, mut kept) = (ParTree::new(&b, NODES), None, vec![], 0);
            for ply in 0..40 {
                let (r, tree) = super::super::search_reuse(c.clone(), &b, hist.clone(), &ev, s);
                let q = search(&mut t, &c, setup(1, 1, 0.0), &hist, &|| noise(true));
                same_tree(&t, &tree);
                check_with(&t, c.proven_mean, false);
                assert_eq!(r.best_move, q.best_move);
                let Some(m) = r.best_move else { break };
                hist.push(b.hash());
                b = b.play(m);
                if ply % 3 != 0 {
                    // the reply the tree expects
                    let n = tree.nodes[0].edges.iter().find(|e| e.mv == m).unwrap().child as usize;
                    let Some(e) = tree.nodes[n].edges.iter().max_by_key(|e| e.visits) else { break };
                    hist.push(b.hash());
                    b = b.play(e.mv);
                }
                if b.legal_moves().is_empty() {
                    break;
                }
                s = Tree::reuse(tree, c.clone(), &b);
                assert_eq!(t.advance_to(&b), s.is_some());
                kept += s.is_some() as u32;
            }
            // (with a switch the game is another one, and may be shorter)
            let plain = !c.proven_mean && !c.rep_count && c.clock_from == 100.0;
            assert!(kept >= if plain { 10 } else { 5 }, "{kept}");
        }
    }

    /// Settings cannot change under a tree that is kept, only after `reset`.
    #[test]
    #[should_panic(expected = "vspread cannot be switched")]
    fn the_spread_cannot_be_switched_on_a_kept_tree() {
        let b = Board::from_fen_plain(MID).unwrap();
        let mut t = ParTree::new(&b, NODES);
        let [off, _, on] = spreads(100);
        search(&mut t, &off, setup(1, 1, 0.0), &[], &|| noise(true));
        t.reset(&b);
        search(&mut t, &on, setup(1, 1, 0.0), &[], &|| noise(true));
        search(&mut t, &off, setup(1, 1, 0.0), &[], &|| noise(true));
    }

    #[test]
    fn totals_add_up_with_threads_and_in_flight() {
        for (threads, inflight) in [(1, 2), (1, 13), (2, 1), (4, 1), (16, 1)] {
            for vloss in [0.0, 0.5] {
                for fen in FENS {
                    for (lazy, c) in [false, true].into_iter().flat_map(|l| spreads(20_000).map(|c| (l, c))) {
                        let b = Board::from_fen_plain(fen).unwrap();
                        let mut t = ParTree::new(&b, NODES);
                        search(&mut t, &c, setup(threads, inflight, vloss), &[], &|| noise(lazy));
                        let (_, evaluated, ends) = check(&t);
                        assert_eq!(t.stats.sims, 20_000);
                        assert_eq!(t.root_visits(), 20_000);
                        assert_eq!(t.stats.evals, evaluated);
                        assert_eq!(evaluated - 1 + ends, 20_000, "each simulation is one evaluation or one known result");
                    }
                }
            }
        }
    }

    /// A game's worth of moves on one tree: subtrees kept, memory reused.
    #[test]
    fn reuse_with_threads_over_a_game() {
        for (threads, c) in [1, 6].into_iter().flat_map(|k| spreads(5000).map(|c| (k, c))) {
            let mut b = Board::from_fen_plain(MID).unwrap();
            let mut t = ParTree::new(&b, NODES);
            let mut hist = vec![];
            for ply in 0..60 {
                let before = t.root_visits();
                let r = search(&mut t, &c, setup(threads, 1, 0.2), &hist, &|| noise(true));
                assert_eq!(t.root_visits(), before + 5000);
                check(&t);
                let Some(m) = r.best_move else { break };
                hist.push(b.hash());
                b = b.play(m);
                // every third move by the opponent of a real game: two plies at once
                if ply % 3 == 0 {
                    let Some(&m) = b.legal_moves().first() else { break };
                    hist.push(b.hash());
                    b = b.play(m);
                }
                if b.legal_moves().is_empty() {
                    break;
                }
                if ply == 20 {
                    // a position the tree does not know
                    b = Board::from_fen_plain(FENS[1]).unwrap();
                    hist.clear();
                }
                let kept = t.advance_to(&b);
                assert!(ply != 20 || !kept);
                if kept {
                    check(&t);
                }
                assert!(t.capacity() < 40 * CHUNK, "{} nodes", t.capacity());
            }
        }
    }

    /// The same long game five times on one tree: after the first time it
    /// takes little new memory (with blocks not dealt out it doubles).
    #[test]
    fn memory_stays_flat_over_long_games() {
        // 60 moves of ours in a game that runs from many legal moves to few
        let (mut b, mut game) = (Board::from_fen_plain(MID).unwrap(), vec![]);
        let mut rnd = super::super::Rng::new(3);
        while game.len() < 60 {
            let m = b.legal_moves();
            if m.is_empty() || b.insufficient_material() || b.halfmove_clock() >= 90 {
                b = Board::from_fen_plain(FENS[game.len() % 2]).unwrap();
                continue;
            }
            game.push(b.clone());
            for _ in 0..2 {
                let m = b.legal_moves();
                if !m.is_empty() {
                    b = b.play(m[rnd.next_u64() as usize % m.len()]);
                }
            }
        }
        for threads in [1, 4, 12] {
            let mut t = ParTree::new(&game[0], NODES);
            let mut mb = vec![];
            for _ in 0..5 {
                for b in &game {
                    t.advance_to(b);
                    search(&mut t, &cfg(20_000), setup(threads, 1, 0.0), &[], &|| noise(true));
                }
                mb.push(t.bytes() as f64 / 1e6);
            }
            println!("{threads} threads: MB after each game {mb:.0?}");
            assert!(mb[4] <= mb[0] * 1.6, "{threads} threads: {mb:?}");
        }
    }

    #[test]
    fn one_and_two_plies_down_are_the_same_as_in_the_sequential_tree() {
        let ev = noise(true);
        for plies in [1, 2] {
            let b = Board::from_fen_plain(MID).unwrap();
            let mut t = ParTree::new(&b, NODES);
            search(&mut t, &cfg(5000), setup(1, 1, 0.0), &[], &|| noise(true));
            let s = run(MID, cfg(5000), vec![], &ev);
            let mut at = 0;
            let mut nb = b.clone();
            for _ in 0..plies {
                let e = s.nodes[at].edges.iter().max_by_key(|e| e.visits).unwrap();
                nb = nb.play(e.mv);
                at = e.child as usize;
            }
            assert!(t.advance_to(&nb));
            let s = Tree::reuse(s, cfg(700), &nb).unwrap();
            same_tree(&t, &s);
            let (_, s) = super::super::search_reuse(cfg(700), &nb, vec![], &ev, Some(s));
            search(&mut t, &cfg(700), setup(1, 1, 0.0), &[], &|| noise(true));
            same_tree(&t, &s);
        }
    }

    #[test]
    fn threads_find_mates_and_stop_early() {
        let fen = "7k/8/8/8/8/8/R7/1R4K1 w - - 0 1";
        let b = Board::from_fen_plain(fen).unwrap();
        for threads in [2, 8] {
            for _ in 0..20 {
                let mut t = ParTree::new(&b, NODES);
                let c = super::super::Config { early_stop: true, ..cfg(200_000) };
                search(&mut t, &c, setup(threads, 1, 0.0), &[], &|| noise(true));
                check(&t);
                assert_eq!(t.arena.get(t.root).proven.load(Relaxed), 1);
                assert!(t.stats.sims < 200_000);
            }
        }
    }

    #[test]
    fn a_single_legal_move_and_a_mated_root() {
        for threads in [1, 8] {
            for (fen, some) in [("k7/8/8/8/8/8/1r6/K7 w - - 0 1", true), ("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", false)] {
                let mut t = ParTree::new(&Board::from_fen_plain(fen).unwrap(), NODES);
                let r = search(&mut t, &cfg(500), setup(threads, 1, 0.0), &[], &|| noise(true));
                assert_eq!(r.best_move.is_some(), some, "{fen}");
            }
        }
    }

    #[test]
    fn the_deadline_is_kept() {
        let mut t = ParTree::new(&Board::from_fen_plain(MID).unwrap(), NODES);
        let start = Instant::now();
        let c = super::super::Config { deadline: Some(start + std::time::Duration::from_millis(100)), ..cfg(u32::MAX) };
        search(&mut t, &c, setup(4, 1, 0.0), &[], &|| Cached { inner: noise(true), cache: Box::leak(Box::new(SharedCache::new(1000))) });
        assert!(start.elapsed().as_millis() < 400, "{:?}", start.elapsed());
        check(&t);
    }

    /// A full tree ends the search cleanly, and the next move has room again.
    #[test]
    fn a_full_tree_ends_the_search() {
        for threads in [1, 6] {
            let mut b = Board::from_fen_plain(MID).unwrap();
            let mut t = ParTree::new(&b, 10 * CHUNK);
            for _ in 0..6 {
                let r = search(&mut t, &cfg(1_000_000), setup(threads, 1, 0.0), &[], &|| noise(true));
                assert!(t.stats.sims < 1_000_000);
                assert!(t.capacity() <= 10 * CHUNK);
                check(&t);
                b = b.play(r.best_move.expect("a move"));
                t.advance_to(&b);
                let before = t.root_visits();
                search(&mut t, &cfg(500), setup(threads, 1, 0.0), &[], &|| noise(true));
                assert!(t.root_visits() > before, "room again");
                check(&t);
            }
        }
    }

    /// With `max_nodes` a full tree is pruned and every simulation is done.
    #[test]
    fn a_full_tree_goes_on_when_told() {
        for (threads, inflight) in [(1, 1), (1, 4), (6, 1)] {
            for c in spreads(200_000) {
                let mut b = Board::from_fen_plain(MID).unwrap();
                let limit = (threads + 1) * CHUNK;
                let mut t = ParTree::new(&b, limit);
                let c = super::super::Config { max_nodes: limit, proven_mean: true, ..c };
                let mut hist = vec![];
                for _ in 0..3 {
                    let before = t.root_visits();
                    let r = search(&mut t, &c, setup(threads, inflight, 0.0), &hist, &|| noise(true));
                    assert_eq!(t.stats.sims, 200_000);
                    assert_eq!(t.root_visits(), before + 200_000);
                    assert!(t.capacity() <= limit);
                    check_with(&t, true, true);
                    hist.push(b.hash());
                    b = b.play(r.best_move.expect("a move"));
                    t.advance_to(&b);
                }
            }
        }
    }

    /// Pruning cuts both trees alike, and the searches stay the same after it.
    #[test]
    fn pruning_is_the_same_in_both_trees() {
        let (mut proven, mut stripped) = (0, 0);
        for fen in FENS {
            for c in spreads(6000) {
                for (fpu_mean, to_stripped) in [(false, false), (true, false), (false, true)] {
                    let c = super::super::Config { fpu_mean, ..c.clone() };
                    let ev = noise(true);
                    let mut b = Board::from_fen_plain(fen).unwrap();
                    let (_, mut s) = super::super::search_reuse(c.clone(), &b, vec![], &ev, None);
                    let mut t = ParTree::new(&b, NODES);
                    search(&mut t, &c, setup(1, 1, 0.0), &[], &|| noise(true));
                    let mut before = check(&t).0;
                    assert_eq!(before, s.len());
                    for keep in [2000, 300] {
                        assert_eq!(t.prune(keep), s.prune(keep));
                        let (n, ..) = check_with(&t, false, true);
                        assert_eq!(n, s.len());
                        assert!(n <= keep || s.nodes[0].proven != 0, "{n} nodes, {keep} wanted");
                        assert!(if before <= keep { n == before } else { n < before && n * 20 > keep }, "{n} of {before} nodes left, {keep} wanted");
                        before = n;
                        same_tree(&t, &s);
                        // a proven node still shows the moves that prove it
                        for n in s.nodes.iter().filter(|n| n.proven != 0 && !n.terminal) {
                            assert!(!n.edges.is_empty());
                            proven += 1;
                        }
                    }
                    // one move on, with what is left: the main line, or a node that lost its moves
                    let bare = |e: &super::super::Edge| e.visits > 1 && !s.nodes[e.child as usize].terminal && s.nodes[e.child as usize].edges.is_empty();
                    let Some(e) = s.nodes[0].edges.iter().filter(|e| !to_stripped || bare(e)).max_by_key(|e| e.visits) else { continue };
                    stripped += to_stripped as u32;
                    b = b.play(e.mv);
                    let next = Tree::reuse(s, c.clone(), &b);
                    assert_eq!(t.advance_to(&b), next.is_some());
                    if let Some(next) = next {
                        assert_eq!(next.nodes[0].edge_visits, visits(t.arena.get(t.root)));
                        let (_, s) = super::super::search_reuse(c.clone(), &b, vec![], &ev, Some(next));
                        search(&mut t, &c, setup(1, 1, 0.0), &[], &|| noise(true));
                        same_tree(&t, &s);
                    }
                }
            }
        }
        assert!(proven > 0 && stripped > 0, "the test shows nothing: {proven} {stripped}");
    }

    /// A full tree is not pruned when that would take longer than there is time.
    #[test]
    fn no_pruning_past_the_time() {
        let b = Board::from_fen_plain(MID).unwrap();
        let limit = 2 * CHUNK;
        let sims = 100_000;
        for (left_ms, ends) in [(0, true), (3, true), (3_600_000, false)] {
            // (`cfg.deadline` alone would end the search by itself)
            let by = || Some(Instant::now() + std::time::Duration::from_millis(left_ms));
            let mut t = ParTree::new(&b, limit);
            let c = super::super::Config { max_nodes: limit, prune_by: by(), ..cfg(sims) };
            search(&mut t, &c, setup(1, 1, 0.0), &[], &|| noise(true));
            assert_eq!(t.stats.sims < sims as u64, ends, "{left_ms} ms: {}", t.stats.sims);
            check_with(&t, false, true);
            let c = super::super::Config { prune_by: by(), ..c };
            let (r, s) = super::super::search_reuse(c, &b, vec![], &noise(true), None);
            assert_eq!(s.sims_done() < sims as usize, ends, "{left_ms} ms: {}", s.sims_done());
            assert!(r.best_move.is_some());
        }
        // the estimate follows the measurement, and a deadline counts as well
        let c = super::super::Config { deadline: Some(Instant::now() + std::time::Duration::from_millis(500)), ..cfg(1) };
        assert!(Cut::in_time(&c, 1000, &mut 1000.0) && !Cut::in_time(&c, 1_000_000, &mut 1000.0));
        let mut t = ParTree::new(&b, NODES);
        search(&mut t, &cfg(20_000), setup(1, 1, 0.0), &[], &|| noise(true));
        t.prune(10_000);
        assert!(t.prune_ns > 0.0 && t.prune_ns != Cut::NS);
        // twice what it took
        let second = Instant::now().checked_sub(std::time::Duration::from_secs(1)).unwrap();
        assert!(Cut::cost(second, 1_000_000) >= 2000.0);
    }

    /// One slow pruning: the estimate goes with the tree from move to move,
    /// falls with every search it ends, and a new tree does not have it.
    #[test]
    fn a_slow_pruning_is_forgotten() {
        let mut b = Board::from_fen_plain(MID).unwrap();
        let limit = 2 * CHUNK;
        let slow = 64.0 * Cut::NS; // a second for the full tree
        let c = |sims| super::super::Config { max_nodes: limit, prune_by: Some(Instant::now() + std::time::Duration::from_millis(400)), ..cfg(sims) };
        let mut t = ParTree::new(&b, limit);
        search(&mut t, &cfg(3000), setup(1, 1, 0.0), &[], &|| noise(true));
        let (_, mut s) = super::super::search_reuse(cfg(3000), &b, vec![], &noise(true), None);
        (t.prune_ns, s.prune_ns) = (slow, slow);
        let m = s.nodes[0].edges.iter().max_by_key(|e| e.visits).unwrap().mv;
        b = b.play(m);
        assert!(t.advance_to(&b));
        let mut s = Tree::reuse(s, c(0), &b).unwrap();
        assert_eq!((t.prune_ns, s.prune_ns), (slow, slow));
        // refused, at half the cost each time, until it fits
        for want in [slow / 2.0, slow / 4.0] {
            search(&mut t, &c(100_000), setup(1, 1, 0.0), &[], &|| noise(true));
            assert!(t.stats.sims < 100_000);
            assert_eq!(t.prune_ns, want);
            s = super::super::search_reuse(c(100_000), &b, vec![], &noise(true), Some(Tree { cfg: c(100_000), finished: false, next_sim: 0, ..s })).1;
            assert!(s.sims_done() < 100_000);
            assert_eq!(s.prune_ns, want);
        }
        let mut ns = 1.5 * Cut::NS;
        let late = super::super::Config { prune_by: Some(Instant::now()), ..cfg(1) };
        assert!(!Cut::in_time(&late, limit, &mut ns) && ns == Cut::NS && !Cut::in_time(&late, limit, &mut ns) && ns == Cut::NS);
        t.prune_ns = slow;
        t.reset(&b);
        assert_eq!(t.prune_ns, Cut::NS);
    }

    /// The same position with another fifty-move clock is another root.
    #[test]
    fn another_clock_is_not_reused() {
        let b = Board::from_fen_plain("4k3/8/8/8/8/8/3QP3/4K3 w - - 0 40").unwrap();
        for (clock, kept) in [(2, true), (95, false)] {
            let mut t = ParTree::new(&b, NODES);
            search(&mut t, &cfg(5000), setup(1, 1, 0.0), &[], &|| noise(true));
            let (_, s) = super::super::search_reuse(cfg(5000), &b, vec![], &noise(true), None);
            let e = s.nodes[0].edges.iter().filter(|e| Board::uci(e.mv).starts_with('d') && !s.nodes[e.child as usize].edges.is_empty()).max_by_key(|e| e.visits).unwrap();
            let e = s.nodes[e.child as usize].edges.iter().find(|x| x.visits > 0 && !s.nodes[x.child as usize].terminal).unwrap();
            let fen = s.cold[e.child as usize].board.to_fen();
            let mut w: Vec<&str> = fen.split(' ').collect();
            assert_eq!(w[4], "2");
            let clock = format!("{clock}");
            w[4] = &clock;
            let next = Board::from_fen_plain(&w.join(" ")).unwrap();
            assert_eq!(t.advance_to(&next), kept);
            assert_eq!(Tree::reuse(s, cfg(100), &next).is_some(), kept);
        }
    }

    /// A panic in one thread's evaluator reaches the caller instead of
    /// leaving the other threads waiting for its node.
    #[test]
    fn a_panic_ends_all_threads() {
        struct Bad<E>(E, AtomicU32);
        impl<E: Evaluator> Evaluator for Bad<E> {
            fn evaluate(&self, b: &Board, m: &[Move]) -> EvalOut {
                if self.1.fetch_add(1, Relaxed) == 50 {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    panic!("(expected by this test)");
                }
                self.0.evaluate(b, m)
            }
            fn lazy(&self) -> bool {
                true
            }
            fn policy(&self, b: &Board, m: &[Move]) -> Vec<f32> {
                self.0.policy(b, m)
            }
        }
        // the second: six moves in all, so the threads crowd on the same nodes
        for fen in [MID, "7k/8/8/8/8/p7/P6P/K7 w - - 0 1"] {
            let made = AtomicU32::new(0);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut t = ParTree::new(&Board::from_fen_plain(fen).unwrap(), NODES);
                // only the first evaluator made fails
                let mk = || Bad(noise(true), AtomicU32::new(if made.fetch_add(1, Relaxed) == 0 { 0 } else { 1000 }));
                search(&mut t, &cfg(20_000_000), setup(6, 1, 0.0), &[], &mk);
            }));
            assert!(r.is_err());
        }
    }
}
