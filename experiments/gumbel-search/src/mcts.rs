//! Gumbel AlphaZero / Gumbel MuZero tree search experiment on top of `v0-engine`.
//!
//! This is a Rust port of the root and interior action-selection rules from
//! "Policy improvement by planning with Gumbel" (Danihelka et al., ICLR 2022)
//! as implemented in DeepMind's `mctx` (`gumbel_muzero_policy`, the "Full
//! Gumbel MuZero" variant):
//!
//! * Root: **Sequential Halving with Gumbel**. Sample `m` Gumbel variables, take
//!   the top-`m` actions by `g(a) + logit(a)`; the simulation schedule
//!   (`get_sequence_of_considered_visits`) visits the considered actions
//!   equally often in rounds, halving the considered set after each phase.
//!   Within a round the action is
//!   `argmax_{N(a) == considered_visit} g(a) + logit(a) + sigma(qhat(a))`.
//! * Interior nodes: deterministic regularised-policy selection
//!   `argmax_a [ softmax(logit + sigma(qhat))(a) - N(a) / (1 + sum_b N(b)) ]`.
//! * `sigma(qhat)` is the `qtransform_completed_by_mix_value` transform:
//!   unvisited actions are completed with the mixed value estimator, the values
//!   are rescaled to `[0, 1]`, then scaled by
//!   `(maxvisit_init + max_b N(b)) * value_scale` (mctx defaults: 50.0, 0.1).
//! * The played action is the best of the most-visited rooted actions by
//!   `g(a) + logit(a) + sigma(qhat(a))` (mctx calls this the considered visit).
//!
//! The leaf policy logits and value come from a pluggable [`Evaluator`].

use std::time::Instant;

use chesscore_nnue::Position as Board;
use chesscore::Move;

pub mod par;
pub mod fast;
/// Several outstanding leaves in one tree.
#[path = "batch.rs"]
pub mod batch;

const EPSILON: f32 = 1e-8;
const LOW_LOGIT: f32 = -1e9;

/// Search hyperparameters (defaults follow the mctx implementation of the
/// paper: `max_num_considered_actions = 16`, `maxvisit_init = 50`,
/// `value_scale = 0.1`, `gumbel_scale = 1.0`).
#[derive(Clone, Debug)]
pub struct Config {
    pub simulations: u32,
    pub max_considered: usize,
    pub maxvisit_init: f32,
    pub value_scale: f32,
    pub use_mixed_value: bool,
    pub rescale_values: bool,
    pub gumbel_scale: f32,
    pub seed: u64,
    /// Optional non-root selection override used only for ablations:
    /// `true` uses the paper's Full Gumbel MuZero interior rule; `false`
    /// falls back to plain PUCT (`q + cpuct * p * sqrt(sum N) / (1 + N)`).
    pub full_gumbel_interior: bool,
    /// PUCT exploration constant, only used when `full_gumbel_interior == false`.
    pub cpuct: f32,
    /// Ablation: PUCT at the root too (no sequential halving); the played move
    /// is then the most visited.
    pub root_puct: bool,
    /// MCTS-solver: propagate proven mates and steer selection by them.
    pub solver: bool,
    /// The visits a move got before it was proven lost no longer count with
    /// their values in the means above it (needs `solver`; not for the graph
    /// or `best_mix`, whose values are not plain means).
    pub proven_mean: bool,
    /// A position the game has seen once before is no draw yet (the rule asks
    /// for three occurrences); one that comes back within the search still is.
    pub rep_count: bool,
    /// Most nodes in the tree (0 = no limit; the shared tree has its own and
    /// only takes from this that it shall go on when it is full). A full tree
    /// is pruned to half of that and searched on.
    pub max_nodes: usize,
    /// No pruning that would not be done by then (nor by `deadline`): the
    /// search ends instead.
    pub prune_by: Option<Instant>,
    /// The search ends at this time at the latest, whatever `simulations` says (looked at every 64 simulations; nothing else hangs on it, unlike `deadline`).
    /// On a clock the budget is a number of simulations: one that is much slower than the moves before must not lose the game on time.
    pub halt: Option<Instant>,
    /// Evaluations fade to a draw as the fifty-move clock runs from this ply
    /// to 100 (100 = off, see `fade`).
    pub clock_from: f32,
    /// PUCT first-play reduction for unvisited moves (0 = off).
    pub fpu: f32,
    /// First-play value from the mean of the node's own evaluation and its
    /// visits so far, instead of from its own evaluation alone.
    pub fpu_mean: bool,
    /// Compact tree only (`fast`): a new leaf whose position was searched before
    /// with at least this many visits starts with the mean found there (0 = off).
    pub twin: u32,
    /// Compact tree only: a leaf whose best capture line wins at least this much
    /// (centipawns) goes to its first capture on the second visit, without the
    /// policy; that runs on the third, if there is one (0 = off).
    pub quick: i32,
    /// Nodes of a small alpha-beta search of our own (`probe`) at each node of
    /// the tree when it reaches `sub_at` visits (0: none); the node's mean
    /// moves by `sub_w` of the way to its score, and the means above with it.
    /// `sub_scale`: centipawns to value, tanh(cp / sub_scale).
    pub sub: u64,
    pub sub_at: u32,
    pub sub_w: f32,
    pub sub_scale: f32,
    /// With several threads on the compact tree: simulations below one much-visited
    /// node before the nodes above it hear of them (0, 1: one at a time), and the
    /// visits such a node must have.
    pub batch: u32,
    pub batch_at: u32,
    /// Policy temperature: priors are softmax(logits / temp).
    pub ptemp: f32,
    /// Compact tree with one thread only: another temperature for the moves of the
    /// root (0 = `ptemp`).
    pub root_ptemp: f32,
    /// Exploration grows with the visits of a node: cpuct + cgrow * ln(1 + visits / cbase).
    pub cgrow: f32,
    pub cbase: f32,
    /// Share of the exploration constant that follows the spread of the values
    /// backed up through the node, relative to `vref` (0 = off).
    pub vspread: f32,
    pub vref: f32,
    /// Backed-up value of a node: mean of its simulations, moved by up to this
    /// share towards its most visited move's value, as visits exceed `best_k`.
    /// Negative (question 102): from `best_k` visits on a node is worth this share of its
    /// best move *by value* and for the rest the mean (`Node::leaned`); below that the mean.
    pub best_mix: f32,
    pub best_k: f32,
    /// When a node gets its policy, look for a checkmating move; if there is
    /// one it takes all the prior, so the next simulation proves the win.
    pub mate1: bool,
    /// Positions reached by several move orders share one node (PUCT root only).
    pub graph: bool,
    /// An edge that has fallen behind its shared child is brought level (a
    /// simulation that evaluates nothing) when the values differ by more than
    /// this or it has under half of the child's visits.
    pub graph_eps: f32,
    /// Final move by mean - lcb * standard error among well visited moves (0 = most visited).
    pub lcb: f32,
    /// Stop at this time instead of after `simulations` (PUCT root only).
    pub deadline: Option<Instant>,
    /// Stop once the most visited root move cannot be overtaken.
    pub early_stop: bool,
    /// Of the simulations left, the share the runner-up is given in that rule
    /// (1 = all: the stop can never change the most visited move).
    pub stop_share: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            simulations: 128,
            max_considered: 16,
            maxvisit_init: 50.0,
            value_scale: 0.1,
            use_mixed_value: true,
            rescale_values: true,
            gumbel_scale: 1.0,
            seed: 1,
            full_gumbel_interior: true,
            cpuct: 1.5,
            root_puct: false,
            solver: false,
            proven_mean: false,
            clock_from: 100.0,
            max_nodes: 0,
            prune_by: None,
            halt: None,
            rep_count: false,
            fpu: 0.0,
            fpu_mean: false,
            twin: 0,
            quick: 0,
            sub: 0,
            sub_at: 32,
            sub_w: 1.0,
            sub_scale: 300.0,
            batch: 0,
            batch_at: 256,
            ptemp: 1.0,
            root_ptemp: 0.0,
            cgrow: 0.0,
            cbase: 4000.0,
            vspread: 0.0,
            vref: 0.15,
            best_mix: 0.0,
            best_k: 50.0,
            mate1: false,
            graph: false,
            graph_eps: 0.02,
            lcb: 0.0,
            deadline: None,
            early_stop: true,
            stop_share: 1.0,
        }
    }
}

impl Config {
    /// Does the game's `history` make a position with this key a draw?
    fn drawn_by(&self, history: &[u64], key: u64) -> bool {
        if self.rep_count { history.iter().filter(|&&k| k == key).count() >= 2 } else { history.contains(&key) }
    }

    /// An evaluation `v` of `board` with the fifty-move clock taken into
    /// account. (Outside the evaluator: its cache knows no clock.)
    fn fade(&self, v: f32, board: &Board) -> f32 {
        let (clock, from) = (board.halfmove_clock() as f32, self.clock_from);
        if from < 100.0 && clock > from { v * (100.0 - clock).max(0.0) / (100.0 - from) } else { v }
    }
}

/// What an evaluator returns for one position:
/// * `logits`: one policy logit per legal move (same order as `moves`);
///   the policy prior is `softmax(logits)`.
/// * `value`: estimated value in `[-1, 1]` from the side to move's point of
///   view (`+1` = winning, `-1` = losing, `0` = draw).
#[derive(Clone, Debug)]
pub struct EvalOut {
    pub logits: Vec<f32>,
    pub value: f32,
}

pub trait Evaluator {
    fn evaluate(&self, board: &Board, moves: &[Move]) -> EvalOut;

    /// First move and gain of the best capture line of the position evaluated last, if there is one.
    fn first_capture(&self) -> Option<(Move, i32)> {
        None
    }

    /// `MCTS_LATE`: the policy of a node that has not had `MCTS_LATE` visits yet, from a smaller net.
    fn early_policy(&self, board: &Board, moves: &[Move]) -> Vec<f32> {
        self.policy(board, moves)
    }

    /// Lazy evaluators return no logits from `evaluate`; the search asks for
    /// them with `policy` when it first selects a move at the node.
    fn lazy(&self) -> bool {
        false
    }
    fn policy(&self, _board: &Board, moves: &[Move]) -> Vec<f32> {
        vec![0.0; moves.len()]
    }
}

/// Uniform policy logits (all zero) and the handcrafted evaluation as value:
/// `value = tanh(cp / value_scale_cp)`.
pub struct HandcraftedEvaluator {
    pub value_scale_cp: f32,
}

impl Default for HandcraftedEvaluator {
    fn default() -> Self {
        HandcraftedEvaluator {
            value_scale_cp: 400.0,
        }
    }
}

impl Evaluator for HandcraftedEvaluator {
    fn evaluate(&self, board: &Board, moves: &[Move]) -> EvalOut {
        let cp = board.evaluate() as f32;
        EvalOut {
            logits: vec![0.0; moves.len()],
            value: (cp / self.value_scale_cp).tanh(),
        }
    }
}

/// Root edge summary returned to callers.
#[derive(Clone, Debug)]
pub struct RootEdgeInfo {
    pub mv: Move,
    pub prior: f32,
    pub visits: u32,
    pub q_value: f32,
    /// Improved policy `softmax(logits + sigma(completed_q))`.
    pub improved: f32,
}

#[derive(Clone, Debug)]
pub struct SearchReport {
    /// Action chosen like mctx: best by `g + logit + sigma(q)` among the
    /// most visited actions.
    pub best_move: Option<Move>,
    /// Argmax of the improved policy weights (no Gumbel).
    pub policy_move: Option<Move>,
    /// Root raw value estimate from the evaluator (side to move perspective).
    pub root_value: f32,
    pub edges: Vec<RootEdgeInfo>,
    pub nodes: usize,
    pub leaf_evals: u32,
    pub elapsed_ms: f64,
}

impl SearchReport {
    pub fn total_visits(&self) -> u32 {
        self.edges.iter().map(|e| e.visits).sum()
    }
}

struct Edge {
    mv: Move,
    /// softmax of the node's logits; its log serves as the logit where the
    /// Gumbel rules need one.
    prior: f32,
    visits: u32,
    /// Sum of action values from the node's side-to-move perspective.
    value_sum: f32,
    /// Cached for selection: value_sum / visits and prior / (1 + visits).
    mean: f32,
    pu: f32,
    /// The child's node index (`NO_CHILD` until visited).
    child: u32,
    /// The child's `proven` state, copied here so selection reads no child node.
    proven: i8,
    /// Outstanding simulations through this edge (`batch`).
    vl: u32,
}

impl Edge {
    fn logit(&self) -> f32 {
        self.prior.max(1e-30).ln()
    }

    fn q(&self, node_value: f32) -> f32 {
        if self.visits > 0 {
            self.value_sum / self.visits as f32
        } else {
            node_value
        }
    }
}

/// What a node needs only when it is created or expanded, kept apart from
/// `Node` so that descending the tree touches one cache line per node.
struct Cold {
    board: Board,
}

struct Node {
    /// Zobrist key of the position.
    key: u64,
    edges: Vec<Edge>,
    /// Raw value estimate from this node's side to move perspective.
    value: f32,
    visits: u32,
    terminal: bool,
    /// Terminal only because the position came back when the node was made:
    /// with `rep_count` that can end when the root moves on (`reopen`).
    repeated: bool,
    /// The first unvisited edge has the highest prior of the unvisited ones.
    next_ready: bool,
    /// The priors are those of `early_policy` (`MCTS_LATE`).
    early: bool,
    /// Over the edges: how many are visited (always the first ones under
    /// PUCT), their prior mass and their visits.
    seen: u16,
    seen_prior: f32,
    edge_visits: u32,
    /// Sum and sum of squares of the values backed up through this node (its
    /// side to move), and its most visited edge.
    vsum: f32,
    vsq: f32,
    best: u16,
    /// MCTS-solver state from this node's side to move: 1 proven win (a move
    /// to a proven loss exists), -1 proven loss (checkmated, or every move
    /// leads to a proven win), 0 unknown. Draws are never proven (repetitions
    /// depend on the path).
    proven: i8,
    /// Outstanding simulations through its edges (`batch`).
    vl: u32,
}

impl Node {
    /// What the node is worth to its side to move under a negative `best_mix`: the mean of its own evaluation and its moves, each move as
    /// its child is worth under this rule, and from `from` visits on `share` of the best of them in place of as much of the mean. As best
    /// counts a move with a twentieth of the node's visits, two at least, that is not proven lost.
    fn leaned(&self, share: f32, from: f32) -> f32 {
        let least = (self.visits / 20).max(2);
        let (mut n, mut sum, mut best) = (1, self.value, f32::NEG_INFINITY);
        for e in self.edges.iter().filter(|e| e.visits > 0) {
            n += e.visits;
            sum += e.mean * e.visits as f32;
            if e.visits >= least && e.proven != 1 {
                best = best.max(e.mean);
            }
        }
        let mean = sum / n as f32;
        if self.visits as f32 >= from && best > f32::NEG_INFINITY { share * best + (1.0 - share) * mean } else { mean }
    }

    fn empty() -> Node {
        Node { key: 0, edges: Vec::new(), value: 0.0, visits: 0, terminal: false, repeated: false, next_ready: false, early: false, seen: 0, seen_prior: 0.0, edge_visits: 0, vsum: 0.0, vsq: 0.0, best: 0, proven: 0, vl: 0 }
    }
}

/// `vspread`: what the exploration of a node is multiplied by, from the count,
/// sum and sum of squares of the values backed up through it. The spread has a
/// prior of 8 visits at the reference `vref`.
#[inline(always)]
fn spread_factor(cfg: &Config, visits: u32, vsum: f32, vsq: f32) -> f32 {
    let n = visits as f32;
    let m = vsum / n.max(1.0);
    let var = (vsq / n.max(1.0) - m * m).max(0.0);
    let r2 = cfg.vref * cfg.vref;
    let sd = ((var * n + 8.0 * r2) / (n + 8.0)).sqrt();
    1.0 - cfg.vspread + cfg.vspread * sd / cfg.vref.max(1e-3)
}

/// Which nodes `prune` strips of their moves: those with fewer visits than a
/// bound, except the root and proven ones (`fixed`).
struct Cut {
    /// Children of the nodes that stay, and of the others by their visits.
    fixed: usize,
    by_visits: Vec<usize>,
    bound: usize,
}

impl Cut {
    const TOP: usize = 1 << 16;
    /// Expected cost before the first pruning, in nanoseconds a node.
    const NS: f64 = 1000.0;

    fn new() -> Cut {
        Cut { fixed: 0, by_visits: vec![0; Self::TOP], bound: 0 }
    }

    fn count(&mut self, visits: u32, fixed: bool, children: usize) {
        if fixed { self.fixed += children } else { self.by_visits[(visits as usize).min(Self::TOP - 1)] += children }
    }

    /// The lowest bound that leaves at most `keep` nodes. (No node has more
    /// visits than its parent, so whatever stays hangs together.)
    fn choose(&mut self, keep: usize) {
        let mut nodes = 1 + self.fixed;
        self.bound = Self::TOP;
        while self.bound > 0 && nodes + self.by_visits[self.bound - 1] <= keep {
            self.bound -= 1;
            nodes += self.by_visits[self.bound];
        }
    }

    fn strips(&self, visits: u32, fixed: bool) -> bool {
        !fixed && (visits as usize).min(Self::TOP - 1) < self.bound
    }

    /// Is there time to prune a tree of `nodes`, at `ns` nanoseconds a node?
    /// If not, half of `ns` the next time (not under `NS`): one slow pruning
    /// must not rule out all later ones, which alone would correct it.
    fn in_time(cfg: &Config, nodes: usize, ns: &mut f64) -> bool {
        let need = std::time::Duration::from_nanos((nodes as f64 * *ns) as u64);
        let now = Instant::now();
        let yes = [cfg.deadline, cfg.prune_by].into_iter().flatten().all(|t| now + need <= t);
        if !yes && *ns > Self::NS {
            *ns = (*ns / 2.0).max(Self::NS);
        }
        yes
    }

    /// The cost to expect next time, from what this time took. (Measured on a
    /// server: 200 to 700 ns a node, and up to twice the time before.)
    fn cost(start: Instant, nodes: usize) -> f64 {
        2.0 * start.elapsed().as_nanos() as f64 / nodes.max(1) as f64
    }

    /// `keep` is half of the limit: is an eighth of it free now?
    fn enough(nodes: usize, keep: usize) -> bool {
        nodes <= 2 * keep - keep / 4
    }
}

const NO_CHILD: u32 = u32::MAX;
/// Positions with this many plies since a capture or pawn move are not shared.
const GRAPH_CLOCK: u32 = 60;

/// Zobrist keys are already uniform: use them as the hash.
#[derive(Default, Clone)]
pub struct KeyHasher(u64);
impl std::hash::Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("u64 keys only")
    }
    fn write_u64(&mut self, k: u64) {
        self.0 = k;
    }
}
pub type KeyMap<V> = std::collections::HashMap<u64, V, std::hash::BuildHasherDefault<KeyHasher>>;

/// Deterministic SplitMix64 RNG; only used for Gumbel samples.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in the open interval (0, 1).
    fn uniform(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Gumbel(0, 1) sample: -ln(-ln(U)).
    pub fn gumbel(&mut self) -> f32 {
        let u = self.uniform();
        (-(-u.ln()).ln()) as f32
    }
}

/// One Gumbel search as a resumable state machine. A tree never evaluates a
/// leaf itself: `advance` runs simulations until one needs a leaf evaluation
/// and returns the request, and `supply` feeds the result back. This lets many
/// trees share one batched evaluator call (see [`search_lockstep`]) while each
/// tree still makes exactly the choices a sequential search would make.
pub struct Tree {
    cfg: Config,
    nodes: Vec<Node>,
    /// Parallel to `nodes`.
    cold: Vec<Cold>,
    /// Legal moves of the position that awaits a policy (`load_legal`). Empty
    /// while a leaf awaits its value from a lazy evaluator: about half the
    /// leaves are never visited again, so their moves are never generated.
    legal: Vec<Move>,
    /// The evaluator gives leaves a value only (seen at the root).
    lazy: bool,
    rng: Rng,
    leaf_evals: u32,
    start: Instant,
    gumbels: Vec<f32>,
    considered_seq: Vec<u32>,
    next_sim: usize,
    pending: Option<Pending>,
    /// A simulation to continue from a node that has just got its policy.
    resume: Option<(Vec<(usize, usize)>, usize)>,
    /// `MCTS_LATE`: a node gets the policy of `policy` in place of `early_policy` at this many visits; 0: off. The root has it at once,
    /// except with the largest number, 4294967295, which is never: a check that the two nets do not get into each other's way.
    pub late_at: u32,
    root_idx: usize,
    finished: bool,
    /// Zobrist keys of earlier game positions (since the last irreversible
    /// move); a tree position that repeats one of them, or a position on its
    /// own path, is scored as a draw.
    history: Vec<u64>,
    /// Graph mode: the node of each position (positions near the 50-move
    /// limit are left out, their value depends on the clock).
    index: KeyMap<u32>,
    /// Simulations that ended without an evaluation at a shared node.
    pub free_sims: u32,
    /// Nodes where `mate1` found a mate.
    pub mates: u32,
    /// Expected cost of `prune`, in nanoseconds a node.
    prune_ns: f64,
}

enum Pending {
    /// The root itself awaits its evaluation.
    Root,
    /// A simulation stands at `node`, which has a value but no policy yet.
    Policy { path: Vec<(usize, usize)>, node: usize },
    /// A simulation awaits the evaluation of the new leaf `child`.
    Leaf { path: Vec<(usize, usize)>, child: usize },
}

impl Tree {
    /// Start a search from `root`. Resets the RNG seed first, so repeated
    /// searches with the same config are deterministic.
    pub fn new(cfg: Config, root: &Board) -> Self {
        let rng = Rng::new(cfg.seed);
        let mut tree = Tree {
            cfg,
            nodes: Vec::new(),
            cold: Vec::new(),
            legal: Vec::new(),
            lazy: false,
            rng,
            leaf_evals: 0,
            start: Instant::now(),
            gumbels: Vec::new(),
            considered_seq: Vec::new(),
            next_sim: 0,
            pending: None,
            resume: None,
            late_at: std::env::var("MCTS_LATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            root_idx: 0,
            finished: false,
            history: Vec::new(),
            index: KeyMap::default(),
            free_sims: 0,
            mates: 0,
            prune_ns: Cut::NS,
        };
        if tree.begin_node(root.clone()) {
            tree.root_idx = tree.nodes.len() - 1;
            tree.load_legal(tree.root_idx);
            tree.pending = Some(Pending::Root);
        } else {
            tree.finished = true;
        }
        tree
    }

    /// Tree reuse (PUCT root only): the subtree of `old` rooted at the
    /// evaluated node within two plies of its root that holds the
    /// position `root` becomes a new tree (visits and values kept). `None` if absent.
    /// (The fifty-move clock must agree too: a position given anew as a FEN
    /// can have another one.)
    pub fn reuse(mut old: Tree, cfg: Config, root: &Board) -> Option<Tree> {
        let (key, clock) = (root.hash(), root.halfmove_clock());
        if !cfg.root_puct || old.nodes.is_empty() {
            return None;
        }
        let mut found = None;
        let mut frontier = vec![0usize];
        for _ in 0..2 {
            let mut next = Vec::new();
            for &n in &frontier {
                for e in &old.nodes[n].edges {
                    if e.child != NO_CHILD {
                        next.push(e.child as usize);
                    }
                }
            }
            for &c in &next {
                let nd = &old.nodes[c];
                if found.is_none() && !nd.terminal && nd.key == key && (cfg.graph || old.cold[c].board.halfmove_clock() == clock) {
                    found = Some(c);
                }
            }
            frontier = next;
        }
        let start = found?;
        let mut nodes: Vec<Node> = Vec::with_capacity(old.nodes.len());
        let mut cold: Vec<Cold> = Vec::with_capacity(old.nodes.len());
        let mut moved = vec![NO_CHILD; old.nodes.len()];
        let mut taken: Vec<Option<(Node, Cold)>> = old.nodes.drain(..).zip(old.cold.drain(..)).map(Some).collect();
        let (n, c) = taken[start].take().unwrap();
        moved[start] = 0;
        nodes.push(n);
        cold.push(c);
        // breadth-first: `nodes` is its own queue
        let mut ni = 0;
        while ni < nodes.len() {
            for e in 0..nodes[ni].edges.len() {
                let c = nodes[ni].edges[e].child;
                if c != NO_CHILD {
                    if moved[c as usize] == NO_CHILD {
                        moved[c as usize] = nodes.len() as u32;
                        let (nd, cd) = taken[c as usize].take().expect("not moved yet");
                        nodes.push(nd);
                        cold.push(cd);
                    }
                    nodes[ni].edges[e].child = moved[c as usize];
                }
            }
            ni += 1;
        }
        // (more only if the node was pruned: the root counts what it has)
        nodes[0].edge_visits = nodes[0].edges.iter().map(|e| e.visits).sum();
        let mut index = KeyMap::default();
        if cfg.graph {
            index.reserve(nodes.len());
            for (i, (n, c)) in nodes.iter().zip(&cold).enumerate() {
                if c.board.halfmove_clock() < GRAPH_CLOCK {
                    index.insert(n.key, i as u32);
                }
            }
        }
        let n_edges = if nodes[0].edges.is_empty() { cold[0].board.core().legal_list().len() } else { nodes[0].edges.len() };
        Some(Tree {
            rng: Rng::new(cfg.seed),
            cfg,
            nodes,
            cold,
            legal: Vec::new(),
            lazy: old.lazy,
            leaf_evals: 0,
            start: Instant::now(),
            gumbels: vec![0.0; n_edges],
            considered_seq: Vec::new(),
            next_sim: 0,
            pending: None,
            resume: None,
            late_at: std::env::var("MCTS_LATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            root_idx: 0,
            finished: false,
            history: Vec::new(),
            index,
            free_sims: 0,
            mates: 0,
            prune_ns: old.prune_ns,
        })
    }

    /// Early stop for a PUCT root: true when the most visited root move can no
    /// longer be overtaken in the simulations left (they would all have to go
    /// to the runner-up).
    pub fn decided(&self) -> bool {
        if !self.cfg.root_puct || self.nodes.is_empty() || self.pending.is_some() {
            return false;
        }
        if self.nodes[0].proven != 0 {
            return true;
        }
        let (mut a, mut b) = (0u32, 0u32);
        for e in &self.nodes[0].edges {
            if e.visits > a {
                b = a;
                a = e.visits;
            } else if e.visits > b {
                b = e.visits;
            }
        }
        let left = match self.cfg.deadline {
            // simulations that still fit, at the rate of this search so far
            Some(d) => {
                let now = Instant::now();
                let done = now.duration_since(self.start).as_secs_f64().max(1e-6);
                (self.next_sim as f64 / done * d.saturating_duration_since(now).as_secs_f64()) as u32
            }
            None => (self.cfg.simulations as usize).saturating_sub(self.next_sim) as u32,
        };
        a > b.saturating_add((left as f64 * self.cfg.stop_share as f64) as u32)
    }

    /// Root instability (PUCT root): the most visited move has under `ratio`
    /// times the visits of the runner-up, or another move with at least a
    /// quarter of its visits has a better mean value.
    pub fn unstable(&self, ratio: f32) -> bool {
        if !self.cfg.root_puct || self.nodes.is_empty() || self.nodes[0].proven != 0 {
            return false;
        }
        let e = &self.nodes[0].edges;
        if e.len() < 2 {
            return false;
        }
        let mut idx: Vec<usize> = (0..e.len()).collect();
        idx.sort_by(|&a, &b| e[b].visits.cmp(&e[a].visits));
        let (a, b) = (&e[idx[0]], &e[idx[1]]);
        if (a.visits as f32) < ratio * b.visits as f32 {
            return true;
        }
        let qa = if a.visits > 0 { a.value_sum / a.visits as f32 } else { 0.0 };
        e.iter().any(|x| x.visits * 4 >= a.visits && x.visits > 0 && x.value_sum / x.visits as f32 > qa + 0.02 && !std::ptr::eq(x, a))
    }

    /// Allow `extra` more simulations after a finished search.
    pub fn extend(&mut self, extra: u32) {
        self.cfg.simulations += extra;
        self.finished = false;
    }

    /// Stop the search now (`advance` returns false from here on).
    pub fn stop(&mut self) {
        self.finished = true;
    }

    /// (evaluated nodes, nodes visited again after their evaluation): the
    /// second count is how many policies a lazy policy net would compute.
    pub fn expansion_stats(&self) -> (usize, usize) {
        let ev = self.nodes.iter().filter(|n| !n.terminal);
        (ev.clone().count(), ev.filter(|n| n.edges.iter().any(|e| e.visits > 0)).count())
    }

    /// Profile line: nodes, distinct positions, visits spent on copies of a
    /// position other than its most visited one, edges, mean and max depth.
    pub fn shape(&self) -> String {
        let mut best: std::collections::HashMap<u64, (u32, u64)> = std::collections::HashMap::new();
        let mut depth = vec![0u32; self.nodes.len()];
        let (mut edges, mut sum, mut maxd) = (0usize, 0u64, 0u32);
        for (i, n) in self.nodes.iter().enumerate() {
            let b = best.entry(n.key).or_default();
            b.0 = b.0.max(n.visits);
            b.1 += n.visits as u64;
            edges += n.edges.len();
            sum += depth[i] as u64;
            maxd = maxd.max(depth[i]);
            for e in &n.edges {
                if e.child != NO_CHILD {
                    depth[e.child as usize] = depth[i] + 1;
                }
            }
        }
        let copies: u64 = best.values().map(|b| b.1 - b.0 as u64).sum();
        let all: u64 = best.values().map(|b| b.1).sum();
        let sd: Vec<f32> = self.nodes.iter().filter(|n| n.visits >= 100).map(|n| { let k = n.visits as f32; (n.vsq / k - (n.vsum / k).powi(2)).max(0.0).sqrt() }).collect();
        let rsd = self.nodes.first().map_or(0.0, |n| { let k = n.visits.max(1) as f32; (n.vsq / k - (n.vsum / k).powi(2)).max(0.0).sqrt() });
        format!("sd root {rsd:.3} mean {:.3} nodes {} distinct {} visits-on-copies {:.3} edges/node {:.1} mean depth {:.1} max {} free {} mates {}", sd.iter().sum::<f32>() / sd.len().max(1) as f32, self.nodes.len(), best.len(),
            copies as f64 / all.max(1) as f64, edges as f64 / self.nodes.len().max(1) as f64, sum as f64 / self.nodes.len().max(1) as f64, maxd, self.free_sims, self.mates)
    }

    /// Nodes in memory.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Make room: nodes with few visits lose their moves and all below, and
    /// become leaves that keep their visits, value and place in the means. If
    /// the search comes back, it asks for their policy again. The visits asked
    /// for are the fewest that leave at most `keep` nodes. The root and proven
    /// nodes keep their moves. False if that does not free enough to go on.
    fn prune(&mut self, keep: usize) -> bool {
        if self.cfg.graph {
            return false; // nodes with several parents
        }
        let (start, before) = (Instant::now(), self.nodes.len());
        let kids = |n: &Node| n.edges.iter().filter(|e| e.child != NO_CHILD).count();
        let mut cut = Cut::new();
        for (i, n) in self.nodes.iter().enumerate() {
            cut.count(n.visits, i == 0 || n.proven != 0, kids(n));
        }
        cut.choose(keep);
        // a node comes after its parent, so one pass finds what stays
        let mut to = vec![NO_CHILD; self.nodes.len()];
        to[0] = 0;
        let mut kept = 0;
        for i in 0..self.nodes.len() {
            if to[i] == NO_CHILD {
                continue;
            }
            let n = &mut self.nodes[i];
            if cut.strips(n.visits, i == 0 || n.proven != 0) {
                (n.edges, n.seen, n.seen_prior, n.next_ready, n.best) = (Vec::new(), 0, 0.0, false, 0);
            }
            for e in n.edges.iter().filter(|e| e.child != NO_CHILD) {
                to[e.child as usize] = 0; // (its place follows when we get there)
            }
            to[i] = kept as u32;
            self.nodes.swap(kept, i);
            self.cold.swap(kept, i);
            kept += 1;
        }
        self.nodes.truncate(kept);
        self.cold.truncate(kept);
        for e in self.nodes.iter_mut().flat_map(|n| &mut n.edges).filter(|e| e.child != NO_CHILD) {
            e.child = to[e.child as usize];
        }
        self.prune_ns = Cut::cost(start, before);
        Cut::enough(kept, keep)
    }

    /// Simulations run so far in this search.
    pub fn sims_done(&self) -> usize {
        self.next_sim
    }

    /// Visits already at the root (reused trees start above zero).
    pub fn root_visits(&self) -> u32 {
        self.nodes.first().map_or(0, |n| n.visits)
    }

    /// Set the game history (Zobrist keys of earlier positions) for repetition draws.
    pub fn set_history(&mut self, history: Vec<u64>) {
        self.history = history;
    }

    /// Run simulations until one needs an evaluation (`true`; read it with
    /// `request`, answer with `supply`) or the search is complete (`false`;
    /// then call `finish`).
    pub fn advance(&mut self) -> bool {
        if let Some(Pending::Root) = self.pending {
            return true; // the root is the first request
        }
        assert!(self.pending.is_none(), "advance called with an evaluation outstanding");
        if self.finished {
            return false;
        }
        while self.next_sim < self.cfg.simulations as usize {
            // Simulations that end in known results never reach the caller, so
            // the deadline and a solved root are checked here as well.
            if self.next_sim % 64 == 63 && self.cfg.halt.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            if let Some(d) = self.cfg.deadline {
                if self.next_sim % 64 == 63 && (Instant::now() >= d || self.nodes[0].proven != 0) {
                    break;
                }
            }
            let max = self.cfg.max_nodes;
            if max > 0 && self.nodes.len() >= max && self.resume.is_none() && !(Cut::in_time(&self.cfg, self.nodes.len(), &mut self.prune_ns) && self.prune(max / 2)) {
                break;
            }
            let considered_visit = self.considered_seq.get(self.next_sim).copied().unwrap_or(0);
            if self.run_simulation(considered_visit) {
                return true;
            }
            self.next_sim += 1;
        }
        self.finished = true;
        false
    }

    /// The outstanding request: the position and its legal moves (none for the
    /// value of a leaf under a lazy evaluator).
    pub fn request(&self) -> (&Board, &[Move]) {
        let idx = match &self.pending {
            Some(Pending::Root) => self.root_idx,
            Some(Pending::Leaf { child, .. }) => *child,
            Some(Pending::Policy { node, .. }) => *node,
            None => panic!("request without a pending evaluation"),
        };
        (&self.cold[idx].board, &self.legal)
    }

    /// Is the outstanding request for a policy only (answer with `supply_policy`)?
    pub fn wants_policy(&self) -> bool {
        matches!(self.pending, Some(Pending::Policy { .. }))
    }

    fn wants_early_at(&self, node: usize) -> bool {
        self.late_at > 0 && (node != self.root_idx || self.late_at == u32::MAX) && self.nodes[node].visits < self.late_at
    }

    /// Is the outstanding policy request one for `early_policy`?
    pub fn wants_early(&self) -> bool {
        matches!(self.pending, Some(Pending::Policy { node, .. }) if self.nodes[node].edges.is_empty() && self.wants_early_at(node))
    }

    /// New priors for a node that has its moves (`MCTS_LATE`); `self.legal` holds them in the order of the logits.
    fn refresh(&mut self, idx: usize, logits: &[f32]) {
        let temp = self.cfg.ptemp;
        let priors = softmax_shifted(&logits.iter().map(|l| l / temp).collect::<Vec<_>>());
        let node = &mut self.nodes[idx];
        for e in &mut node.edges {
            e.prior = priors[self.legal.iter().position(|&m| m == e.mv).expect("the same moves")];
            e.pu = e.prior / (1.0 + e.visits as f32);
        }
        node.seen_prior = node.edges[..node.seen as usize].iter().map(|e| e.prior).sum();
        (node.next_ready, node.early) = (false, false);
        self.legal.clear();
    }

    /// Give a node its policy; the simulation goes on from it.
    pub fn supply_policy(&mut self, logits: &[f32]) {
        let Some(Pending::Policy { path, node }) = self.pending.take() else { panic!("no policy request") };
        if self.nodes[node].edges.is_empty() {
            let early = self.wants_early_at(node);
            self.expand(node, logits);
            self.nodes[node].early = early;
        } else {
            self.refresh(node, logits);
        }
        self.resume = Some((path, node));
    }

    /// Give the evaluation for the outstanding request back to the tree.
    pub fn supply(&mut self, eval: EvalOut) {
        match self.pending.take().expect("supply without a pending request") {
            Pending::Root => {
                let root = self.root_idx;
                self.lazy = eval.logits.is_empty();
                let num_actions = self.legal.len();
                self.fill_node(root, eval);
                self.gumbels = (0..num_actions)
                    .map(|_| self.cfg.gumbel_scale * self.rng.gumbel())
                    .collect();
                if !self.cfg.root_puct {
                    self.considered_seq = considered_visit_sequence(
                        self.cfg.max_considered.min(num_actions).max(1),
                        self.cfg.simulations as usize,
                    );
                }
            }
            Pending::Policy { .. } => panic!("a policy request needs supply_policy"),
            Pending::Leaf { path, child } => {
                self.fill_node(child, eval);
                let leaf_value = self.nodes[child].value;
                self.backup(path, child, leaf_value);
                self.next_sim += 1;
            }
        }
    }

    /// Final report (call after `advance` returned `None`).
    pub fn finish(&self) -> SearchReport {
        let start = self.start;
        let root_idx = self.root_idx;
        if self.nodes.is_empty() || self.nodes[root_idx].edges.is_empty() {
            return SearchReport {
                best_move: None,
                policy_move: None,
                root_value: self.nodes.get(root_idx).map_or(0.0, |n| n.value),
                edges: Vec::new(),
                nodes: self.nodes.len(),
                leaf_evals: self.leaf_evals,
                elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            };
        }
        let gumbels = &self.gumbels;

        // Root improved policy weights: softmax(logits + sigma(completed q)).
        let sigma = self.completed_scaled_qvalues(root_idx);
        let root_logits: Vec<f32> = self.nodes[root_idx].edges.iter().map(|e| e.logit()).collect();
        let improved = softmax_shifted(&add_logits(&root_logits, &sigma));

        // Played action: best by g + logit + sigma among the most visited
        // actions (mctx `score_considered(considered_visit = max visit)`).
        let max_visits = self.nodes[root_idx]
            .edges
            .iter()
            .map(|e| e.visits)
            .max()
            .unwrap_or(0);
        let shifted = shift_logits(&root_logits);
        let mut best: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in self.nodes[root_idx].edges.iter().enumerate() {
            let mut score = LOW_LOGIT.max(gumbels[i] + shifted[i] + sigma[i]);
            if e.visits != max_visits {
                score = f32::NEG_INFINITY;
            }
            if score > best_score {
                best_score = score;
                best = Some(i);
            }
        }
        if self.cfg.lcb > 0.0 && max_visits > 0 {
            let se = |e: &Edge| {
                let c = &self.nodes[e.child as usize];
                let n = c.visits.max(1) as f32;
                let m = c.vsum / n;
                (((c.vsq / n - m * m).max(0.0) + 1e-4) / n).sqrt()
            };
            let mut top = f32::NEG_INFINITY;
            for (i, e) in self.nodes[root_idx].edges.iter().enumerate() {
                if e.visits * 4 >= max_visits && e.child != NO_CHILD {
                    let s = e.mean - self.cfg.lcb * se(e);
                    if s > top {
                        top = s;
                        best = Some(i);
                    }
                }
            }
        }
        if self.cfg.solver && self.cfg.root_puct && !self.nodes[root_idx].edges.is_empty() {
            let r = &self.nodes[root_idx];
            let pv = |i: usize| {
                r.edges[i].proven
            };
            if let Some(i) = (0..r.edges.len()).find(|&i| pv(i) == -1) {
                best = Some(i);
            } else if best.map_or(false, |i| pv(i) == 1) {
                if let Some(i) = (0..r.edges.len()).filter(|&i| pv(i) != 1).max_by_key(|&i| r.edges[i].visits) {
                    best = Some(i);
                }
            }
        }
        let best_move = best.map(|i| self.nodes[root_idx].edges[i].mv);
        let policy_move = improved
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| self.nodes[root_idx].edges[i].mv);

        let prior_probs = softmax_shifted(&root_logits);
        let edges: Vec<RootEdgeInfo> = self.nodes[root_idx]
            .edges
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let q = if self.cfg.proven_mean && e.proven != 0 {
                    -e.proven as f32 // its sum may stand for the other moves (`discount`)
                } else if e.visits > 0 {
                    e.value_sum / e.visits as f32
                } else {
                    0.0
                };
                RootEdgeInfo {
                    mv: e.mv,
                    prior: prior_probs[i],
                    visits: e.visits,
                    q_value: q,
                    improved: improved[i],
                }
            })
            .collect();
        SearchReport {
            best_move,
            policy_move,
            root_value: self.nodes[root_idx].value,
            edges,
            nodes: self.nodes.len(),
            leaf_evals: self.leaf_evals,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        }
    }

    /// Fill a node created by `begin_node` with its evaluation.
    fn fill_node(&mut self, idx: usize, eval: EvalOut) {
        self.leaf_evals += 1;
        let node = &mut self.nodes[idx];
        node.value = self.cfg.fade(eval.value.clamp(-1.0, 1.0), &self.cold[idx].board);
        if !eval.logits.is_empty() {
            if self.legal.is_empty() {
                self.load_legal(idx); // a cached policy came with the value
            }
            self.expand(idx, &eval.logits);
        }
    }

    /// Create the edges of an evaluated node from its policy logits.
    fn expand(&mut self, idx: usize, logits: &[f32]) {
        if self.cfg.mate1 {
            let core = self.cold[idx].board.core();
            let checks = chesscore::checking_flags(core.board(), &self.legal);
            let mate = (0..self.legal.len()).find(|&i| checks[i] && !core.play(self.legal[i]).has_legal_move());
            if let Some(i) = mate {
                let mut only = vec![-30.0; logits.len()];
                only[i] = 0.0;
                self.mates += 1;
                return self.expand_with(idx, &only);
            }
        }
        self.expand_with(idx, logits)
    }

    fn expand_with(&mut self, idx: usize, logits: &[f32]) {
        let temp = self.cfg.ptemp;
        let node = &mut self.nodes[idx];
        let priors = if temp == 1.0 { softmax_shifted(logits) } else { softmax_shifted(&logits.iter().map(|l| l / temp).collect::<Vec<_>>()) };
        node.edges = self
            .legal
            .drain(..)
            .zip(priors)
            .map(|(mv, prior)| Edge { mv, prior, visits: 0, value_sum: 0.0, mean: 0.0, pu: prior, child: NO_CHILD, proven: 0, vl: 0 })
            .collect();
    }

    /// Generate the legal moves of node `idx` for its policy.
    fn load_legal(&mut self, idx: usize) {
        self.legal.clear();
        self.legal.extend_from_slice(&self.cold[idx].board.core().legal_list());
    }

    /// Create a node. Returns `true` if it needs an evaluation (the caller must
    /// `fill_node` it); terminal and draw nodes are complete immediately.
    fn begin_node(&mut self, board: Board) -> bool {
        self.begin_node_rep(board, false)
    }

    fn begin_node_rep(&mut self, board: Board, repeated: bool) -> bool {
        // mate or stalemate, decided before the draw rules
        let stuck = !board.core().has_legal_move();
        // The root is searched even if the game could be claimed drawn: a move is
        // still owed when the other side (or the runner) plays on.
        let draw_by_rule = !stuck && !self.nodes.is_empty() && (repeated || board.halfmove_clock() >= 100 || board.insufficient_material());
        let terminal = stuck || draw_by_rule;
        let value = if stuck { terminal_value(&board) } else { 0.0 };
        self.nodes.push(Node {
            key: board.hash(),
            edges: Vec::new(),
            value,
            visits: 0,
            terminal,
            repeated: draw_by_rule && repeated && board.halfmove_clock() < 100 && !board.insufficient_material(),
            next_ready: false,
            early: false,
            seen: 0,
            seen_prior: 0.0,
            edge_visits: 0,
            vsum: 0.0,
            vsq: 0.0,
            best: 0,
            proven: if terminal && value <= -1.0 { -1 } else { 0 },
            vl: 0,
        });
        self.cold.push(Cold { board });
        !terminal
    }

    /// Back up the leaf value along `path` (negamax), ending at `leaf`.
    fn backup(&mut self, path: Vec<(usize, usize)>, leaf: usize, leaf_value: f32) {
        self.backup_from(path, Some(leaf), leaf_value)
    }

    /// `leaf` is `None` when the simulation ends on an edge without visiting
    /// its child (graph mode).
    fn backup_from(&mut self, path: Vec<(usize, usize)>, leaf: Option<usize>, leaf_value: f32) {
        // `v` is the value from the side-to-move perspective at the current node.
        let mut v = leaf_value;
        if let Some(leaf) = leaf {
            let l = &mut self.nodes[leaf];
            l.visits += 1;
            l.vsum += v;
            l.vsq += v * v;
        }
        let (bm, bk) = (self.cfg.best_mix, self.cfg.best_k);
        // the child's value from its own side to move, when it is not the plain mean
        let mut child_v: Option<f32> = None;
        for &(n, e) in path.iter().rev() {
            v = -v; // now from the perspective of the mover at node n
            let node = &mut self.nodes[n];
            node.visits += 1;
            node.edge_visits += 1;
            node.vsum += v;
            node.vsq += v * v;
            let edge = &mut node.edges[e];
            // (a reopened move under PUCT is among the seen ones already; so is one on its way, `batch`)
            if edge.visits == 0 && edge.vl == 0 && !(self.cfg.rep_count && e < node.seen as usize) {
                node.seen += 1;
                node.seen_prior += edge.prior;
            }
            edge.visits += 1;
            edge.value_sum += v;
            edge.mean = match child_v {
                Some(cv) => -cv,
                None => edge.value_sum / edge.visits as f32,
            };
            edge.pu = edge.prior / (1.0 + edge.visits as f32);
            if bm > 0.0 {
                let ev = edge.visits;
                if e != node.best as usize && ev > node.edges[node.best as usize].visits {
                    node.best = e as u16;
                }
                let w = bm * node.visits as f32 / (node.visits as f32 + bk);
                child_v = Some((1.0 - w) * node.vsum / node.visits as f32 + w * node.edges[node.best as usize].mean);
            } else if bm < 0.0 {
                child_v = Some(node.leaned(-bm, bk));
            }
        }
        if self.cfg.solver {
            for (i, &(n, e)) in path.iter().enumerate().rev() {
                let c = self.nodes[n].edges[e].child;
                if c == NO_CHILD {
                    break;
                }
                let cp = self.nodes[c as usize].proven;
                self.nodes[n].edges[e].proven = cp;
                if self.nodes[n].proven != 0 {
                    break;
                }
                if cp == -1 {
                    self.nodes[n].proven = 1;
                } else if cp == 1
                    && self.nodes[n].edges.iter().all(|x| x.proven == 1)
                {
                    self.nodes[n].proven = -1;
                } else {
                    if cp == 1 && self.cfg.proven_mean {
                        self.discount(&path[..=i]);
                    }
                    break;
                }
            }
        }
    }

    /// The last move of `path` was proven lost and its node has others: every
    /// lost move of the node now counts with the mean of what remains (the
    /// node's own evaluation and its other moves), here and in all nodes
    /// above; the squares likewise, so the spread is that of what remains too.
    /// Visits stay as they are.
    fn discount(&mut self, path: &[(usize, usize)]) {
        let (&(at, _), above) = path.split_last().expect("a move");
        let node = &self.nodes[at];
        let (k, sum) = node.edges.iter().filter(|e| e.proven != 1).fold((0, 0.0), |(k, sum), e| (k + e.visits, sum + e.value_sum));
        let mean = (node.value + sum) / (1 + k) as f32;
        let sq: f32 = self.nodes[at].edges.iter().filter(|e| e.proven != 1 && e.visits > 0).map(|e| self.nodes[e.child as usize].vsq).sum();
        let mean_sq = (self.nodes[at].value * self.nodes[at].value + sq) / (1 + k) as f32;
        let (mut change, mut change_sq) = (0.0, 0.0);
        for i in 0..self.nodes[at].edges.len() {
            let e = &mut self.nodes[at].edges[i];
            if e.proven != 1 {
                continue;
            }
            let (new, new_sq) = (mean * e.visits as f32, mean_sq * e.visits as f32);
            change += new - e.value_sum;
            e.value_sum = new;
            e.mean = new / e.visits as f32;
            // the lost node agrees with its edge
            let c = e.child as usize;
            change_sq += new_sq - self.nodes[c].vsq;
            (self.nodes[c].vsum, self.nodes[c].vsq) = (-new, new_sq);
        }
        self.nodes[at].vsum += change;
        self.nodes[at].vsq += change_sq;
        for &(n, e) in above.iter().rev() {
            change = -change;
            let node = &mut self.nodes[n];
            node.vsum += change;
            node.vsq += change_sq;
            let e = &mut node.edges[e];
            e.value_sum += change;
            e.mean = e.value_sum / e.visits as f32;
        }
    }

    /// The node at the end of `path` was a draw by repetition of a position
    /// that now lies before the root, seen once: it becomes a new leaf. Its
    /// visits (all of value 0) are taken off the path.
    fn reopen(&mut self, path: &[(usize, usize)], leaf: usize) {
        let n = &mut self.nodes[leaf];
        let k = n.visits;
        (n.terminal, n.repeated, n.visits) = (false, false, 0);
        for &(n, e) in path {
            let node = &mut self.nodes[n];
            node.visits -= k;
            node.edge_visits -= k;
            let e = &mut node.edges[e];
            e.visits -= k;
            // (the last move has no visit left; it gets one before the next selection)
            e.mean = e.value_sum / e.visits.max(1) as f32;
            e.pu = e.prior / (1.0 + e.visits as f32);
        }
    }

    /// One simulation: descend by the selection rules and back up values.
    /// Returns a request when the simulation reaches an unevaluated leaf; the
    /// backup then happens in `supply`.
    fn run_simulation(&mut self, considered_visit: u32) -> bool {
        let (mut path, mut node_idx) = self.resume.take().unwrap_or_default();
        loop {
            let n = &self.nodes[node_idx];
            if n.early && n.visits >= self.late_at {
                self.load_legal(node_idx);
                self.pending = Some(Pending::Policy { path, node: node_idx });
                return true;
            }
            if self.nodes[node_idx].edges.is_empty() {
                // a lazily evaluated node, visited again: it needs its policy now
                self.load_legal(node_idx);
                self.pending = Some(Pending::Policy { path, node: node_idx });
                return true;
            }
            let gumbels = &self.gumbels;
            let edge_idx = if node_idx == 0 && self.cfg.root_puct {
                self.pick_puct_edge(0)
            } else if node_idx == 0 {
                self.pick_root_edge(gumbels, considered_visit)
            } else if self.cfg.full_gumbel_interior {
                self.pick_interior_edge(node_idx)
            } else {
                self.pick_puct_edge(node_idx)
            };
            path.push((node_idx, edge_idx));

            let child = self.nodes[node_idx].edges[edge_idx].child;
            if self.cfg.graph {
                if child != NO_CHILD && !self.nodes[child as usize].terminal {
                    let (ev, em) = { let e = &self.nodes[node_idx].edges[edge_idx]; (e.visits, e.mean) };
                    let c = &self.nodes[child as usize];
                    let v = if self.cfg.drawn_by(&self.history, c.key) || path.iter().any(|&(n, _)| self.nodes[n].key == c.key) {
                        Some(0.0) // a repetition on this path; the child itself is untouched
                    } else if c.proven != 0 {
                        Some(c.proven as f32)
                    } else if ev < c.visits {
                        // the value that brings the edge level with its child
                        let target = -c.vsum / c.visits as f32;
                        if 2 * ev < c.visits || (target - em).abs() > self.cfg.graph_eps {
                            let sum = self.nodes[node_idx].edges[edge_idx].value_sum;
                            Some(-(target * (ev + 1) as f32 - sum).clamp(-1.0, 1.0))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(v) = v {
                        self.free_sims += 1;
                        self.backup_from(path, None, v);
                        return false;
                    }
                }
            }
            if child != NO_CHILD {
                node_idx = child as usize;
                if self.cfg.rep_count && self.nodes[node_idx].repeated {
                    let key = self.nodes[node_idx].key;
                    if !self.cfg.drawn_by(&self.history, key) && !path.iter().any(|&(n, _)| self.nodes[n].key == key) {
                        self.reopen(&path, node_idx);
                        if self.lazy {
                            self.legal.clear();
                        } else {
                            self.load_legal(node_idx);
                        }
                        self.pending = Some(Pending::Leaf { path, child: node_idx });
                        return true;
                    }
                }
                if self.nodes[node_idx].terminal {
                    let leaf_value = self.nodes[node_idx].value;
                    self.backup(path, node_idx, leaf_value);
                    return false;
                }
                continue;
            }

            // Expand the child node; its evaluation comes back through `supply`.
            let mv = self.nodes[node_idx].edges[edge_idx].mv;
            let child_board = self.cold[node_idx].board.play(mv);
            let key = child_board.hash();
            let repeated = self.cfg.drawn_by(&self.history, key)
                || path.iter().any(|&(n, _)| self.nodes[n].key == key);
            if self.cfg.graph {
                if repeated {
                    self.free_sims += 1;
                    self.backup_from(path, None, 0.0);
                    return false;
                }
                if child_board.halfmove_clock() < GRAPH_CLOCK {
                    if let Some(&n) = self.index.get(&key) {
                        // known position: link it and take its value so far
                        let c = &self.nodes[n as usize];
                        let v = if c.proven != 0 { c.proven as f32 } else if c.visits > 0 { c.vsum / c.visits as f32 } else { c.value };
                        self.nodes[node_idx].edges[edge_idx].child = n;
                        self.free_sims += 1;
                        self.backup_from(path, None, v);
                        return false;
                    }
                    self.index.insert(key, self.nodes.len() as u32);
                }
            }
            let needs_eval = self.begin_node_rep(child_board, repeated);
            let child_idx = self.nodes.len() - 1;
            self.nodes[node_idx].edges[edge_idx].child = child_idx as u32;
            if needs_eval {
                if self.lazy {
                    self.legal.clear();
                } else {
                    self.load_legal(child_idx);
                }
                self.pending = Some(Pending::Leaf { path, child: child_idx });
                return true;
            }
            let leaf_value = self.nodes[child_idx].value;
            self.backup(path, child_idx, leaf_value);
            return false;
        }
    }

    /// Root selection (Sequential Halving with Gumbel / mctx
    /// `gumbel_muzero_root_action_selection`).
    fn pick_root_edge(&self, gumbels: &[f32], considered_visit: u32) -> usize {
        let node = &self.nodes[0];
        let sigma = self.completed_scaled_qvalues(0);
        let logits: Vec<f32> = node.edges.iter().map(|e| e.logit()).collect();
        let shifted = shift_logits(&logits);
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in node.edges.iter().enumerate() {
            let mut score = LOW_LOGIT.max(gumbels[i] + shifted[i] + sigma[i]);
            if e.visits != considered_visit {
                score = f32::NEG_INFINITY;
            }
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        best
    }

    /// Interior selection (Full Gumbel MuZero, Eq. 14 + mctx
    /// `gumbel_muzero_interior_action_selection`):
    /// argmax_a softmax(logits + sigma)(a) - N(a) / (1 + sum_b N(b)).
    fn pick_interior_edge(&self, node_idx: usize) -> usize {
        let node = &self.nodes[node_idx];
        let sigma = self.completed_scaled_qvalues(node_idx);
        let logits: Vec<f32> = node.edges.iter().map(|e| e.logit()).collect();
        let probs = softmax_shifted(&add_logits(&logits, &sigma));
        let sum_visits: u32 = node.edges.iter().map(|e| e.visits).sum();
        let denom = 1.0 + sum_visits as f32;
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in node.edges.iter().enumerate() {
            let score = probs[i] - e.visits as f32 / denom;
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        best
    }

    /// PUCT selection: `q + cpuct * prior * sqrt(max(1, sum N)) / (1 + N)`.
    /// Unvisited edges share one first-play value, so only the one with the
    /// highest prior can win: it is swapped to the end of the visited prefix
    /// here, and selection never looks further.
    fn pick_puct_edge(&mut self, node_idx: usize) -> usize {
        let node = &mut self.nodes[node_idx];
        let n = node.seen as usize;
        if n < node.edges.len() && !node.next_ready {
            let mut m = n;
            for i in n + 1..node.edges.len() {
                if node.edges[i].prior > node.edges[m].prior {
                    m = i;
                }
            }
            node.edges.swap(n, m);
            node.next_ready = true;
        }
        let mut c = self.cfg.cpuct;
        if self.cfg.cgrow != 0.0 {
            c += self.cfg.cgrow * (1.0 + node.edge_visits as f32 / self.cfg.cbase).ln();
        }
        if self.cfg.vspread > 0.0 {
            c *= spread_factor(&self.cfg, node.visits, node.vsum, node.vsq);
        }
        let c = c * (node.edge_visits.max(1) as f32).sqrt();
        // First-play value: the node's value (or mean), less `fpu` times the root of the
        // prior mass already visited (0 = off).
        let base = if self.cfg.fpu_mean {
            // (not `edge_visits`: a pruned node keeps those of moves it lost)
            let (k, sum) = node.edges[..n].iter().fold((0, 0.0), |(k, sum), e| (k + e.visits, sum + e.value_sum));
            (node.value + sum) / (1 + k) as f32
        } else {
            node.value
        };
        let fpu = base - self.cfg.fpu * node.seen_prior.sqrt();
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in node.edges[..n].iter().enumerate() {
            let mut score = e.mean + c * e.pu;
            if self.cfg.solver && e.proven != 0 {
                if e.proven == -1 {
                    return i;
                }
                score -= 1e9;
            }
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        if let Some(e) = node.edges.get(n) {
            if fpu + c * e.prior > best_score {
                best = n;
                node.next_ready = false; // it gets its visit now
            }
        }
        best
    }

    /// mctx `qtransform_completed_by_mix_value`: per-action sigma(qhat) from
    /// the perspective of the player to move at `node_idx`.
    fn completed_scaled_qvalues(&self, node_idx: usize) -> Vec<f32> {
        let node = &self.nodes[node_idx];
        let n = node.edges.len();
        let sum_visits: u32 = node.edges.iter().map(|e| e.visits).sum();

        let logits: Vec<f32> = node.edges.iter().map(|e| e.logit()).collect();
        let prior_probs = softmax_shifted(&logits);

        let value = if self.cfg.use_mixed_value {
            // mixed value = (raw_value + sumN * weighted_q) / (sumN + 1)
            let sum_probs: f32 = node
                .edges
                .iter()
                .zip(prior_probs.iter())
                .filter(|(e, _)| e.visits > 0)
                .map(|(_, p)| p.max(f32::MIN_POSITIVE))
                .sum();
            let weighted_q: f32 = if sum_probs > 0.0 {
                node.edges
                    .iter()
                    .zip(prior_probs.iter())
                    .filter(|(e, _)| e.visits > 0)
                    .map(|(e, p)| {
                        let q = e.value_sum / e.visits as f32;
                        p.max(f32::MIN_POSITIVE) * q / sum_probs
                    })
                    .sum()
            } else {
                0.0
            };
            (node.value + sum_visits as f32 * weighted_q) / (sum_visits as f32 + 1.0)
        } else {
            node.value
        };

        let mut completed = vec![0.0f32; n];
        for (i, e) in node.edges.iter().enumerate() {
            completed[i] = if e.visits > 0 {
                e.value_sum / e.visits as f32
            } else {
                value
            };
        }

        if self.cfg.rescale_values {
            let min_v = completed
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min);
            let max_v = completed
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let span = (max_v - min_v).max(EPSILON);
            for c in &mut completed {
                *c = (*c - min_v) / span;
            }
        }

        let max_visits = node.edges.iter().map(|e| e.visits).max().unwrap_or(0);
        let visit_scale = self.cfg.maxvisit_init + max_visits as f32;
        for c in &mut completed {
            *c *= visit_scale * self.cfg.value_scale;
        }
        completed
    }

}

/// Evaluates many leaves at once. Each entry of `reqs` is one leaf; the result
/// for `reqs[i]` must be at index `i`.
pub trait BatchEvaluator {
    /// Each request is (position, its legal moves); results in the same order.
    fn evaluate_batch(&self, reqs: &[(&Board, &[Move])]) -> Vec<EvalOut>;
}

/// Adapter: any single-leaf [`Evaluator`] is a (sequential) batch evaluator.
pub struct Sequential<'a>(pub &'a dyn Evaluator);

impl BatchEvaluator for Sequential<'_> {
    fn evaluate_batch(&self, reqs: &[(&Board, &[Move])]) -> Vec<EvalOut> {
        reqs.iter().map(|(b, m)| self.0.evaluate(b, m)).collect()
    }
}

/// Run one search per root, in lockstep: every step gathers the leaf requests
/// of all unfinished trees and evaluates them in one batch. Each tree makes
/// the same choices as a sequential search with the same config and seed.
pub fn search_lockstep(cfg: &Config, roots: &[Board], eval: &dyn BatchEvaluator) -> Vec<SearchReport> {
    let mut trees: Vec<Tree> = roots.iter().map(|r| Tree::new(cfg.clone(), r)).collect();
    let mut reports: Vec<Option<SearchReport>> = vec![None; roots.len()];
    loop {
        let mut owners: Vec<usize> = Vec::new();
        for (i, tree) in trees.iter_mut().enumerate() {
            if reports[i].is_some() {
                continue;
            }
            if tree.advance() {
                owners.push(i);
            } else {
                reports[i] = Some(tree.finish());
            }
        }
        if owners.is_empty() {
            break;
        }
        let outs = {
            let reqs: Vec<(&Board, &[Move])> = owners.iter().map(|&i| trees[i].request()).collect();
            eval.evaluate_batch(&reqs)
        };
        for (&i, out) in owners.iter().zip(outs) {
            trees[i].supply(out);
        }
    }
    reports.into_iter().map(|r| r.expect("every tree finishes")).collect()
}

/// Single-root search with the game history (repetition draws in the tree).
pub fn search_with_history(cfg: Config, root: &Board, history: Vec<u64>, eval: &dyn Evaluator) -> SearchReport {
    let mut tree = Tree::new(cfg, root);
    tree.set_history(history);
    while tree.advance() {
        let out = {
            let (b, m) = tree.request();
            eval.evaluate(b, m)
        };
        tree.supply(out);
    }
    tree.finish()
}

/// Like [`search_with_history`], starting from a reused tree if one is given
/// (it must be rooted at `root`); returns the tree for the next move.
pub fn search_reuse(cfg: Config, root: &Board, history: Vec<u64>, eval: &dyn Evaluator, prior: Option<Tree>) -> (SearchReport, Tree) {
    let mut tree = match prior {
        Some(t) => t,
        None => Tree::new(cfg, root),
    };
    tree.set_history(history);
    let early = tree.cfg.early_stop && std::env::var("MCTS_EARLYSTOP").map(|v| v != "0").unwrap_or(true);
    let deadline = tree.cfg.deadline;
    let mut evals = 0u32;
    while tree.advance() {
        if tree.wants_policy() {
            let early = tree.wants_early();
            let logits = {
                let (b, m) = tree.request();
                if early { eval.early_policy(b, m) } else { eval.policy(b, m) }
            };
            tree.supply_policy(&logits);
            continue;
        }
        let out = {
            let (b, m) = tree.request();
            eval.evaluate(b, m)
        };
        tree.supply(out);
        evals += 1;
        if evals % 16 == 0 && deadline.is_some_and(|d| Instant::now() >= d) {
            tree.stop();
            continue;
        }
        if early && tree.sims_done() % 64 == 0 && tree.decided() {
            tree.stop();
        }
    }
    // Time management: one extension when the root is unstable.
    let ext: f32 = std::env::var("MCTS_TMEXT").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    if ext > 0.0 && tree.sims_done() >= tree.cfg.simulations as usize && tree.unstable(1.5) {
        tree.extend((tree.cfg.simulations as f32 * ext) as u32);
        while tree.advance() {
            if tree.wants_policy() {
                let logits = {
                    let (b, m) = tree.request();
                    eval.policy(b, m)
                };
                tree.supply_policy(&logits);
                continue;
            }
            let out = {
                let (b, m) = tree.request();
                eval.evaluate(b, m)
            };
            tree.supply(out);
        }
    }
    (tree.finish(), tree)
}

/// Single-root search through the same state machine.
pub fn search_one(cfg: Config, root: &Board, eval: &dyn Evaluator) -> SearchReport {
    search_lockstep(&cfg, std::slice::from_ref(root), &Sequential(eval))
        .pop()
        .expect("one report")
}

/// Terminal value from the side-to-move perspective: mated = -1, stalemate = 0.
fn terminal_value(board: &Board) -> f32 {
    if board.is_in_check() {
        -1.0
    } else {
        0.0
    }
}

fn add_logits(logits: &[f32], sigma: &[f32]) -> Vec<f32> {
    logits
        .iter()
        .zip(sigma.iter())
        .map(|(l, s)| l + s)
        .collect()
}

fn shift_logits(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    logits.iter().map(|l| l - max).collect()
}

fn softmax_shifted(logits: &[f32]) -> Vec<f32> {
    let shifted = shift_logits(logits);
    let max = shifted.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = shifted.iter().map(|l| (l - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// mctx `seq_halving.get_sequence_of_considered_visits`: the visit count that
/// defines the considered actions for each simulation index.
pub fn considered_visit_sequence(max_considered: usize, num_simulations: usize) -> Vec<u32> {
    if max_considered <= 1 {
        return (0..num_simulations as u32).collect();
    }
    let log2max = (max_considered as f64).log2().ceil() as usize;
    let mut sequence: Vec<u32> = Vec::with_capacity(num_simulations);
    let mut visits = vec![0u32; max_considered];
    let mut num_considered = max_considered;
    while sequence.len() < num_simulations {
        let num_extra_visits = (num_simulations / (log2max * num_considered)).max(1);
        for _ in 0..num_extra_visits {
            sequence.extend_from_slice(&visits[..num_considered]);
            for v in visits.iter_mut().take(num_considered) {
                *v += 1;
            }
            if sequence.len() >= num_simulations {
                break;
            }
        }
        num_considered = (num_considered / 2).max(2);
    }
    sequence.truncate(num_simulations);
    sequence
}

/// Small helper: a two-action one-ply toy evaluator is not needed here; tests
/// use real chess positions. Also expose a tiny deterministic cache-free
/// uniform-random policy for smoke runs.
pub fn uniform_random_logits(num_actions: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..num_actions).map(|_| rng.gumbel()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    
    fn mate_in_one_board() -> Board {
        // Black king g8, pawns f7 g7 h7; white rook a1, king g1, pawns f2 g2 h2.
        // 1.Ra8# is checkmate.
        Board::from_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1").unwrap()
    }

    #[test]
    fn considered_visit_sequence_matches_shapes() {
        let seq = considered_visit_sequence(16, 64);
        assert_eq!(seq.len(), 64);
        // Phase 0 (16 actions): one round of 16 sims at considered_visit = 0.
        assert_eq!(&seq[..16], &[0u32; 16]);
        // Phase 1 (8 actions): two rounds, considered_visit 1 then 2.
        assert_eq!(&seq[16..24], &[1u32; 8]);
        assert_eq!(&seq[24..32], &[2u32; 8]);
        // Phase 2 (4 actions): four rounds, considered_visit 3, 4, 5, 6.
        assert_eq!(&seq[32..36], &[3u32; 4]);
        // Every simulation gets a considered visit and the budget is filled.
        assert_eq!(seq.len(), 64);
        let seq_small = considered_visit_sequence(4, 12);
        // m=4, log2max=2: first phase num_extra=ceil(12/(2*4))=1 -> visits 0,0,0,0
        // then k=2: num_extra=max(1,12/(2*2))=3 -> 3 rounds of [1,1]...
        assert_eq!(seq_small.len(), 12);
        assert!(seq_small.iter().all(|&v| v <= 4));
    }

    #[test]
    fn mate_in_one_is_found() {
        let board = mate_in_one_board();
        let evaluator = HandcraftedEvaluator::default();
        let cfg = Config {
            simulations: 64,
            max_considered: 64, // consider every legal move
            seed: 7,
            gumbel_scale: 0.0, // other moves already score ~0.99 here: noise would decide
            ..Config::default()
        };
        let report = search_one(cfg, &board, &evaluator);
        let best = report.best_move.expect("a move");
        assert_eq!(Board::uci(best), "a1a8", "found {}", Board::uci(best));
        let ra8 = report
            .edges
            .iter()
            .find(|e| Board::uci(e.mv) == "a1a8")
            .unwrap();
        assert!(ra8.visits > 0);
        assert!(ra8.q_value > 0.9, "q = {}", ra8.q_value);
    }

    #[test]
    fn a_drawn_root_still_gets_a_move() {
        for fen in ["8/5pk1/6p1/3P4/1p3P2/1P4P1/5K2/8 b - - 100 90", "8/8/4k3/8/8/3NK3/8/8 b - - 3 90"] {
            let b = Board::from_fen(fen).unwrap();
            let cfg = Config { simulations: 32, root_puct: true, full_gumbel_interior: false, ..Config::default() };
            let r = search_one(cfg, &b, &HandcraftedEvaluator::default());
            assert!(r.best_move.is_some(), "{fen}");
        }
    }

    #[test]
    fn after_ra8_is_checkmate_terminal() {
        let board = mate_in_one_board();
        let mv = board.parse_uci("a1a8").expect("legal");
        let after = board.play(mv);
        assert!(after.legal_moves().is_empty());
        assert!(after.is_in_check());
        assert_eq!(terminal_value(&after), -1.0);
    }

    #[test]
    fn captures_free_queen_and_value_sign() {
        // White queen on d1 can take a loose black queen on d8? Use a clean
        // position: white queen e2, black queen e5 undefended; white to move.
        let board = Board::from_fen("4k3/8/8/4q3/8/8/4Q3/4K3 w - - 0 1").unwrap();
        let evaluator = HandcraftedEvaluator::default();
        let cfg = Config {
            simulations: 128,
            max_considered: 16,
            seed: 3,
            ..Config::default()
        };
        let report = search_one(cfg, &board, &evaluator);
        assert!(report.root_value.abs() < 0.3);
        // The engine should see the free queen: it is equal material for the
        // moment, so the handcrafted eval prefers taking it (q high).
        let best = report.best_move.expect("move");
        let q_best = report
            .edges
            .iter()
            .find(|e| e.mv == best)
            .map(|e| e.q_value)
            .unwrap_or(0.0);
        assert!(q_best > 0.3, "q_best = {q_best} for {}", Board::uci(best));
    }

    #[test]
    fn deterministic_with_seed() {
        let board = Board::startpos();
        let evaluator = HandcraftedEvaluator::default();
        let cfg = Config {
            simulations: 64,
            seed: 42,
            ..Config::default()
        };
        let ra = search_one(cfg.clone(), &board, &evaluator);
        let rb = search_one(cfg.clone(), &board, &evaluator);
        assert_eq!(ra.best_move, rb.best_move);
        let va: Vec<u32> = ra.edges.iter().map(|e| e.visits).collect();
        let vb: Vec<u32> = rb.edges.iter().map(|e| e.visits).collect();
        assert_eq!(va, vb);
    }

    /// Throughput: one tree at a time with the scalar net vs 16 trees in
    /// lockstep with the batched net. Needs `GUMBEL_NET=/path/to/net.rdpol`.
    /// Run with `cargo test --release -- --ignored --nocapture bench_lockstep`.
    #[test]
    #[ignore]
    fn bench_lockstep() {
        let Ok(path) = std::env::var("GUMBEL_NET") else {
            println!("set GUMBEL_NET to a .rdpol file");
            return;
        };
        let net = crate::policy::PolicyNet::load(&path).expect("load net");
        let cfg = Config {
            simulations: 2000,
            max_considered: 16,
            seed: 5,
            ..Config::default()
        };
        let roots: Vec<Board> = (0..16)
            .map(|i| {
                let mut b = Board::startpos();
                for _ in 0..(i % 4) {
                    let mv = *b.legal_moves().first().unwrap();
                    b = b.play(mv);
                }
                b
            })
            .collect();
        let scalar_eval = crate::policy::NetEvaluator::new(&net);
        let t = std::time::Instant::now();
        let mut sims = 0u64;
        for r in &roots {
            let rep = search_one(cfg.clone(), r, &scalar_eval);
            sims += rep.edges.iter().map(|e| e.visits as u64).sum::<u64>();
        }
        let scalar = sims as f64 / t.elapsed().as_secs_f64();
        let batch_eval = crate::policy::NetBatch { net: &net, value_scale_cp: 400.0, qdepth: 0 };
        let t = std::time::Instant::now();
        let reps = search_lockstep(&cfg, &roots, &batch_eval);
        let batched_sims: u64 = reps.iter().map(|r| r.edges.iter().map(|e| e.visits as u64).sum::<u64>()).sum();
        let batched = batched_sims as f64 / t.elapsed().as_secs_f64();
        println!("scalar {scalar:.0} root sims/s, lockstep x16 {batched:.0} root sims/s, x{:.2}", batched / scalar);
    }

    #[test]
    fn lockstep_matches_one_tree_at_a_time() {
        let evaluator = HandcraftedEvaluator::default();
        let cfg = Config {
            simulations: 96,
            max_considered: 8,
            seed: 11,
            ..Config::default()
        };
        let roots = [
            Board::startpos(),
            Board::from_fen("4k3/8/8/4q3/8/8/4Q3/4K3 w - - 0 1").unwrap(),
            mate_in_one_board(),
        ];
        let together = search_lockstep(&cfg, &roots, &Sequential(&evaluator));
        for (root, t) in roots.iter().zip(&together) {
            let alone = search_one(cfg.clone(), root, &evaluator);
            assert_eq!(alone.best_move, t.best_move);
            assert_eq!(alone.root_value.to_bits(), t.root_value.to_bits());
            let va: Vec<u32> = alone.edges.iter().map(|e| e.visits).collect();
            let vb: Vec<u32> = t.edges.iter().map(|e| e.visits).collect();
            assert_eq!(va, vb);
        }
    }

    #[test]
    fn uniform_random_logits_deterministic() {
        let a = uniform_random_logits(20, 5);
        let b = uniform_random_logits(20, 5);
        assert_eq!(a, b);
    }
}

#[cfg(test)]
mod profile_parts {
    use chesscore_nnue::Position;
    use std::time::Instant;

    #[test]
    #[ignore]
    fn bench_position_parts() {
        let p = Position::startpos();
        let n = 200_000;
        let t = Instant::now();
        let mut s = 0;
        for _ in 0..n {
            s += p.clone().halfmove_clock();
        }
        println!("clone+drop: {:.0} ns  ({s})", t.elapsed().as_nanos() as f64 / n as f64);
        let t = Instant::now();
        let mut k = 0;
        for _ in 0..n {
            k += p.legal_moves().len();
        }
        println!("legal_moves: {:.0} ns ({k})", t.elapsed().as_nanos() as f64 / n as f64);
        let mv = p.legal_moves()[0];
        let t = Instant::now();
        let mut c = 0;
        for _ in 0..n {
            c += p.play(mv).halfmove_clock();
        }
        println!("play: {:.0} ns ({c})", t.elapsed().as_nanos() as f64 / n as f64);
        let t = Instant::now();
        let mut e = 0i64;
        for _ in 0..n {
            e += p.evaluate() as i64;
        }
        println!("evaluate: {:.0} ns ({e})", t.elapsed().as_nanos() as f64 / n as f64);
    }
}

#[cfg(test)]
mod profile_driver {
    use super::*;
    use chesscore_nnue::Position as Board;
    use std::time::Instant;

    #[test]
    #[ignore]
    fn bench_driver_overhead() {
        let Ok(path) = std::env::var("GUMBEL_NET") else { return };
        let net = crate::policy::PolicyNet::load(&path).expect("load net");
        let cfg = Config { simulations: 2000, max_considered: 16, seed: 5, ..Config::default() };
        let roots: Vec<Board> = (0..16).map(|_| Board::startpos()).collect();
        let se = crate::policy::NetEvaluator::new(&net);
        let count = |reps: &[SearchReport]| -> u64 { reps.iter().map(|r| r.leaf_evals as u64).sum() };
        // Same net, same leaves: sequential per-leaf vs lockstep with a sequential adapter.
        let t = Instant::now();
        let a = search_lockstep(&cfg, &roots, &Sequential(&se));
        let ta = t.elapsed().as_secs_f64();
        let bev = crate::policy::NetBatch { net: &net, value_scale_cp: 400.0, qdepth: 0 };
        let t = Instant::now();
        let b = search_lockstep(&cfg, &roots, &bev);
        let tb = t.elapsed().as_secs_f64();
        println!("leaf evals: seq-adapter {} in {:.2}s ({:.0}/s); batch {} in {:.2}s ({:.0}/s)",
            count(&a), ta, count(&a) as f64 / ta, count(&b), tb, count(&b) as f64 / tb);
    }
}

/// Tree selection, backup, draws, the solver, reuse and lazy expansion, with
/// hand-made evaluators (no nets).
#[cfg(test)]
mod tree_rules {
    use super::*;

    /// Values and logits from closures; `lazy` hides the logits from `evaluate`.
    pub(super) struct Fake<V, L> {
        value: V,
        logit: L,
        lazy: bool,
    }

    impl<V: Fn(&Board) -> f32, L: Fn(&Board, Move) -> f32> Evaluator for Fake<V, L> {
        fn evaluate(&self, b: &Board, moves: &[Move]) -> EvalOut {
            EvalOut { logits: if self.lazy { Vec::new() } else { self.policy(b, moves) }, value: (self.value)(b) }
        }
        fn lazy(&self) -> bool {
            self.lazy
        }
        fn policy(&self, b: &Board, moves: &[Move]) -> Vec<f32> {
            moves.iter().map(|&m| (self.logit)(b, m)).collect()
        }
    }

    fn mix(mut x: u64) -> f32 {
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((x ^ (x >> 31)) % 10_000) as f32 / 10_000.0
    }

    fn mv_id(m: Move) -> u64 {
        Board::uci(m).bytes().fold(7, |h, c| h.wrapping_mul(131).wrapping_add(c as u64))
    }

    /// Unrelated values in [-0.6, 0.6] and logits in [0, 3], fixed per position.
    pub(super) fn noise(lazy: bool) -> Fake<impl Fn(&Board) -> f32, impl Fn(&Board, Move) -> f32> {
        Fake { value: |b: &Board| 1.2 * mix(b.hash()) - 0.6, logit: |b: &Board, m| 3.0 * mix(b.hash() ^ mv_id(m).wrapping_mul(0x9E37_79B9)), lazy }
    }

    pub(super) fn cfg(sims: u32) -> Config {
        Config { simulations: sims, root_puct: true, full_gumbel_interior: false, gumbel_scale: 0.0, solver: true, cpuct: 1.8, fpu: 0.3, early_stop: false, ..Config::default() }
    }

    fn drive(mut t: Tree, ev: &dyn Evaluator) -> Tree {
        while t.advance() {
            if t.wants_policy() {
                let l = { let (b, m) = t.request(); ev.policy(b, m) };
                t.supply_policy(&l);
            } else {
                let o = { let (b, m) = t.request(); ev.evaluate(b, m) };
                t.supply(o);
            }
        }
        t
    }

    pub(super) fn run(fen: &str, c: Config, hist: Vec<u64>, ev: &dyn Evaluator) -> Tree {
        let mut t = Tree::new(c, &Board::from_fen_plain(fen).unwrap());
        t.set_history(hist);
        drive(t, ev)
    }

    pub(super) const MID: &str = "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";

    /// A root whose own evaluation is far below what its moves turn out to be
    /// worth tries more of them when the first-play value follows the mean.
    #[test]
    fn first_play_value_follows_the_mean() {
        let root = Board::from_fen_plain(MID).unwrap().hash();
        let ev = Fake { value: |b: &Board| if b.hash() == root { -0.9 } else if b.side_to_move() == chesscore::Color::White { 0.5 } else { -0.5 }, logit: |_: &Board, _| 0.0, lazy: true };
        let seen = |fpu_mean| run(MID, Config { fpu_mean, ..cfg(300) }, vec![], &ev).nodes[0].seen;
        assert!(seen(true) > 2 * seen(false), "{} {}", seen(true), seen(false));
    }

    /// An early stop leaves a lead over the share of what was left.
    #[test]
    fn stop_share_leaves_the_lead_it_asks_for() {
        for share in [0.1f32, 0.25, 0.5, 1.0] {
            let ev = noise(true);
            let (_, t) = search_reuse(Config { stop_share: share, early_stop: true, ..cfg(6000) }, &Board::from_fen_plain(MID).unwrap(), vec![], &ev, None);
            let mut v: Vec<u32> = t.nodes[0].edges.iter().map(|e| e.visits).collect();
            v.sort_unstable_by(|a, b| b.cmp(a));
            let left = 6000 - t.sims_done() as u32;
            eprintln!("share {share} {} {} left {left}", v[0], v[1]);
            assert!(left == 0 || v[0] > v[1] + (left as f32 * share) as u32, "{share}: {} {} {left}", v[0], v[1]);
        }
    }

    /// Counts and sums agree between edges, children and nodes.
    pub(super) fn check_counts(t: &Tree) {
        for (i, n) in t.nodes.iter().enumerate() {
            let s: u32 = n.edges.iter().map(|e| e.visits).sum();
            assert_eq!(s, n.edge_visits, "node {i}");
            assert_eq!(n.seen as usize, n.edges.iter().filter(|e| e.visits > 0).count());
            assert!(n.edges[..n.seen as usize].iter().all(|e| e.visits > 0), "visited edges come first");
            let p: f32 = n.edges.iter().filter(|e| e.visits > 0).map(|e| e.prior).sum();
            assert!((p - n.seen_prior).abs() < 1e-3);
            if !n.terminal {
                // (a fresh root's own evaluation is not counted; a reused one's was)
                assert!(n.visits == s + 1 || i == 0 && n.visits == s, "one visit is the node's own evaluation: {} {s}", n.visits);
            }
            for e in &n.edges {
                if e.child != NO_CHILD {
                    assert_eq!(e.visits, t.nodes[e.child as usize].visits);
                    assert!((e.value_sum + t.nodes[e.child as usize].vsum).abs() < 1e-2, "the child's sum, sign flipped");
                }
            }
        }
    }

    #[test]
    fn first_selection_takes_the_highest_prior() {
        // the favourite is neither the first nor the last move generated, at the root and below
        let b = Board::from_fen_plain(MID).unwrap();
        let fav = |b: &Board| { let m = b.legal_moves(); m[m.len() / 2] };
        assert_ne!(fav(&b), b.legal_moves()[0]);
        let ev = Fake { value: |_: &Board| 0.0, logit: |b: &Board, m| if m == fav(b) { 2.0 } else { 0.0 }, lazy: false };
        let t = run(MID, cfg(1), vec![], &ev);
        let e = t.nodes[0].edges.iter().find(|e| e.visits > 0).unwrap();
        assert_eq!(e.mv, fav(&b));
        let t = run(MID, cfg(300), vec![], &ev);
        let mut seen = 0;
        for (n, c) in t.nodes.iter().zip(&t.cold) {
            if n.edge_visits == 1 {
                assert_eq!(n.edges.iter().find(|e| e.visits > 0).unwrap().mv, fav(&c.board));
                seen += 1;
            }
        }
        assert!(seen > 10, "{seen}");
    }

    #[test]
    fn leaned_values_are_those_of_the_whole_tree() {
        for (share, from) in [(1.0, 16.0), (0.5, 16.0), (1.0, 64.0)] {
            let t = run(MID, Config { best_mix: -share, best_k: from, solver: false, ..cfg(4000) }, vec![], &noise(false));
            // from the leaves up, not as the search did it
            fn worth(t: &Tree, i: usize, share: f32, from: f32) -> f32 {
                let n = &t.nodes[i];
                let k: Vec<(u32, f32)> = n.edges.iter().filter(|e| e.visits > 0).map(|e| (e.visits, -worth(t, e.child as usize, share, from))).collect();
                if k.is_empty() {
                    return n.vsum / n.visits as f32;
                }
                let mean = (n.value + k.iter().map(|x| x.0 as f32 * x.1).sum::<f32>()) / (1 + k.iter().map(|x| x.0).sum::<u32>()) as f32;
                let best = k.iter().filter(|x| x.0 >= 2 && x.0 >= n.visits / 20).map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
                if n.visits as f32 >= from && best > f32::NEG_INFINITY { share * best + (1.0 - share) * mean } else { mean }
            }
            let (mut seen, mut moved) = (0, 0);
            for i in 0..t.nodes.len() {
                for e in t.nodes[i].edges.iter().filter(|e| e.visits > 0) {
                    assert!((e.mean + worth(&t, e.child as usize, share, from)).abs() < 1e-3, "node {i}: {} {}", e.mean, worth(&t, e.child as usize, share, from));
                    seen += 1;
                    moved += ((e.mean - e.value_sum / e.visits as f32).abs() > 0.01) as u32;
                }
            }
            assert!(seen > 1000 && moved > 20, "{seen} {moved}");
        }
    }

    #[test]
    fn selection_matches_the_formula_over_all_edges() {
        for fen in [MID, "2r2rk1/1bqnbppp/pp1ppn2/8/2PNP3/1PN1BP2/P2Q2PP/2RR1BK1 w - - 0 15"] {
            let mut t = run(fen, cfg(3000), vec![], &noise(false));
            check_counts(&t);
            let mut unvisited = 0;
            for i in 0..t.nodes.len() {
                if t.nodes[i].edges.is_empty() || t.nodes[i].edges.iter().any(|e| e.proven != 0) {
                    continue;
                }
                let n = &t.nodes[i];
                let tot: u32 = n.edges.iter().map(|e| e.visits).sum();
                let mass: f32 = n.edges.iter().filter(|e| e.visits > 0).map(|e| e.prior).sum();
                let first = n.value - 0.3 * mass.sqrt();
                let score = |e: &Edge| {
                    let q = if e.visits > 0 { e.value_sum / e.visits as f32 } else { first };
                    q + 1.8 * e.prior * (tot.max(1) as f32).sqrt() / (1.0 + e.visits as f32)
                };
                let top = n.edges.iter().map(score).fold(f32::NEG_INFINITY, f32::max);
                let k = t.pick_puct_edge(i);
                let e = &t.nodes[i].edges[k];
                assert!((score(e) - top).abs() < 1e-4, "node {i}: {} vs {top}", score(e));
                unvisited += (e.visits == 0 && tot > 0) as u32;
            }
            assert!(unvisited > 20, "the first-play value decided some of them: {unvisited}");
        }
    }

    #[test]
    fn values_flip_sign_at_every_ply() {
        // White is better by 0.5 everywhere
        let ev = Fake { value: |b: &Board| if b.side_to_move() == chesscore::Color::White { 0.5 } else { -0.5 }, logit: |_: &Board, _| 0.0, lazy: false };
        let t = run(MID, cfg(2000), vec![], &ev);
        check_counts(&t);
        for (n, c) in t.nodes.iter().zip(&t.cold) {
            let want = if c.board.side_to_move() == chesscore::Color::White { 0.5 } else { -0.5 };
            for e in n.edges.iter().filter(|e| e.visits > 0) {
                assert!((e.mean - want).abs() < 1e-4, "{} {want}", e.mean);
            }
        }
        // and a good reply counts against the move that allows it: White should not
        // leave the position where Black to move is worth +0.9 to Black
        let bad = Board::from_fen_plain(MID).unwrap().parse_uci("f3g1").unwrap();
        let key = Board::from_fen_plain(MID).unwrap().play(bad).hash();
        let ev = Fake { value: move |b: &Board| if b.hash() == key { 0.9 } else { 0.0 }, logit: |_: &Board, _| 0.0, lazy: false };
        let t = run(MID, cfg(60), vec![], &ev);
        let e = t.nodes[0].edges.iter().find(|e| e.mv == bad).unwrap();
        assert!(e.visits > 0 && e.mean < -0.5, "{} {}", e.visits, e.mean);
    }

    #[test]
    fn draws_by_repetition_clock_and_material() {
        let ev = Fake { value: |b: &Board| if b.side_to_move() == chesscore::Color::White { 0.8 } else { -0.8 }, logit: |_: &Board, _| 0.0, lazy: false };
        // a position of the game comes back
        let fen = "4k3/8/8/8/8/8/3QP3/4K3 w - - 4 40";
        let b = Board::from_fen_plain(fen).unwrap();
        let mv = b.parse_uci("d2d3").unwrap();
        let t = run(fen, cfg(200), vec![b.play(mv).hash()], &ev);
        let e = t.nodes[0].edges.iter().find(|e| e.mv == mv).unwrap();
        assert!(e.visits > 0 && e.mean == 0.0 && t.nodes[e.child as usize].terminal);
        assert!(t.nodes[0].edges.iter().any(|e| e.mean > 0.7));
        // a position comes back on the path itself: a node four plies below its twin
        let t = run("4k3/8/8/8/8/8/3QP3/4K3 w - - 4 40", cfg(6000), vec![], &ev);
        let (mut reps, mut stack) = (0, vec![(0usize, vec![])]);
        while let Some((i, path)) = stack.pop() {
            let n = &t.nodes[i];
            let mut p: Vec<u64> = path.clone();
            if path.contains(&n.key) {
                assert!(n.terminal && n.value == 0.0);
                reps += 1;
            }
            p.push(n.key);
            stack.extend(n.edges.iter().filter(|e| e.child != NO_CHILD).map(|e| (e.child as usize, p.clone())));
        }
        assert!(reps > 0);
        // the 50-move limit, except by a pawn move or a mate
        let fen = "4k3/8/8/8/8/8/3QP3/4K3 w - - 99 90";
        let t = run(fen, cfg(200), vec![], &ev);
        for e in t.nodes[0].edges.iter().filter(|e| e.visits > 0) {
            let pawn = Board::uci(e.mv).starts_with("e2");
            assert_eq!(t.nodes[e.child as usize].terminal, !pawn, "{}", Board::uci(e.mv));
        }
        let t = run("k7/8/1K6/8/8/8/8/7R w - - 99 90", cfg(200), vec![], &ev);
        assert_eq!(t.finish().best_move.map(Board::uci).unwrap(), "h1h8", "mate on the 100th ply counts");
        // material: the king takes the last pawn
        let t = run("4k3/8/8/8/8/8/3p4/3K4 w - - 0 1", cfg(100), vec![], &ev);
        let e = t.nodes[0].edges.iter().find(|e| Board::uci(e.mv) == "d1d2").unwrap();
        assert!(t.nodes[e.child as usize].terminal && e.mean == 0.0);
    }

    /// A leaf shortly before the fifty-move limit is nearly a draw, and a
    /// pawn move, which sets the clock back, is worth its full value.
    #[test]
    fn values_fade_as_the_clock_runs() {
        let ev = Fake { value: |b: &Board| if b.side_to_move() == chesscore::Color::White { 0.8 } else { -0.8 }, logit: |_: &Board, m| if Board::uci(m).starts_with("d2") { 1.0 } else { 0.0 }, lazy: false };
        let fen = "4k3/8/8/8/8/8/3QP3/4K3 w - - 90 90";
        let q = |t: &Tree, m: &str| t.nodes[0].edges.iter().find(|e| Board::uci(e.mv) == m).map(|e| e.mean).unwrap();
        let t = run(fen, cfg(2000), vec![], &ev);
        assert!((q(&t, "e2e4") - q(&t, "d2c1")).abs() < 0.1, "without the switch the clock is not seen");
        let t = run(fen, Config { clock_from: 20.0, ..cfg(2000) }, vec![], &ev);
        assert!(q(&t, "e2e4") > 0.7 && q(&t, "d2c1") < 0.2, "{} {}", q(&t, "e2e4"), q(&t, "d2c1"));
        assert_eq!(t.nodes[0].value, 0.8 * 10.0 / 80.0);
        for (n, c) in t.nodes.iter().zip(&t.cold).filter(|(n, _)| !n.terminal) {
            let want = 0.8 * ((100 - c.board.halfmove_clock()) as f32 / 80.0).min(1.0);
            assert!((n.value.abs() - want).abs() < 1e-6);
        }
        // a game that went on past the limit, switch off
        assert_eq!(run("4k3/8/8/8/8/8/3QP3/4K3 w - - 110 90", cfg(50), vec![], &ev).nodes[0].value, 0.8);
    }

    /// The game has seen a position once: coming back to it is no draw yet.
    #[test]
    fn repetitions_of_the_game_are_counted() {
        let ev = Fake { value: |b: &Board| if b.side_to_move() == chesscore::Color::White { 0.8 } else { -0.8 }, logit: |_: &Board, _| 0.0, lazy: false };
        let fen = "4k3/8/8/8/8/8/3QP3/4K3 w - - 4 40";
        let b = Board::from_fen_plain(fen).unwrap();
        let mv = b.parse_uci("d2d3").unwrap();
        let key = b.play(mv).hash();
        for (on, seen, draw) in [(false, 1, true), (true, 1, false), (true, 2, true)] {
            let t = run(fen, Config { rep_count: on, ..cfg(200) }, vec![key; seen], &ev);
            let e = t.nodes[0].edges.iter().find(|e| e.mv == mv).unwrap();
            assert!(e.visits > 0 && (e.mean == 0.0) == draw && t.nodes[e.child as usize].terminal == draw, "{on} {seen}");
        }
    }

    /// A repetition inside the last search ends in a position that has now
    /// been played once: the node is searched like any other.
    #[test]
    fn a_repetition_mark_ends_with_the_move() {
        for lazy in [false, true] {
            let ev = noise(lazy);
            let mut b = Board::from_fen_plain("4k3/8/8/8/8/8/3Q4/4K3 w - - 4 40").unwrap();
            let c = Config { rep_count: true, ..cfg(20_000) };
            let (_, mut t) = search_reuse(c.clone(), &b, vec![], &ev, None);
            let mut hist = vec![];
            let mut p = par::ParTree::new(&b, 1 << 20);
            let setup = par::Setup { threads: 1, inflight: 1, vloss: 0.0 };
            par::search(&mut p, &c, setup, &hist, &|| noise(lazy));
            let mut reopened = 0;
            for _ in 0..6 {
                for _ in 0..2 {
                    hist.push(b.hash());
                    let e = t.nodes[0].edges.iter().max_by_key(|e| e.visits).unwrap();
                    b = b.play(e.mv);
                    t = Tree::reuse(t, c.clone(), &b).expect("in the tree");
                    assert!(p.advance_to(&b));
                }
                // (a search only adds nodes, so the indices stay)
                let marked: Vec<usize> = (0..t.nodes.len()).filter(|&i| t.nodes[i].repeated).collect();
                let (_, s) = search_reuse(c.clone(), &b, hist.clone(), &ev, Some(t));
                t = s;
                par::search(&mut p, &c, setup, &hist, &|| noise(lazy));
                p.same(&t);
                reopened += marked.iter().filter(|&&i| !t.nodes[i].terminal).count();
                // what comes back on its own path is still a draw
                let mut stack = vec![(0usize, vec![])];
                while let Some((i, path)) = stack.pop() {
                    let n = &t.nodes[i];
                    assert!(n.terminal || !path.contains(&n.key), "a repetition was searched on");
                    let below: Vec<u64> = path.iter().copied().chain([n.key]).collect();
                    stack.extend(n.edges.iter().filter(|e| e.child != NO_CHILD).map(|e| (e.child as usize, below.clone())));
                }
                // no node that was visited again is wrongly a draw, and all counts agree
                check_counts(&t);
                assert!(t.nodes.iter().filter(|n| n.repeated).all(|n| n.terminal));
            }
            assert!(reopened > 0, "the test shows nothing");
        }
    }

    fn check_solver(t: &Tree) -> (usize, usize) {
        let (mut won, mut lost) = (0, 0);
        for (i, n) in t.nodes.iter().enumerate() {
            let child = |e: &Edge| if e.child == NO_CHILD { 0 } else { t.nodes[e.child as usize].proven };
            match n.proven {
                1 => { assert!(n.edges.iter().any(|e| child(e) == -1), "node {i}"); won += 1 }
                -1 if n.terminal => assert_eq!(n.value, -1.0),
                -1 => { assert!(n.edges.iter().all(|e| child(e) == 1), "node {i}: lost only when every move is"); lost += 1 }
                _ => assert!(!n.edges.iter().any(|e| child(e) == -1), "node {i}: a move mates"),
            }
        }
        (won, lost)
    }

    #[test]
    fn solver_plays_wins_and_avoids_losses() {
        let flat = Fake { value: |_: &Board| 0.0, logit: |_: &Board, _| 0.0, lazy: false };
        // mate in one, although the priors and the values prefer another move
        let ev = Fake { value: |b: &Board| if b.side_to_move() == chesscore::Color::Black { -0.99 } else { 0.99 }, logit: |_: &Board, m| if Board::uci(m) == "a1b1" { 3.0 } else { 0.0 }, lazy: false };
        let t = run("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", cfg(4000), vec![], &ev);
        assert_eq!(t.finish().best_move.map(Board::uci).unwrap(), "a1a8");
        assert_eq!(t.nodes[0].proven, 1);
        check_solver(&t);
        // 1.f3 e5 2.g4 loses to Qh4 mate; the priors love g4
        let ev = Fake { value: |_: &Board| 0.0, logit: |_: &Board, m| if Board::uci(m) == "g2g4" { 5.0 } else { 0.0 }, lazy: false };
        let t = run("rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2", cfg(3000), vec![], &ev);
        let e = t.nodes[0].edges.iter().find(|e| Board::uci(e.mv) == "g2g4").unwrap();
        assert_eq!(e.proven, 1, "g4 is a proven win for Black");
        assert_ne!(t.finish().best_move, Some(e.mv));
        assert_eq!(t.nodes[0].proven, 0);
        check_solver(&t);
        // mate in two (two rooks against a bare king): proven wins and proven losses inside
        let t = run("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", cfg(20_000), vec![], &flat);
        let (won, lost) = check_solver(&t);
        assert!(won > 0 && lost > 0, "{won} {lost}");
        assert_eq!(t.nodes[0].proven, 1);
    }

    /// 1.f3 e5 2.g4 looks good for White until Qh4 mate is found. Without
    /// `proven_mean` those good values stay in the value of 1...e5.
    #[test]
    fn a_move_proven_lost_leaves_the_means() {
        let root = Board::from_fen_plain("rnbqkbnr/pppppppp/8/8/8/5P2/PPPPP1PP/RNBQKBNR b KQkq - 0 1").unwrap();
        let e5 = root.parse_uci("e7e5").unwrap();
        let after = root.play(e5);
        let g4 = after.parse_uci("g2g4").unwrap();
        let blunder = after.play(g4);
        // White is 0.9 up in every position after g4, 0 in all others
        let has_g4 = move |b: &Board| b.to_fen().split('/').nth(4).is_some_and(|r| r.starts_with("6P"));
        assert!(has_g4(&blunder) && !has_g4(&after));
        let ev = Fake {
            value: |b: &Board| match (has_g4(b), b.side_to_move()) { (false, _) => 0.0, (_, chesscore::Color::White) => 0.9, _ => -0.9 },
            logit: |_: &Board, m| if ["e7e5", "g2g4"].contains(&Board::uci(m).as_str()) { 9.0 } else { 0.0 },
            lazy: false,
        };
        for (on, wrong) in [(false, true), (true, false)] {
            let t = Tree::new(Config { proven_mean: on, ..cfg(1000) }, &root);
            let t = drive(t, &ev);
            let e = t.nodes[0].edges.iter().find(|e| e.mv == e5).unwrap();
            let n = &t.nodes[e.child as usize];
            let lost = n.edges.iter().find(|e| e.mv == g4).unwrap();
            assert!(lost.proven == 1 && lost.visits >= 2 && n.proven == 0, "{} {}", lost.proven, lost.visits);
            assert_eq!(e.mean < -0.01, wrong, "{on}: Black's value of e5 {} after {} visits, {} of them g4", e.mean, e.visits, lost.visits);
            assert!((n.vsum + e.value_sum).abs() < 1e-3);
            check_solver(&t);
            // the report calls the move lost, whatever its sum stands for
            let c = Config { proven_mean: on, ..cfg(1000) };
            let r = run(&after.to_fen(), c.clone(), vec![], &ev).finish();
            let mut p = par::ParTree::new(&Board::from_fen_plain(&after.to_fen()).unwrap(), 1 << 20);
            let q = par::search(&mut p, &c, par::Setup { threads: 1, inflight: 1, vloss: 0.0 }, &[], &|| Fake { value: ev.value, logit: ev.logit, lazy: false });
            for r in [r, q] {
                let x = r.edges.iter().find(|e| e.mv == g4).unwrap();
                assert!(if on { x.q_value == -1.0 } else { x.q_value > -1.0 }, "{on}: {}", x.q_value);
            }
        }
    }

    /// A lost move takes the mean and the mean square of what remains.
    #[test]
    fn a_lost_move_takes_the_spread_of_the_others() {
        let mut tested = 0;
        // Black must mind his back rank, White the square h4
        for fen in ["6k1/5ppp/8/3Q4/8/8/q4PPP/6K1 b - - 0 1", "rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2"] {
            let mut t = run(fen, Config { proven_mean: true, vspread: 1.0, vref: 0.25, ..cfg(20_000) }, vec![], &noise(true));
            for i in 0..t.nodes.len() {
                let Some(lost) = t.nodes[i].edges.iter().position(|e| e.proven == 1) else { continue };
                if t.nodes[i].proven != 0 {
                    continue;
                }
                t.discount(&[(i, lost)]); // (a path from here: this node's own sums)
                let n = &t.nodes[i];
                let rest: Vec<&Node> = n.edges.iter().filter(|e| e.visits > 0 && e.proven != 1).map(|e| &t.nodes[e.child as usize]).collect();
                let k = 1.0 + rest.iter().map(|c| c.visits as f32).sum::<f32>();
                let mean = (n.value - rest.iter().map(|c| c.vsum).sum::<f32>()) / k;
                let sq = (n.value * n.value + rest.iter().map(|c| c.vsq).sum::<f32>()) / k;
                let e = &n.edges[lost];
                let c = &t.nodes[e.child as usize];
                let v = e.visits as f32;
                assert!((e.mean - mean).abs() < 1e-3 && (c.vsum / v + mean).abs() < 1e-3 && (c.vsq / v - sq).abs() < 1e-3, "{} {mean}, {} {sq}", e.mean, c.vsq / v);
                tested += (sq - mean * mean > 0.01) as u32;
            }
        }
        assert!(tested >= 2, "the test shows nothing: {tested}");
    }

    #[test]
    fn reuse_keeps_the_subtree_after_one_and_two_plies() {
        for lazy in [false, true] {
            let ev = noise(lazy);
            for plies in [1, 2] {
                let old = run(MID, cfg(3000), vec![], &ev);
                let mut at = 0usize;
                for _ in 0..plies {
                    let e = old.nodes[at].edges.iter().max_by_key(|e| e.visits).unwrap();
                    at = e.child as usize;
                }
                let key = old.nodes[at].key;
                let board = old.cold[at].board.clone();
                let mut want: Vec<(Move, u32, f32)> = old.nodes[at].edges.iter().map(|e| (e.mv, e.visits, e.value_sum)).collect();
                let visits = old.nodes[at].visits;
                let t = Tree::reuse(old, cfg(500), &board).expect("in the tree");
                assert_eq!(t.cold[0].board.to_fen(), board.to_fen());
                assert_eq!(t.nodes[0].visits, visits);
                assert_eq!(t.nodes.iter().filter(|n| !n.terminal).count() as u32 + t.nodes.iter().filter(|n| n.terminal).map(|n| n.visits).sum::<u32>(), visits);
                let mut got: Vec<_> = t.nodes[0].edges.iter().map(|e| (e.mv, e.visits, e.value_sum)).collect();
                want.sort_by_key(|x| mv_id(x.0));
                got.sort_by_key(|x| mv_id(x.0));
                assert_eq!(want, got);
                check_counts(&t);
                let t = drive(t, &ev);
                assert_eq!(t.nodes[0].visits, visits + 500);
                check_counts(&t);
            }
        }
        assert!(Tree::reuse(run(MID, cfg(50), vec![], &noise(false)), cfg(50), &Board::from_fen_plain("4k3/8/8/8/8/8/8/4K2R w K - 0 1").unwrap()).is_none());
    }

    #[test]
    fn reuse_of_a_node_with_a_value_but_no_policy() {
        let ev = noise(true);
        let old = run(MID, cfg(400), vec![], &ev);
        let c = old.nodes[0].edges.iter().find(|e| e.visits == 1 && !old.nodes[e.child as usize].terminal).expect("a move tried once").child as usize;
        assert!(old.nodes[c].edges.is_empty());
        let board = old.cold[c].board.clone();
        let t = Tree::reuse(old, cfg(300), &board).unwrap();
        assert_eq!(t.nodes.len(), 1);
        let t = drive(t, &ev);
        check_counts(&t);
        assert_eq!(t.nodes[0].visits, 301);
        assert_eq!(t.nodes[0].edges.len(), board.legal_moves().len());
        // one evaluation earlier than a fresh search, otherwise the same tree
        let mut fresh = Tree::new(cfg(300), &board);
        fresh.set_history(vec![]);
        let fresh = drive(fresh, &ev);
        assert_eq!(t.finish().best_move, fresh.finish().best_move);
        assert_eq!(t.nodes.len(), fresh.nodes.len());
    }

    #[test]
    fn lazy_and_eager_expansion_give_the_same_tree() {
        for fen in [MID, "8/5pk1/6p1/3P4/1p3P2/1P4P1/5K2/8 w - - 0 40"] {
            let (a, b) = (run(fen, cfg(4000), vec![], &noise(false)), run(fen, cfg(4000), vec![], &noise(true)));
            assert_eq!(a.nodes.len(), b.nodes.len());
            let mut unexpanded = 0;
            for (x, y) in a.nodes.iter().zip(&b.nodes) {
                assert_eq!((x.key, x.visits, x.value.to_bits(), x.vsum.to_bits(), x.proven), (y.key, y.visits, y.value.to_bits(), y.vsum.to_bits(), y.proven));
                if y.edges.is_empty() && !y.terminal {
                    assert_eq!(x.edge_visits, 0);
                    unexpanded += 1;
                } else {
                    let l = |n: &Node| n.edges.iter().map(|e| (e.mv, e.visits, e.child)).collect::<Vec<_>>();
                    assert_eq!(l(x), l(y));
                }
            }
            assert!(unexpanded > 100);
        }
    }

    #[test]
    fn a_mate_in_one_is_seen_whatever_its_prior() {
        // without the check the prior 1/400 hides the mate from 4000 simulations
        let ev = Fake { value: |b: &Board| if b.side_to_move() == chesscore::Color::Black { -0.99 } else { 0.99 }, logit: |_: &Board, m| if Board::uci(m) == "a1b1" { 6.0 } else { 0.0 }, lazy: false };
        let fen = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1";
        let t = run(fen, cfg(4000), vec![], &ev);
        assert_eq!(t.nodes[0].proven, 0);
        let t = run(fen, Config { mate1: true, ..cfg(4000) }, vec![], &ev);
        assert_eq!(t.finish().best_move.map(Board::uci).unwrap(), "a1a8");
        assert_eq!(t.nodes[0].proven, 1);
        check_solver(&t);
    }

    /// Graph mode: with values that depend only on the position, one node per
    /// position, no cycle on a path, and the same choices reachable after reuse.
    #[test]
    fn graph_has_one_node_per_position() {
        let ev = noise(true);
        let c = Config { graph: true, ..cfg(20_000) };
        for fen in ["8/5pk1/6p1/3P4/1p3P2/1P4P1/5K2/8 w - - 0 40", MID] {
            let t = run(fen, c.clone(), vec![], &ev);
            let mut keys: Vec<u64> = t.nodes.iter().map(|n| n.key).collect();
            let n = keys.len();
            keys.sort();
            keys.dedup();
            assert_eq!(n, keys.len());
            assert!(t.free_sims > 100);
            check_solver(&t);
            let best = t.nodes[0].edges.iter().max_by_key(|e| e.visits).unwrap();
            let board = t.cold[best.child as usize].board.clone();
            let t = drive(Tree::reuse(t, c.clone(), &board).unwrap(), &ev);
            let mut keys: Vec<u64> = t.nodes.iter().map(|n| n.key).collect();
            let n = keys.len();
            keys.sort();
            keys.dedup();
            assert_eq!(n, keys.len());
        }
    }
}
