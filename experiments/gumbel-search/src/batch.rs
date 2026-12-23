//! Batched leaf collection for one tree: several simulations stand at
//! unevaluated leaves at once, so that an evaluator with a large latency (a
//! GPU) can answer them together. PUCT root only, policies are computed
//! eagerly, graph mode is not supported.
//!
//! An edge on the path of an outstanding simulation counts it as a visit whose
//! value is the edge's mean less `vloss` (0: count the visit only). A
//! simulation that runs into a leaf already waiting is a collision: it gives
//! no evaluation, but its visits stay on the path until the next answer, which
//! pushes later simulations elsewhere.

use std::collections::VecDeque;
use std::time::Instant;

use super::*;

/// Answers batches in the order of submission.
pub trait BatchBackend {
    fn submit(&mut self, reqs: &[(&Board, &[Move])]);
    /// The answers to the oldest batch not yet collected (waits for them).
    fn collect(&mut self) -> Vec<EvalOut>;
}

/// Evaluates on the CPU, at submission.
pub struct CpuBackend<'a> {
    pub eval: &'a dyn Evaluator,
    pub done: VecDeque<Vec<EvalOut>>,
}

impl BatchBackend for CpuBackend<'_> {
    fn submit(&mut self, reqs: &[(&Board, &[Move])]) {
        let out = reqs
            .iter()
            .map(|(b, m)| {
                let mut o = self.eval.evaluate(b, m);
                if o.logits.is_empty() {
                    o.logits = self.eval.policy(b, m);
                }
                o
            })
            .collect();
        self.done.push_back(out);
    }
    fn collect(&mut self) -> Vec<EvalOut> {
        self.done.pop_front().expect("a batch was submitted")
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BatchConfig {
    /// Leaves per batch, and batches outstanding at once.
    pub batch: usize,
    pub depth: usize,
    pub vloss: f32,
    /// Collisions allowed while collecting one batch.
    pub collisions: usize,
    /// No more than 1 + root visits / `ramp` leaves in a batch (0: no limit).
    pub ramp: u32,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct BatchStats {
    pub batches: usize,
    pub leaves: usize,
    pub collisions: usize,
    /// Time in the backend's `collect`, in selecting leaves, and in expansion and backup.
    pub wait_ns: u64,
    pub select_ns: u64,
    pub settle_ns: u64,
}

type Path = Vec<(usize, usize)>;

#[derive(Default)]
struct Batch {
    leaves: Vec<(Path, usize, Vec<Move>)>,
    collided: Vec<Path>,
}

enum Descent {
    Leaf(Path, usize),
    Collision(Path),
    Known,
}

impl Tree {
    fn mark(&mut self, path: &Path, add: bool) {
        for &(n, e) in path {
            let node = &mut self.nodes[n];
            let edge = &mut node.edges[e];
            if add {
                edge.vl += 1;
                node.vl += 1;
            } else {
                edge.vl -= 1;
                node.vl -= 1;
            }
        }
    }

    /// `pick_puct_edge` with outstanding visits. An edge taken for the first
    /// time joins the visited prefix here, with the first-play value as mean.
    fn pick_batched(&mut self, node_idx: usize, vloss: f32) -> usize {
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
        if self.cfg.vspread > 0.0 {
            c *= spread_factor(&self.cfg, node.visits, node.vsum, node.vsq);
        }
        let c = c * ((node.edge_visits + node.vl).max(1) as f32).sqrt();
        let fpu = node.value - self.cfg.fpu * node.seen_prior.sqrt();
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in node.edges[..n].iter().enumerate() {
            let mut score = if e.vl == 0 {
                e.mean + c * e.pu
            } else {
                let all = (e.visits + e.vl) as f32;
                e.mean - vloss * e.vl as f32 / all + c * e.prior / (1.0 + all)
            };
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
        if let Some(e) = node.edges.get_mut(n) {
            if fpu + c * e.prior > best_score {
                e.mean = fpu;
                node.seen += 1;
                node.seen_prior += e.prior;
                best = n;
                node.next_ready = false;
            }
        }
        best
    }

    fn descend(&mut self, vloss: f32) -> Descent {
        let mut path = Path::new();
        let mut at = self.root_idx;
        loop {
            let e = self.pick_batched(at, vloss);
            path.push((at, e));
            self.nodes[at].edges[e].vl += 1;
            self.nodes[at].vl += 1;
            let child = self.nodes[at].edges[e].child;
            if child != NO_CHILD {
                at = child as usize;
                if self.nodes[at].terminal {
                    break;
                }
                if self.nodes[at].edges.is_empty() {
                    return Descent::Collision(path);
                }
                continue;
            }
            let board = self.cold[at].board.play(self.nodes[at].edges[e].mv);
            let key = board.hash();
            let repeated = self.cfg.drawn_by(&self.history, key) || path.iter().any(|&(n, _)| self.nodes[n].key == key);
            let needs_eval = self.begin_node_rep(board, repeated);
            let c = self.nodes.len() - 1;
            self.nodes[at].edges[e].child = c as u32;
            if needs_eval {
                return Descent::Leaf(path, c);
            }
            at = c;
            break;
        }
        let v = self.nodes[at].value;
        self.settle(path, at, v);
        Descent::Known
    }

    /// Turn an outstanding simulation into a real one.
    fn settle(&mut self, path: Path, leaf: usize, value: f32) {
        // `backup` sees `vl > 0` on the path: the edge has joined the prefix already
        let p = path.clone();
        self.backup(path, leaf, value);
        self.mark(&p, false);
        self.next_sim += 1;
    }

    fn collect_batch(&mut self, bc: &BatchConfig, outstanding: usize) -> Batch {
        let mut b = Batch::default();
        let cap = if bc.ramp > 0 { bc.batch.min(1 + (self.nodes[self.root_idx].visits / bc.ramp) as usize) } else { bc.batch };
        let end = self.cfg.simulations as usize;
        let mut known = 0;
        while b.leaves.len() < cap && self.next_sim + outstanding + b.leaves.len() < end && known < 64 {
            match self.descend(bc.vloss) {
                Descent::Leaf(p, c) => {
                    let moves = self.cold[c].board.core().legal_list().to_vec();
                    b.leaves.push((p, c, moves))
                }
                Descent::Collision(p) => {
                    b.collided.push(p);
                    if b.collided.len() > bc.collisions {
                        break;
                    }
                }
                Descent::Known => {
                    known += 1;
                    if self.nodes[self.root_idx].proven != 0 {
                        break;
                    }
                }
            }
        }
        b
    }
}

/// [`search_reuse`] with batches: same budget, early stop and deadline rules.
pub fn search_batched(cfg: Config, bc: BatchConfig, root: &Board, history: Vec<u64>, eval: &mut dyn BatchBackend, prior: Option<Tree>) -> (SearchReport, Tree, BatchStats) {
    assert!(cfg.root_puct && !cfg.graph && cfg.cgrow == 0.0 && cfg.best_mix == 0.0 && !cfg.fpu_mean && !cfg.rep_count && !cfg.proven_mean && cfg.lcb == 0.0, "not supported in batches");
    let mut t = prior.unwrap_or_else(|| Tree::new(cfg, root));
    t.set_history(history);
    let mut st = BatchStats::default();
    if t.nodes[t.root_idx].terminal {
        return (t.finish(), t, st);
    }
    if t.nodes[t.root_idx].edges.is_empty() {
        let idx = t.root_idx;
        t.load_legal(idx);
        eval.submit(&[(&t.cold[idx].board, &t.legal)]);
        let o = eval.collect().pop().expect("the root's answer");
        t.pending = None;
        t.gumbels = vec![0.0; t.legal.len()];
        t.fill_node(idx, o);
    }
    let early = t.cfg.early_stop && std::env::var("MCTS_EARLYSTOP").map(|v| v != "0").unwrap_or(true);
    let mut queue: VecDeque<Batch> = VecDeque::new();
    let mut outstanding = 0usize;
    let mut checked = 0usize;
    let mut stop = false;
    loop {
        while !stop && queue.len() < bc.depth.max(1) && t.next_sim + outstanding < t.cfg.simulations as usize {
            let w = Instant::now();
            let b = t.collect_batch(&bc, outstanding);
            st.select_ns += w.elapsed().as_nanos() as u64;
            if b.leaves.is_empty() {
                // only known results or collisions with batches still out
                for p in &b.collided {
                    t.mark(p, false);
                }
                st.collisions += b.collided.len();
                stop = early && t.nodes[t.root_idx].proven != 0 || t.cfg.deadline.is_some_and(|d| Instant::now() >= d);
                if queue.is_empty() && !stop {
                    continue;
                }
                break;
            }
            let reqs: Vec<(&Board, &[Move])> = b.leaves.iter().map(|(_, c, m)| (&t.cold[*c].board, &m[..])).collect();
            eval.submit(&reqs);
            outstanding += b.leaves.len();
            st.batches += 1;
            st.leaves += b.leaves.len();
            st.collisions += b.collided.len();
            queue.push_back(b);
        }
        let Some(b) = queue.pop_front() else { break };
        let w = Instant::now();
        let outs = eval.collect();
        st.wait_ns += w.elapsed().as_nanos() as u64;
        let w = Instant::now();
        for p in &b.collided {
            t.mark(p, false);
        }
        outstanding -= b.leaves.len();
        for ((path, c, moves), o) in b.leaves.into_iter().zip(outs) {
            t.legal = moves;
            t.fill_node(c, o);
            let v = t.nodes[c].value;
            t.settle(path, c, v);
        }
        st.settle_ns += w.elapsed().as_nanos() as u64;
        if t.cfg.deadline.is_some_and(|d| Instant::now() >= d) {
            stop = true;
        }
        if early && t.next_sim / 64 != checked {
            checked = t.next_sim / 64;
            if t.decided() {
                stop = true;
            }
        }
    }
    t.finished = true;
    (t.finish(), t, st)
}

#[cfg(test)]
mod tests {
    use super::super::tree_rules::{cfg, check_counts, noise, run, MID};
    use super::*;

    fn go(fen: &str, sims: u32, bc: BatchConfig) -> (Tree, BatchStats) {
        go_with(fen, cfg(sims), bc)
    }

    fn go_with(fen: &str, c: Config, bc: BatchConfig) -> (Tree, BatchStats) {
        let ev = noise(false);
        let mut be = CpuBackend { eval: &ev, done: VecDeque::new() };
        let (_, t, s) = search_batched(c, bc, &Board::from_fen_plain(fen).unwrap(), Vec::new(), &mut be, None);
        (t, s)
    }

    const FENS: [&str; 3] = [MID, "8/5pk1/6p1/3P4/1p3P2/1P4P1/5K2/8 w - - 0 40", "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"];

    #[test]
    fn batches_of_one_give_the_sequential_tree() {
        for fen in FENS {
            for (vloss, vspread) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)] {
                let c = Config { vspread, vref: 0.25, ptemp: 1.2, ..cfg(3000) };
                let a = run(fen, c.clone(), Vec::new(), &noise(false));
                let (b, s) = go_with(fen, c, BatchConfig { batch: 1, depth: 1, vloss, collisions: 0, ramp: 0 });
                assert_eq!(s.collisions, 0);
                assert_eq!((a.nodes.len(), a.next_sim), (b.nodes.len(), b.next_sim), "{fen}");
                for (x, y) in a.nodes.iter().zip(&b.nodes) {
                    assert_eq!((x.key, x.visits, x.proven), (y.key, y.visits, y.proven));
                }
            }
        }
    }

    #[test]
    fn nothing_stays_outstanding_and_counts_agree() {
        for fen in FENS {
            for (batch, depth) in [(8, 1), (32, 2), (128, 2), (512, 3)] {
                for vloss in [0.0, 0.3] {
                    let (t, s) = go(fen, 5000, BatchConfig { batch, depth, vloss, collisions: batch, ramp: 0 });
                    assert!(t.nodes.iter().all(|n| n.vl == 0 && n.edges.iter().all(|e| e.vl == 0)));
                    check_counts(&t);
                    assert!(t.nodes[0].proven != 0 || t.nodes[0].edge_visits as usize >= 5000, "{} {s:?}", t.nodes[0].edge_visits);
                }
            }
        }
    }
}
