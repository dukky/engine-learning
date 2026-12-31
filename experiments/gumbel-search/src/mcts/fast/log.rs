//! Offline log of this search's own trees (`mcts_uci treelog`, see `TREELOG.md`): what a node looked like when it
//! reached some number of visits, and what a much longer search of its own, from an empty tree, says about it.
//! The search is the one that plays: `simulate` is called as `search` calls it and only looked at afterwards.
//! Files of 4-byte little-endian words, one directory a worker; the columns are in `match/treelog/data.py`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};

use super::*;
use crate::mcnet::{move_index, McNetEvaluator};
use crate::mcts::{EvalOut, Rng};
use chesscore::Color;

/// Visits at which a node is written down, how many such nodes a tree, and the length of their own searches.
pub const LEVELS: [(u32, usize, u32); 3] = [(64, 6, 4096), (256, 4, 16384), (1024, 2, 65536)];
const LEAVES: usize = 6;
const LEAF_SIMS: u32 = 4096;
const TARGETS: usize = 8;
const TARGET_SIMS: u32 = 5000;
/// Visits at which a node may teach the policy.
const TEACH: [u32; 4] = [32, 128, 512, 2048];
/// Nodes with fewer visits are not in the snapshot.
const SNAP_MIN: u32 = 8;

/// The played evaluator, with the values of the two nets kept by position, mixed at weight `w` of the value net.
pub struct Parts<'a> {
    pub inner: McNetEvaluator<'a>,
    /// Weight of the value net in the values of `inner`.
    pub played: f32,
    pub w: f32,
    pub seen: std::cell::RefCell<HashMap<u64, (f32, f32)>>,
}

impl Evaluator for Parts<'_> {
    fn evaluate(&self, board: &Board, moves: &[Move]) -> EvalOut {
        let mut o = self.inner.evaluate(board, moves);
        let x = self.inner.vnet.expect("a value net").wdl(board);
        let a = x[0] - x[2];
        let b = (o.value - self.played * a) / (1.0 - self.played);
        self.seen.borrow_mut().insert(board.hash(), (a, b));
        if self.w != self.played {
            o.value = self.w * a + (1.0 - self.w) * b;
        }
        o
    }
    fn first_capture(&self) -> Option<(Move, i32)> {
        self.inner.first_capture()
    }
    fn lazy(&self) -> bool {
        true
    }
    fn policy(&self, board: &Board, moves: &[Move]) -> Vec<f32> {
        self.inner.policy(board, moves)
    }
}

pub struct Out {
    rec: BufWriter<File>,
    fen: BufWriter<File>,
    snap: BufWriter<File>,
    /// Policy events: head, moves, and the net's last hidden layer (f16) of each node once.
    ev: BufWriter<File>,
    mv: BufWriter<File>,
    hid: BufWriter<File>,
    root: BufWriter<File>,
    rec2: BufWriter<File>,
    n_mv: u32,
    n_hid: u32,
}

impl Out {
    pub fn new(dir: &str) -> Out {
        std::fs::create_dir_all(dir).unwrap();
        let f = |n: &str| BufWriter::with_capacity(1 << 20, File::create(format!("{dir}/{n}")).unwrap());
        Out { rec: f("rec.bin"), fen: f("fen.txt"), snap: f("snap.bin"), ev: f("ev.bin"), mv: f("mv.bin"), hid: f("hid.bin"), root: f("root.bin"), rec2: f("rec2.bin"), n_mv: 0, n_hid: 0 }
    }
    pub fn flush(&mut self) {
        for f in [&mut self.rec, &mut self.fen, &mut self.snap, &mut self.ev, &mut self.mv, &mut self.hid, &mut self.root, &mut self.rec2] {
            f.flush().unwrap();
        }
    }
}

fn put(f: &mut BufWriter<File>, w: &[u32]) {
    w.iter().for_each(|x| f.write_all(&x.to_le_bytes()).unwrap());
}

fn half(x: f32) -> u16 {
    // (activations: 0 or positive, far from the limits; what is under 6e-5 becomes 0)
    let b = x.to_bits();
    let e = (b >> 23) as i32 - 127;
    if x <= 0.0 || e < -14 { 0 } else { (((e.min(15) + 15) as u32) << 10 | (b >> 13 & 0x3ff)) as u16 }
}

fn mix(h: u64, x: u64) -> u64 {
    let mut z = (h ^ x).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Piece (kind and colour) and target square of a move, and its origin.
fn moved(b: &chesscore::Position, mv: Move) -> (u64, u64) {
    let p = b.pieces().find(|p| p.0 == mv.from()).map_or(12, |p| chesscore::position::kind_index(p.2) + 6 * (p.1 == Color::Black) as usize);
    ((p * 64 + mv.to() as usize) as u64, mv.from() as u64)
}

/// Keys of a node, named before the first result: pawns; material; last move (piece, to); last move with its origin and
/// the pawns; last two moves (piece, to). 0: none.
fn keys(b: &chesscore::Position, last: Option<(u64, u64)>, before: Option<(u64, u64)>) -> [u32; 5] {
    let (mut pawns, mut count) = (0u64, [0u64; 12]);
    for (sq, c, k) in b.pieces() {
        let k = chesscore::position::kind_index(k) + 6 * (c == Color::Black) as usize;
        count[k] += 1;
        if k % 6 == 0 {
            pawns ^= mix(k as u64 * 64 + sq as u64, 77);
        }
    }
    let material = count.iter().fold(5, |h, &n| mix(h, n));
    let short = |x: u64| (x as u32).max(1);
    let l = last.map_or(0, |m| short(mix(1, m.0)));
    let lp = last.map_or(0, |m| short(mix(mix(2, m.0 << 6 | m.1), pawns)));
    let ll = last.map_or(0, |m| short(mix(mix(3, m.0), before.map_or(9999, |x| x.0))));
    [short(mix(4, pawns)), short(material), l, lp, ll]
}

/// What the log knows of each node beside the tree.
#[derive(Clone)]
struct Extra {
    parent: u32,
    edge: u32,
    depth: u32,
    created: u32,
    expanded: u32,
    /// `vsum` at the visit counts of `at_visits`, as far as it has come.
    sums: Vec<f32>,
    /// Visits and value sums of its moves at the last power of two.
    before: Vec<(u32, f32)>,
}

/// Visit counts at which sums are kept: eighths of 64, 256 and 1024, then eight, then four a doubling.
fn at_visits() -> Vec<u32> {
    let mut v: Vec<u32> = (1..=8).flat_map(|k| [8 * k, 32 * k, 128 * k]).collect();
    let mut b = 1024;
    while b < 1 << 20 {
        v.extend([b + b / 4, b + b / 2, b + b / 4 * 3, 2 * b]);
        b *= 2;
    }
    v.sort();
    v.dedup();
    v
}

struct Sample {
    board: chesscore::Position,
    history: Vec<u64>,
    words: Vec<u32>,
}

/// One tree, and the searches that judge it.
pub struct Log<'a> {
    pub cfg: Config,
    pub eval: &'a Parts<'a>,
    /// Judges beside the played search: each with its settings and evaluator, for every fourth tree.
    pub others: Vec<(Config, &'a Parts<'a>)>,
    pub sims: u32,
    pub snap: u32,
    pub root_sims: u32,
    pub policy: bool,
    /// Second pass over the same trees: no judging, but what the error correction would do to each mean (`rec2.bin`).
    pub second: bool,
}

/// The error correction as the first pass fitted it on new leaves: factor of each key, and the shrinkage.
const BETA: [f32; 5] = [0.25, 0.31, 0.27, 0.12, 0.31];
const KAPPA: f32 = 1.0;

impl Log<'_> {
    /// A search of its own, from an empty tree: the root's mean without the `skip` first simulations, the same at half
    /// the length, the mean of its favourite move, and whether it is proven. (The first simulations are those of the node judged.)
    fn judge(&self, t: &mut FastTree, cfg: &Config, eval: &dyn Evaluator, s: &Sample, sims: u32, skip: u32) -> [f32; 4] {
        t.prepare(cfg.clone(), &Board::from_core_plain(s.board), &s.history, eval, false);
        t.stale = false;
        let (mut first, mut mid) = ((0u32, 0f64), 0f32);
        // (`vsum` is an f32: kept exactly enough here in f64 by differences)
        let (mut sum, mut last) = (0f64, 0f32);
        for k in 0..sims {
            if k == skip {
                first = (t.s.nodes.at(0).visits, sum);
            }
            if k == sims / 2 {
                mid = ((sum - first.1) / (k - skip).max(1) as f64) as f32;
            }
            t.simulate(eval);
            let n = t.s.nodes.at(0);
            sum += (n.vsum - last) as f64;
            last = n.vsum;
            if n.proven != 0 {
                let p = n.proven as f32;
                return [p, p, p, 1.0];
            }
        }
        let n = *t.s.nodes.at(0);
        let c = t.s.cols(0);
        // SAFETY: visited moves.
        let best = (0..n.seen as usize).max_by_key(|&k| unsafe { t.s.nodes.at((*c.child(k) & INDEX) as usize).visits }).unwrap();
        [((sum - first.1) / (n.visits - first.0) as f64) as f32, mid, unsafe { *c.mean(best) }, 0.0]
    }

    pub fn tree(&self, id: u32, root: &Board, history: &[u64], t: &mut FastTree, j: &mut [FastTree], out: &mut Out) {
        let mut rng = Rng::new(0x1231_0000 + id as u64);
        let marks = at_visits();
        self.eval.seen.borrow_mut().clear();
        self.others.iter().for_each(|o| o.1.seen.borrow_mut().clear());
        t.clear();
        t.prepare(self.cfg.clone(), root, history, self.eval, false);
        t.stale = false;
        if t.s.nodes.at(0).terminal {
            return;
        }
        let new = |parent: u32, edge: u32, depth: u32, created: u32| Extra { parent, edge, depth, created, expanded: 0, sums: Vec::new(), before: Vec::new() };
        let mut x = vec![new(u32::MAX, 0, 0, 0)];
        let mut levels: [(u32, Vec<Sample>); 3] = Default::default();
        let mut leaves: (u32, Vec<u32>) = (0, Vec::new());
        let mut targets: (u32, Vec<u32>) = (0, Vec::new());
        let mut hidden: HashMap<u32, u32> = HashMap::new();
        let mut kept: Vec<Option<[u32; 5]>> = Vec::new();
        // the place of the next candidate in a sample of `k` drawn evenly from all so far
        let mut place = |n: &mut u32, have: usize, k: usize| {
            *n += 1;
            if have < k { return Some(have); }
            let r = (rng.uniform() * *n as f64) as usize;
            (r < k).then_some(r)
        };
        for sim in 1..=self.sims {
            let before = t.s.nodes.len;
            t.simulate(self.eval);
            let path = t.path.clone();
            for (d, &(i, _)) in path.iter().enumerate() {
                if x[i as usize].expanded == 0 && t.s.nodes.at(i as usize).moves != 0 {
                    x[i as usize].expanded = sim;
                    let n = *t.s.nodes.at(i as usize);
                    let own = t.s.priors.buf[n.moves as usize + 4] == i;
                    if own && d > 0 && n.n > 1 && self.policy && sim > self.sims / 10 {
                        if let Some(k) = place(&mut targets.0, targets.1.len(), TARGETS) {
                            if k == targets.1.len() { targets.1.push(i) } else { targets.1[k] = i }
                        }
                    }
                }
            }
            let mut all: Vec<u32> = path.iter().map(|p| p.0).collect();
            if t.s.nodes.len > before {
                let (p, e) = *path.last().unwrap();
                debug_assert_eq!(t.s.nodes.len, before + 1);
                x.push(new(p, e, path.len() as u32, sim));
                if sim > self.snap && !t.s.nodes.at(before).terminal {
                    if let Some(k) = place(&mut leaves.0, leaves.1.len(), LEAVES) {
                        if k == leaves.1.len() { leaves.1.push(before as u32) } else { leaves.1[k] = before as u32 }
                    }
                }
                all.push(before as u32);
            } else {
                let (p, e) = *path.last().unwrap();
                // SAFETY: a visited move.
                all.push(unsafe { *t.s.cols(p as usize).child(e as usize) } & INDEX);
            }
            for (d, &i) in all.iter().enumerate() {
                let n = *t.s.nodes.at(i as usize);
                let e = &mut x[i as usize];
                if e.sums.len() < marks.len() && n.visits == marks[e.sums.len()] {
                    e.sums.push(n.vsum);
                }
                if n.terminal || !n.visits.is_power_of_two() && !TEACH.contains(&n.visits) {
                    continue;
                }
                if d > 0 && sim <= self.snap && n.proven == 0 {
                    if let Some(l) = LEVELS.iter().position(|l| l.0 == n.visits) {
                        let (count, have) = (&mut levels[l].0, levels[l].1.len());
                        if let Some(k) = place(count, have, LEVELS[l].1) {
                            let mut h = history.to_vec();
                            h.extend(t.keys[..d].iter());
                            let mut words = self.record(t, &x, i, LEVELS[l].0, sim);
                            if self.second {
                                words.extend(self.corrected(t, &x, i, &mut kept).map(f32::to_bits));
                            }
                            let s = Sample { board: *t.s.boards.at(i as usize), history: h, words };
                            if k == have { levels[l].1.push(s) } else { levels[l].1[k] = s }
                        }
                    }
                }
                if self.policy && n.moves != 0 && n.n > 1 && TEACH.contains(&n.visits) {
                    self.event(t, &x, i, n.visits, sim, &mut hidden, id, out);
                }
                if n.visits >= 16 {
                    x[i as usize].before = children(t, i as usize);
                }
            }
            if sim == self.snap {
                self.snapshot(t, &x, id, out);
            }
        }
        if self.second {
            let mut rows: Vec<Vec<u32>> = levels.into_iter().flat_map(|l| l.1.into_iter().map(|s| s.words)).collect();
            for k in 0..t.s.nodes.at(0).seen as usize {
                // SAFETY: a visited move.
                let c = unsafe { *t.s.cols(0).child(k) } & INDEX;
                let n = *t.s.nodes.at(c as usize);
                if n.visits >= 16 && n.proven == 0 && !n.terminal {
                    let mut w = self.record(t, &x, c, n.visits, self.sims);
                    w.extend(self.corrected(t, &x, c, &mut kept).map(f32::to_bits));
                    rows.push(w);
                }
            }
            for w in rows {
                put(&mut out.rec2, &[id]);
                put(&mut out.rec2, &w);
            }
            out.flush();
            return;
        }
        // the root's moves
        let root_node = *t.s.nodes.at(0);
        let (mut rows, mut place_of) = (Vec::new(), HashMap::new());
        for k in 0..root_node.seen as usize {
            // SAFETY: a visited move.
            let c = unsafe { *t.s.cols(0).child(k) } & INDEX;
            let n = *t.s.nodes.at(c as usize);
            let e = &x[c as usize];
            let mut w = vec![id, k as u32, c, n.visits, n.vsum.to_bits(), t.s.prior_of(root_node.moves, k).to_bits(), n.proven as i32 as u32, root_node.n as u32, 0, 0];
            w.extend((0..40).map(|m| e.sums.get(m).copied().unwrap_or(f32::NAN).to_bits()));
            place_of.insert(t.s.move_of(root_node.moves, k).bits(), rows.len());
            rows.push(w);
        }
        let boards = |t: &FastTree, i: u32| {
            // keys of the positions above it
            let mut h = Vec::new();
            let mut p = x[i as usize].parent;
            while p != u32::MAX {
                h.push(t.s.nodes.at(p as usize).key);
                p = x[p as usize].parent;
            }
            h.reverse();
            (*t.s.boards.at(i as usize), [history.to_vec(), h].concat())
        };
        // the searches that judge
        let others = id / 2 % 4 == 0;
        let mut samples: Vec<(Sample, u32, u32)> = Vec::new();
        for (l, (_, s)) in levels.into_iter().enumerate() {
            samples.extend(s.into_iter().map(|s| (s, LEVELS[l].2, LEVELS[l].0 - 1)));
        }
        for &i in &leaves.1 {
            let (board, history) = boards(t, i);
            let words = self.record(t, &x, i, 1, x[i as usize].created);
            samples.push((Sample { board, history, words }, LEAF_SIMS, 0));
        }
        for (s, sims, skip) in samples {
            let a = self.judge(&mut j[0], &self.cfg, &self.eval.inner, &s, sims, skip);
            let mut w = vec![id];
            w.extend(&s.words);
            w.extend(a.map(f32::to_bits));
            for (k, (c, e)) in self.others.iter().enumerate() {
                let r = if others && sims <= 16384 { self.judge(&mut j[k + 1], c, *e, &s, sims, skip) } else { [f32::NAN; 4] };
                w.extend([r[0], r[3]].map(f32::to_bits));
            }
            assert_eq!(w.len(), REC, "columns");
            put(&mut out.rec, &w);
            writeln!(out.fen, "{}", s.board.to_fen()).unwrap();
        }
        for &i in &targets.1 {
            let (board, history) = boards(t, i);
            let s = Sample { board, history, words: Vec::new() };
            let r = self.judge(&mut j[0], &self.cfg, &self.eval.inner, &s, TARGET_SIMS, 0);
            let moves = shares(&mut j[0], 0);
            let e = &x[i as usize];
            self.write_event(&board, &moves, [id, 0, i, e.expanded, e.depth, r[3].to_bits(), j[0].s.nodes.at(0).visits], None, out);
        }
        if self.root_sims > 0 && id / 2 % 8 == 1 {
            let s = Sample { board: *root.core(), history: history.to_vec(), words: Vec::new() };
            self.judge(&mut j[0], &self.cfg, &self.eval.inner, &s, self.root_sims, 0);
            let b = *j[0].s.nodes.at(0);
            for k in 0..b.seen as usize {
                if let Some(&r) = place_of.get(&j[0].s.move_of(b.moves, k).bits()) {
                    // SAFETY: a visited move.
                    let c = unsafe { *j[0].s.cols(0).child(k) & INDEX };
                    let n = *j[0].s.nodes.at(c as usize);
                    rows[r][8] = n.visits;
                    rows[r][9] = (n.vsum / n.visits as f32).to_bits();
                }
            }
        }
        rows.iter().for_each(|w| put(&mut out.root, w));
        out.flush();
    }

    /// Everything about node `i` now; its `level` visits. Always from its side to move.
    fn record(&self, t: &mut FastTree, x: &[Extra], i: u32, level: u32, sim: u32) -> Vec<u32> {
        let n = *t.s.nodes.at(i as usize);
        let e = &x[i as usize];
        let b = *t.s.boards.at(i as usize);
        let white = b.side_to_move() == Color::White;
        let near = {
            let mut p = i;
            while x[p as usize].parent != u32::MAX && (p == i || t.s.nodes.at(p as usize).visits < SNAP_MIN || x[p as usize].created > self.snap) {
                p = x[p as usize].parent;
            }
            p
        };
        let parts = self.eval.seen.borrow();
        let (a, r) = parts.get(&n.key).copied().unwrap_or((f32::NAN, f32::NAN));
        let mut w = vec![level, i, e.depth, e.created, sim, n.key as u32, white as u32, near];
        w.extend(self.keys_of(t, x, i));
        w.extend([n.value, a, r].map(f32::to_bits));
        // the value sums at eighths of `level`, and of the squares
        let marks = at_visits();
        for k in 1..=8 {
            let s = marks.iter().position(|&m| m == level * k / 8).and_then(|p| e.sums.get(p)).copied();
            let v = if level == 1 {
                n.vsum
            } else if LEVELS.iter().any(|l| l.0 == level) {
                s.expect("a kept sum")
            } else {
                // a move of the root at the end: between the kept sums
                let at = level as f32 * k as f32 / 8.0;
                let p = e.sums.iter().zip(&marks).position(|(_, &m)| m as f32 >= at).unwrap_or(e.sums.len());
                let (a, sa) = if p == 0 { (0.0, 0.0) } else { (marks[p - 1] as f32, e.sums[p - 1]) };
                let (b, sb) = e.sums.get(p).map_or((n.visits as f32, n.vsum), |&s| (marks[p] as f32, s));
                if b > a { sa + (sb - sa) * (at - a) / (b - a) } else { sa }
            };
            w.push(v.to_bits());
        }
        w.push(n.vsq.to_bits());
        // its five most visited moves: prior, visits, mean, and visits and mean when it had half of the visits
        let now = children(t, i as usize);
        let mut order: Vec<usize> = (0..now.len()).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(now[k].0));
        let prior = |k: usize| t.s.prior_of(n.moves, k);
        for r in 0..5 {
            let row = order.get(r).map_or([0.0; 5], |&k| {
                let was = e.before.get(k).copied().unwrap_or((0, 0.0));
                [prior(k), now[k].0 as f32, now[k].1 / now[k].0 as f32, was.0 as f32, if was.0 > 0 { was.1 / was.0 as f32 } else { 0.0 }]
            });
            w.extend(row.map(f32::to_bits));
        }
        // policy surprise, both ways; prior of the moves visited; highest prior
        let total = now.iter().map(|c| c.0).sum::<u32>().max(1) as f32;
        let (mut kl, mut back, mut mass, mut top) = (0f32, 0f32, 0f32, 0f32);
        for (k, c) in now.iter().enumerate() {
            if n.moves == 0 { break; }
            let (p, s) = (prior(k).max(1e-6), c.0 as f32 / total);
            kl += s * (s / p).ln();
            back += p * (p / s).ln();
            mass += p;
            top = top.max(p);
        }
        w.extend([kl, back, mass, top].map(f32::to_bits));
        // the tree below it: evaluations, the two nets (sum of each, of the difference and its size), depth, finished games
        let (mut c, mut s, mut far, mut ended, mut dep) = (0u32, [0f32; 4], 0u32, 0u32, 0f32);
        let mut todo = vec![(i, 1f32, 0u32)];
        let (mut lost, mut won) = (0u32, 0u32);
        while let Some((m, sign, d)) = todo.pop() {
            let y = *t.s.nodes.at(m as usize);
            if y.terminal {
                ended += y.visits;
            } else if let Some(&(a, b)) = parts.get(&y.key) {
                c += 1;
                s = [s[0] + sign * a, s[1] + sign * b, s[2] + (a - b).abs(), s[3] + (a - b) * (a - b)];
            }
            far = far.max(d);
            dep += d as f32;
            let cols = t.s.cols(m as usize);
            for k in 0..y.seen as usize {
                // SAFETY: a visited move.
                let q = unsafe { *cols.child(k) };
                if m == i {
                    lost += (q & !INDEX == LOST) as u32;
                    won += (q & !INDEX == WON) as u32;
                }
                todo.push((q & INDEX, -sign, d + 1));
            }
        }
        w.push(c);
        w.extend(s.map(f32::to_bits));
        w.extend([far, dep.to_bits(), ended, lost, won]);
        let men: u32 = b.pieces().map(|p| [1, 3, 3, 5, 9, 0][chesscore::position::kind_index(p.2)]).sum();
        w.extend([n.n as u32, n.seen as u32, b.is_in_check() as u32, b.halfmove_clock(), men, n.quick.is_some() as u32]);
        w
    }

    /// What the error correction would add to the mean of node `i` now, if every evaluation below it were corrected from
    /// all other nodes of the tree with 8 visits; and the same with the tables of the keys handed round.
    fn corrected(&self, t: &mut FastTree, x: &[Extra], i: u32, kept: &mut Vec<Option<[u32; 5]>>) -> [f32; 2] {
        kept.resize(t.s.nodes.len, None);
        let mut own = HashMap::new();
        let mut table: [HashMap<u32, (f32, f32)>; 5] = Default::default();
        for j in 0..t.s.nodes.len {
            let n = *t.s.nodes.at(j);
            if n.visits < SNAP_MIN || n.terminal { continue; }
            let k = *kept[j].get_or_insert_with(|| self.keys_of(t, x, j as u32));
            let e = n.value - (n.vsum - n.value) / (n.visits - 1) as f32;
            let sg = if t.s.boards.at(j).side_to_move() == Color::White { 1.0 } else { -1.0 };
            own.insert(j as u32, e);
            for (q, &k) in k.iter().enumerate().filter(|k| *k.1 != 0) {
                let y = table[q].entry(k).or_default();
                *y = (y.0 + 1.0, y.1 + if q < 2 { sg * e } else { e });
            }
        }
        // each key gets the table of the next one, in the order of the numbers
        let round: [HashMap<u32, u32>; 5] = std::array::from_fn(|q| {
            let mut v: Vec<u32> = table[q].keys().copied().collect();
            v.sort();
            (0..v.len()).map(|a| (v[a], v[(a + 1) % v.len()])).collect()
        });
        let (mut sum, mut all) = ([0f64; 2], 0u32);
        let mut todo = vec![(i, 1f32)];
        while let Some((m, sign)) = todo.pop() {
            let y = *t.s.nodes.at(m as usize);
            if y.terminal {
                all += y.visits;
            } else {
                all += 1;
                let k = *kept[m as usize].get_or_insert_with(|| self.keys_of(t, x, m));
                let sg = if t.s.boards.at(m as usize).side_to_move() == Color::White { 1.0 } else { -1.0 };
                for (q, &k) in k.iter().enumerate().filter(|k| *k.1 != 0) {
                    let side = if q < 2 { sg } else { 1.0 };
                    if let Some(&(w, e)) = table[q].get(&k) {
                        let mine = own.get(&m).map_or((0.0, 0.0), |&o| (1.0, side * o));
                        sum[0] -= (sign * side * BETA[q] * (e - mine.1) / (w - mine.0 + KAPPA)) as f64;
                    }
                    if let Some(&(w, e)) = round[q].get(&k).and_then(|k| table[q].get(k)) {
                        sum[1] -= (sign * side * BETA[q] * e / (w + KAPPA)) as f64;
                    }
                }
            }
            let c = t.s.cols(m as usize);
            // SAFETY: visited moves.
            todo.extend((0..y.seen as usize).map(|k| (unsafe { *c.child(k) } & INDEX, -sign)));
        }
        sum.map(|s| (s / all.max(1) as f64) as f32)
    }

    fn keys_of(&self, t: &FastTree, x: &[Extra], i: u32) -> [u32; 5] {
        let step = |c: u32| {
            let e = &x[c as usize];
            (e.parent != u32::MAX).then(|| {
                let p = t.s.nodes.at(e.parent as usize);
                // (a node that went to its capture without the policy has no moves yet)
                let mv = if p.moves != 0 { t.s.move_of(p.moves, e.edge as usize) } else { p.quick.expect("its capture") };
                moved(t.s.boards.at(e.parent as usize), mv)
            })
        };
        let last = step(i);
        let before = last.and_then(|_| step(x[i as usize].parent));
        keys(t.s.boards.at(i as usize), last, before)
    }

    /// All nodes with `SNAP_MIN` visits.
    fn snapshot(&self, t: &mut FastTree, x: &[Extra], id: u32, out: &mut Out) {
        for i in 0..t.s.nodes.len {
            let n = *t.s.nodes.at(i);
            if n.visits < SNAP_MIN || n.terminal {
                continue;
            }
            let e = &x[i];
            let white = t.s.boards.at(i).side_to_move() == Color::White;
            let mut w = vec![id, i as u32, e.parent, e.depth, n.visits, n.key as u32, white as u32, n.proven as i32 as u32];
            w.extend(self.keys_of(t, x, i as u32));
            w.extend([n.value, n.vsum].map(f32::to_bits));
            put(&mut out.snap, &w);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn event(&self, t: &mut FastTree, x: &[Extra], i: u32, visits: u32, sim: u32, hidden: &mut HashMap<u32, u32>, id: u32, out: &mut Out) {
        let moves = shares(t, i as usize);
        let board = *t.s.boards.at(i as usize);
        let h = self.write_event(&board, &moves, [id, visits, i, sim, x[i as usize].depth, 0, visits - 1], hidden.get(&i).copied(), out);
        hidden.insert(i, h);
    }

    /// Head: the seven given, key, moves, place of the moves, place of the hidden layer. A move: row of the policy layer
    /// (from the side to move), logit with the check bonus, share of the visits.
    fn write_event(&self, board: &chesscore::Position, moves: &[(Move, f32)], head: [u32; 7], hid: Option<u32>, out: &mut Out) -> u32 {
        let b = Board::from_core_plain(*board);
        let black = board.side_to_move() == Color::Black;
        let list: Vec<Move> = moves.iter().map(|m| m.0).collect();
        let logits = self.eval.policy(&b, &list);
        let place = hid.unwrap_or_else(|| {
            let h = self.eval.inner.net.hidden(&b);
            h.iter().for_each(|&x| out.hid.write_all(&half(x).to_le_bytes()).unwrap());
            out.n_hid += 1;
            out.n_hid - 1
        });
        let mut w = head.to_vec();
        w.extend([board.hash() as u32, moves.len() as u32, out.n_mv, place]);
        put(&mut out.ev, &w);
        for (k, m) in moves.iter().enumerate() {
            put(&mut out.mv, &[move_index(m.0, black) as u32, logits[k].to_bits(), m.1.to_bits()]);
        }
        out.n_mv += moves.len() as u32;
        place
    }
}

/// Words of a line of `rec.bin`.
const REC: usize = 1 + 8 + 5 + 3 + 9 + 25 + 4 + 5 + 5 + 6 + 4 + 6;

/// Visits and value sums (from the node's side) of the moves of node `i`.
fn children(t: &mut FastTree, i: usize) -> Vec<(u32, f32)> {
    let (c, seen) = (t.s.cols(i), t.s.nodes.at(i).seen as usize);
    (0..seen)
        .map(|k| {
            // SAFETY: a visited move.
            let n = t.s.nodes.at((unsafe { *c.child(k) } & INDEX) as usize);
            (n.visits, 0.0 - n.vsum)
        })
        .collect()
}

/// All moves of node `i` with their share of the visits.
fn shares(t: &mut FastTree, i: usize) -> Vec<(Move, f32)> {
    let c = children(t, i);
    let n = *t.s.nodes.at(i);
    let total = c.iter().map(|c| c.0).sum::<u32>().max(1) as f32;
    (0..n.n as usize).map(|k| (t.s.move_of(n.moves, k), c.get(k).map_or(0.0, |c| c.0 as f32 / total))).collect()
}

/// The root of a tree searched by `search`: visits and values of its moves (for the check that logging changes nothing).
pub fn root_moves(t: &mut FastTree) -> Vec<(u16, u32, u32)> {
    let block = t.s.nodes.at(0).moves;
    children(t, 0).iter().enumerate().map(|(k, c)| (t.s.move_of(block, k).bits(), c.0, c.1.to_bits())).collect()
}
