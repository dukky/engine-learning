//! Policy + W/D/L value net trained for search on Lc0 test80 games
//! (`experiments/t80-bootstrap`; our design, see its PLAN.md and train.py).
//!
//! Inputs: 768 piece-square bits in the side-to-move frame (the side to move
//! is "us"; when Black moves, squares are mirrored vertically, sq ^ 56) plus
//! 4 castling bits (our O-O, our O-O-O, their O-O, their O-O-O).
//! Trunk 772 -> H1 -> H2 (ReLU). Policy logit per move: row of Wp for
//! from*64+to (queen promotion included) or 4096 + pair*3 + {N,R,B}
//! for under-promotions. Value: H2 -> 32 -> 3 (win/draw/loss), value = W - L.

use std::fs;
use std::path::Path;

use chesscore::{Color, Move, PieceType};
use chesscore_nnue::Position as Board;

use crate::mcts::{EvalOut, Evaluator};

pub const N_IN: usize = 772;
pub const N_POL: usize = 4096 + 66;

pub struct McNet {
    pub h1: usize,
    pub h2: usize,
    w1: Vec<f32>, // [772][h1] feature-major
    b1: Vec<f32>,
    w2: Vec<f32>, // [h1][h2]
    b2: Vec<f32>,
    wp: Vec<f32>, // [N_POL][h2] (transposed at load: one row per move)
    bp: Vec<f32>,
    wv1: Vec<f32>, // [h2][32]
    bv1: Vec<f32>,
    wv2: Vec<f32>, // [32][3]
    bv2: Vec<f32>,
    /// Quantised layer 2 (MCTS_QUANT, default on): W2 as i8 with a scale per
    /// output column, layer-1 activations as i16 (clipped at `x_clip`), i32 sums.
    w2q: Vec<i16>, // [h1][h2]
    w2s: Vec<f32>, // per output column: dequantisation scale / x scale
    x_scale: f32,
    quant: bool,
}

/// Dot product with 8 independent partial sums (vectorises; a plain
/// `sum()` is a serial dependency chain).
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

pub struct NetOut {
    pub logits: Vec<f32>,
    pub wdl: [f32; 3],
}

fn up_pair(from_file: i32, to_file: i32) -> usize {
    // 22 (from-file, to-file) pairs ordered by from then to
    let mut k = 0usize;
    for ff in 0..8i32 {
        for tf in [ff - 1, ff, ff + 1] {
            if (0..8).contains(&tf) {
                if ff == from_file && tf == to_file {
                    return k;
                }
                k += 1;
            }
        }
    }
    0
}

/// Policy head row for a move, in the side-to-move frame.
pub fn move_index(mv: Move, black: bool) -> usize {
    let flip = if black { 56 } else { 0 };
    let (f, t) = ((mv.from() ^ flip) as usize, (mv.to() ^ flip) as usize);
    match mv.promotion() {
        Some(PieceType::Knight) => 4096 + up_pair((f % 8) as i32, (t % 8) as i32) * 3,
        Some(PieceType::Rook) => 4096 + up_pair((f % 8) as i32, (t % 8) as i32) * 3 + 1,
        Some(PieceType::Bishop) => 4096 + up_pair((f % 8) as i32, (t % 8) as i32) * 3 + 2,
        _ => f * 64 + t,
    }
}

/// Active input features for a position (side-to-move frame).
pub fn features(board: &Board) -> Vec<usize> {
    let black = board.side_to_move() == Color::Black;
    let flip = if black { 56u8 } else { 0 };
    let mut v: Vec<usize> = board
        .pieces()
        .map(|(sq, color, kind)| {
            let them = (color == Color::Black) != black;
            (them as usize * 6 + chesscore::position::kind_index(kind)) * 64 + (sq ^ flip) as usize
        })
        .collect();
    let c = board.core().board().castling_rights();
    let (us_oo, us_ooo, th_oo, th_ooo) = if black { (4, 8, 1, 2) } else { (1, 2, 4, 8) };
    for (i, bit) in [us_oo, us_ooo, th_oo, th_ooo].iter().enumerate() {
        if c & bit != 0 {
            v.push(768 + i);
        }
    }
    v
}

impl McNet {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<McNet, String> {
        let data = fs::read(path.as_ref()).map_err(|e| format!("{}: {e}", path.as_ref().display()))?;
        if data.len() < 16 || &data[..8] != b"MCNET1\0\0" {
            return Err("not an MCNET1 file".into());
        }
        let h1 = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let h2 = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let mut off = 16;
        let mut take = |n: usize| -> Result<Vec<f32>, String> {
            let end = off + 4 * n;
            if end > data.len() {
                return Err("truncated net".into());
            }
            let v = data[off..end].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            off = end;
            Ok(v)
        };
        let w1 = take(N_IN * h1)?;
        let b1 = take(h1)?;
        let w2 = take(h1 * h2)?;
        let b2 = take(h2)?;
        let wp_in = take(h2 * N_POL)?; // [h2][N_POL]
        let bp = take(N_POL)?;
        let wv1 = take(h2 * 32)?;
        let bv1 = take(32)?;
        let wv2 = take(32 * 3)?;
        let bv2 = take(3)?;
        let mut wp = vec![0f32; N_POL * h2];
        for i in 0..h2 {
            for j in 0..N_POL {
                wp[j * h2 + i] = wp_in[i * N_POL + j];
            }
        }
        // per-column i8 scales for W2
        let mut colmax = vec![0f32; h2];
        for i in 0..h1 {
            for j in 0..h2 {
                colmax[j] = colmax[j].max(w2[i * h2 + j].abs());
            }
        }
        let w2q: Vec<i16> = (0..h1 * h2)
            .map(|k| {
                let m = colmax[k % h2].max(1e-12);
                (w2[k] / m * 2047.0).round().clamp(-2047.0, 2047.0) as i16
            })
            .collect();
        let x_clip = std::env::var("MCTS_XCLIP").ok().and_then(|v| v.parse().ok()).unwrap_or(16.0f32);
        let x_scale = 1023.0 / x_clip; // |x| <= 1023 after the clip; 512 * 1023 * 2047 < 2^31
        let w2s: Vec<f32> = colmax.iter().map(|m| m / 2047.0 / x_scale).collect();
        let quant = std::env::var("MCTS_QUANT").map(|v| v != "0").unwrap_or(false);
        Ok(McNet { h1, h2, w1, b1, w2, b2, wp, bp, wv1, bv1, wv2, bv2, w2q, w2s, x_scale, quant })
    }

    /// Hidden trunk output for a feature list.
    /// Layer-1 activations (after ReLU), for calibrating quantisation.
    pub fn layer1(&self, feats: &[usize]) -> Vec<f32> {
        let mut a = self.b1.clone();
        for &f in feats {
            for (x, w) in a.iter_mut().zip(&self.w1[f * self.h1..(f + 1) * self.h1]) {
                *x += *w;
            }
        }
        a.iter().map(|x| x.max(0.0)).collect()
    }

    pub fn trunk(&self, feats: &[usize]) -> Vec<f32> {
        let mut a = self.b1.clone();
        for &f in feats {
            let row = &self.w1[f * self.h1..(f + 1) * self.h1];
            for (x, w) in a.iter_mut().zip(row) {
                *x += *w;
            }
        }
        if std::env::var("MCTS_L1ONLY").is_ok() {
            return a;
        }
        if self.quant && self.h2 % 32 == 0 {
            // i16 x i16 -> i32 layer 2, 32 outputs per register block.
            let mut act: Vec<(usize, i16)> = Vec::with_capacity(self.h1);
            for (i, &x) in a.iter().enumerate() {
                if x > 0.0 {
                    act.push((i * self.h2, (x * self.x_scale + 0.5).min(1023.0) as i16));
                }
            }
            let mut h = vec![0f32; self.h2];
            for (o, out) in h.chunks_exact_mut(32).enumerate() {
                let mut acc = [0i32; 32];
                let off = o * 32;
                for &(base, x) in &act {
                    let row: &[i16; 32] = self.w2q[base + off..base + off + 32].try_into().unwrap();
                    for k in 0..32 {
                        acc[k] += x as i32 * row[k] as i32;
                    }
                }
                for k in 0..32 {
                    out[k] = (acc[k] as f32 * self.w2s[off + k] + self.b2[off + k]).max(0.0);
                }
            }
            return h;
        }
        // Register-blocked layer 2: active inputs gathered once, then each
        // 32-wide block of outputs accumulates over them in registers.
        let mut act: Vec<(usize, f32)> = Vec::with_capacity(self.h1);
        for (i, &x) in a.iter().enumerate() {
            if x > 0.0 {
                act.push((i * self.h2, x));
            }
        }
        let mut h = self.b2.clone();
        const B: usize = 32;
        if self.h2 % B == 0 && std::env::var("MCTS_L2PLAIN").is_err() {
            for (o, out) in h.chunks_exact_mut(B).enumerate() {
                let mut acc = [0f32; B];
                acc.copy_from_slice(out);
                let off = o * B;
                for &(base, x) in &act {
                    let row: &[f32; B] = self.w2[base + off..base + off + B].try_into().unwrap();
                    for k in 0..B {
                        acc[k] += x * row[k];
                    }
                }
                for k in 0..B {
                    out[k] = acc[k].max(0.0);
                }
            }
            return h;
        }
        for &(base, x) in &act {
            let row = &self.w2[base..base + self.h2];
            for (y, w) in h.iter_mut().zip(row) {
                *y += x * *w;
            }
        }
        for y in h.iter_mut() {
            *y = y.max(0.0);
        }
        h
    }

    pub fn eval(&self, board: &Board, moves: &[Move]) -> NetOut {
        let h = self.trunk(&features(board));
        let black = board.side_to_move() == Color::Black;
        let logits = moves
            .iter()
            .map(|&mv| {
                let j = move_index(mv, black);
                let row = &self.wp[j * self.h2..(j + 1) * self.h2];
                self.bp[j] + dot(row, &h)
            })
            .collect();
        let mut v = self.bv1.clone();
        for (i, &x) in h.iter().enumerate() {
            if x > 0.0 {
                for (y, w) in v.iter_mut().zip(&self.wv1[i * 32..(i + 1) * 32]) {
                    *y += x * *w;
                }
            }
        }
        let mut o = [self.bv2[0], self.bv2[1], self.bv2[2]];
        for (i, &x) in v.iter().enumerate() {
            let x = x.max(0.0);
            for k in 0..3 {
                o[k] += x * self.wv2[i * 3 + k];
            }
        }
        let m = o[0].max(o[1]).max(o[2]);
        let e = [(o[0] - m).exp(), (o[1] - m).exp(), (o[2] - m).exp()];
        let s = e[0] + e[1] + e[2];
        NetOut { logits, wdl: [e[0] / s, e[1] / s, e[2] / s] }
    }
}

/// Evaluator for the search: priors from the net; value from the net, or
/// (ablation) from the NNUE with an optional capture-only search, or a mix.
pub struct McNetEvaluator<'a> {
    pub net: &'a McNet,
    /// 0 = net value; 1 = NNUE (+ quiescence of `qdepth` plies), tanh(cp / nnue_scale); 2 = mean of both.
    pub value_mode: u32,
    pub qdepth: u32,
    pub nnue_scale: f32,
    /// SEE + delta pruning in the quiescence search.
    pub qprune: bool,
    /// 0: NNUE at every quiescence node; 1: NNUE(leaf) + material-only capture gain.
    pub qmode: u32,
    /// Reused NNUE position for leaf evaluation (no per-leaf allocation).
    pub scratch: std::cell::RefCell<Option<Board>>,
}

impl<'a> McNetEvaluator<'a> {
    pub fn new(net: &'a McNet) -> Self {
        McNetEvaluator { net, value_mode: 0, qdepth: 0, nnue_scale: 300.0, qprune: false, qmode: 0, scratch: Default::default() }
    }
}

/// Profiling counters (ns spent in the net and in the NNUE/quiescence value; quiescence nodes).
pub static PROF_NET_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_Q_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Evaluator for McNetEvaluator<'_> {
    fn evaluate(&self, board: &Board, moves: &[Move]) -> EvalOut {
        use std::sync::atomic::Ordering::Relaxed;
        let t0 = std::time::Instant::now();
        let o = self.net.eval(board, moves);
        let t1 = std::time::Instant::now();
        PROF_NET_NS.fetch_add((t1 - t0).as_nanos() as u64, Relaxed);
        let netv = o.wdl[0] - o.wdl[2];
        let value = if self.value_mode == 0 {
            netv
        } else {
            // Tree positions carry no NNUE state (cheap clones); attach a fresh
            // accumulator here, so the cost is one refresh per leaf.
            let cp = if self.qmode == 1 {
                let mut core = board.core().clone();
                let mut bufs: Vec<Vec<Move>> = (0..=self.qdepth).map(|_| Vec::with_capacity(32)).collect();
                let g = crate::policy::material_q(&mut core, 0, 30_000, self.qdepth, &mut bufs);
                if board.has_net() {
                    board.evaluate() + g // materialises the node's accumulator too
                } else {
                    let mut sb = self.scratch.borrow_mut();
                    let nb = sb.get_or_insert_with(|| Board::from_core(board.core().clone()));
                    nb.reset_to(board.core());
                    nb.evaluate() + g
                }
            } else {
            // Tree positions with a net attached evaluate incrementally from the
            // parent's accumulator (cheap); plain ones get a full refresh.
            let mut own;
            let mut sb = self.scratch.borrow_mut();
            let nb: &mut Board = if board.has_net() {
                // materialise the node's own accumulator first, so its children
                // (cloned from it) start from a computed entry, not the root's
                let _ = board.evaluate();
                own = board.clone();
                &mut own
            } else {
                let nb = sb.get_or_insert_with(|| Board::from_core(board.core().clone()));
                nb.reset_to(board.core());
                nb
            };
            if self.qdepth == 0 { nb.evaluate() } else if self.qprune { crate::policy::quiesce_pruned(nb, -30_000, 30_000, self.qdepth) } else { crate::policy::quiesce_fast(nb, -30_000, 30_000, self.qdepth) }
            };
            PROF_Q_NS.fetch_add(t1.elapsed().as_nanos() as u64, Relaxed);
            let nv = (cp as f32 / self.nnue_scale).tanh();
            if self.value_mode == 1 { nv } else { 0.5 * (nv + netv) }
        };
        EvalOut { logits: o.logits, value }
    }
}

impl crate::mcts::BatchEvaluator for McNetEvaluator<'_> {
    fn evaluate_batch(&self, reqs: &[(&Board, &[Move])]) -> Vec<EvalOut> {
        reqs.iter().map(|(b, m)| self.evaluate(b, m)).collect()
    }
}

/// Evaluation cache keyed by the Zobrist key, kept across moves of a game:
/// the subtree of the move played is evaluated again next move, and
/// transpositions inside one tree are evaluated once. Cleared when full.
pub struct CachedEval<'a> {
    pub inner: &'a dyn Evaluator,
    pub cache: &'a std::cell::RefCell<std::collections::HashMap<u64, EvalOut>>,
    pub cap: usize,
}

impl Evaluator for CachedEval<'_> {
    fn evaluate(&self, board: &Board, moves: &[Move]) -> EvalOut {
        let key = board.hash();
        if let Some(e) = self.cache.borrow().get(&key) {
            if e.logits.len() == moves.len() {
                return e.clone();
            }
        }
        let e = self.inner.evaluate(board, moves);
        let mut c = self.cache.borrow_mut();
        if c.len() >= self.cap {
            c.clear();
        }
        c.insert(key, e.clone());
        e
    }
}
