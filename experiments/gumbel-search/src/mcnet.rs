//! Policy + W/D/L value net trained for search on Lc0 test80 games
//! (`experiments/t80-bootstrap`; our design, see its PLAN.md and train.py).
//!
//! Inputs: 768 piece-square bits in the side-to-move frame (the side to move
//! is "us"; when Black moves, squares are mirrored vertically, sq ^ 56) plus
//! 4 castling bits (our O-O, our O-O-O, their O-O, their O-O-O).
//! Trunk 772 -> H1 -> H2 (ReLU). Policy logit per move: row of Wp for
//! from*64+to (queen promotion included) or 4096 + pair*3 + {N,R,B}
//! for under-promotions. Value: H2 -> 32 -> 3 (win/draw/loss), value = W - L.

use std::cell::RefCell;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use chesscore::{Color, Move, PieceType};
use chesscore_nnue::Position as Board;

use crate::buf::Buf;
use crate::mcts::{EvalOut, Evaluator};
use crate::simd::{self, Codes, Four, Kernel};

pub const N_IN: usize = 772;
pub const N_POL: usize = 4096 + 66;

pub struct McNet {
    /// Threat states per piece-square input: 1 (plain), 6
    /// (`chesscore::threat_states`) or 18 (`threat_states_fine`, no pins).
    /// `768 * states` inputs, then 4 castling bits.
    pub states: usize,
    /// 1: the side to move's view only. 2 (MCNET3): layer 1 also sees the board
    /// as the other side does, with the same weights; layer 2 reads both halves.
    pub sides: usize,
    pub has_policy: bool,
    pub has_value: bool,
    /// MCNET4 (policy nets; `t80-bootstrap/train3.py`): what comes on top of the plain net.
    pub more: More,
    /// Most active inputs the i16 layer 1 is scaled for.
    max_active: usize,
    pub h1: usize,
    pub h2: usize,
    w1: Vec<f32>, // [772][h1] feature-major
    b1: Vec<f32>,
    w2: Vec<f32>, // [sides * h1][h2]
    b2: Vec<f32>,
    wp: Buf<f32>, // [N_POL][h2] (transposed at load: one row per move)
    bp: Vec<f32>,
    wv1: Vec<f32>, // [h2][32]
    bv1: Vec<f32>,
    wv2: Vec<f32>, // [32][3]
    bv2: Vec<f32>,
    /// Quantised trunk (MCTS_QUANT, default on): layer 1 as i16 at scale `s1`
    /// (chosen so that `max_active` inputs cannot overflow), activations as u8
    /// in 0..=127 (x * x_scale, clipped), W2 as i8 with a scale per output.
    /// Hidden units are reordered (`group_units`) and padded to `h1p`; the
    /// order changes no result.
    quant: bool,
    kernel: Kernel,
    /// Key of this net's scratch space in each thread.
    id: u64,
    h1p: usize,
    h2p: usize,
    w1q: Buf<i16>, // [input][h1p]
    b1q: Buf<i16>,
    /// Unit order of the quantised trunk, and activations per f32 unit.
    order: Vec<usize>,
    x_scale: f32,
    /// Content of the file with this net's order of units, if there is one.
    beside: Vec<u8>,
    /// x_scale / s1: layer-1 sums to activations.
    k1: f32,
    /// Sums up to this one give no activation.
    quiet: i16,
    /// [group of 4 units, the other side's after ours][h2p][4], see `simd::layer2`.
    w2q: Buf<i8>,
    w2s: Vec<f32>, // per output: 1 / (weight scale * x_scale)
    b2p: Vec<f32>,
}

/// The parts a MCNET4 file may have.
pub struct More {
    /// Second layers, one for each class of `men_class` (1 or `MEN_CLASSES`).
    pub l2: usize,
    /// Heads: 1, or `MEN_CLASSES` (by men, as `l2`), or 6 (by kind of the piece that moves).
    pub heads: usize,
    /// Rows of `chesscore::relation` that go to the second layer's outputs before their activation (empty: none).
    rel: Vec<f32>, // [ROWS][h2]
    relq: Buf<i16>, // [ROWS][h2p]
    /// `relq` to f32.
    rels: f32,
    /// Which of the four rows of `chesscore::moverow` a move's logit has too (bits), their table, and the same in 8 bits with a step for each column.
    pub moves: usize,
    /// Hidden units that these rows see: the first ones, at most h2.
    pub move_cols: usize,
    wm: Vec<f32>, // [ROWS][move_cols]
    wmq: Buf<i8>,
    wms: Vec<f32>,
    /// The moves' own rows in 16 bits, with a step for each column, for nets with `moves`: both parts together are fewer bytes than the
    /// float rows alone, and waiting for them is most of the head's time.
    wpq: Buf<i16>,
    wps: Vec<f32>,
    /// `MCTS_HEAD`: bits of the head's weights, 32 (float), 16 or 8. Nets without `moves` have 32 unless it is set.
    pub bits: u32,
    /// With 8 bits: the moves' own rows; `wmq` and they then share the steps `wps`.
    w8: Buf<i8>,
    /// A third layer h2 -> h2 (empty: none).
    w3: Vec<f32>, // [h2][h2], input-major
    b3: Vec<f32>,
}

/// Bits of the head of a net with move rows.
const HEAD_BITS: u32 = 8;

type Related = [u32; chesscore::relation::MOST];

pub const MEN_CLASSES: usize = 4;
/// Class of a position by its number of men (kings included): up to 12, 18, 25, or more.
#[inline(always)]
pub fn men_class(men: u32) -> usize {
    (men > 12) as usize + (men > 18) as usize + (men > 25) as usize
}

/// The hidden layer times each column's step, as integers up to `simd::ROWS_H` in `q`; returns what one of them is worth.
#[inline]
fn steps(h: &[f32], step: &[f32], q: &mut [i16; 512]) -> f32 {
    let mut x = [0f32; 512];
    let mut most = [1e-6f32; 16]; // (h is never negative)
    for ((x, h), s) in x.chunks_exact_mut(16).zip(h.chunks_exact(16)).zip(step.chunks_exact(16)) {
        for i in 0..16 {
            x[i] = h[i] * s[i];
            most[i] = if x[i] > most[i] { x[i] } else { most[i] };
        }
    }
    let to = simd::ROWS_H as f32 / most.iter().fold(0f32, |a, &b| a.max(b));
    // SAFETY: 0 <= x * to <= ROWS_H. (The checked conversion is not turned into vector code.)
    q.iter_mut().zip(&x[..h.len()]).for_each(|(q, x)| *q = unsafe { (x * to + 0.5).to_int_unchecked::<i32>() }.min(simd::ROWS_H) as i16);
    1.0 / to
}

/// Largest absolute value of each column over `top`: the columns' steps.
fn column_steps(w: &[f32], n: usize, top: f32) -> Vec<f32> {
    let mut most = vec![1e-6f32; n];
    for row in w.chunks_exact(n) {
        most.iter_mut().zip(row).for_each(|(t, w)| *t = t.max(w.abs()));
    }
    most.iter().map(|t| t / top).collect()
}

/// A table of rows in whole numbers of its columns' steps.
fn in_steps<T: crate::buf::Plain>(w: &[f32], step: &[f32], to: impl Fn(f32) -> T) -> Buf<T> {
    let mut q = Buf::zeroed(w.len());
    for (q, row) in q.chunks_exact_mut(step.len()).zip(w.chunks_exact(step.len())) {
        q.iter_mut().zip(row).zip(step).for_each(|((q, w), s)| *q = to((w / s).round()));
    }
    q
}

impl More {
    fn plain(&self) -> bool {
        self.l2 <= 1 && self.heads <= 1 && self.moves == 0 && self.rel.is_empty() && self.w3.is_empty()
    }

    /// The relations of a position, as many as the trainer's records hold; their rows are on their way from memory afterwards.
    #[inline]
    fn relations(&self, board: &Board, n: usize, rows: &mut Related) -> usize {
        if self.rel.is_empty() {
            return 0;
        }
        let (count, _) = chesscore::relation::relations(board.core().board(), false, rows);
        let count = count.min(126);
        for &r in &rows[..count] {
            simd::prefetch(self.relq.as_ptr().wrapping_add(r as usize * n), n);
        }
        count
    }

    /// The bias of the second layer with these relations.
    #[inline]
    fn related(&self, rows: &[u32], bias: &[f32], out: &mut [f32]) {
        let n = bias.len();
        let mut sum = [0i16; 512];
        let sum = &mut sum[..n];
        for &r in rows {
            for (s, w) in sum.iter_mut().zip(&self.relq[r as usize * n..][..n]) {
                *s = s.wrapping_add(*w);
            }
        }
        for ((o, b), s) in out.iter_mut().zip(bias).zip(sum.iter()) {
            *o = b + *s as f32 * self.rels;
        }
    }

    /// The rows of `moves` that this net has, moved to the front of each four.
    #[inline]
    fn further(&self, board: &Board, maps: Option<&chesscore::Attacks>, moves: &[Move], rows: &mut [[u16; 4]]) {
        match maps {
            Some(m) => chesscore::moverow::move_rows_from(board.core().board(), m, moves, rows),
            None => chesscore::moverow::move_rows(board.core().board(), moves, rows),
        }
        if self.moves != 15 {
            for r in rows.iter_mut() {
                let all = *r;
                (0..4).filter(|k| self.moves >> k & 1 != 0).enumerate().for_each(|(i, k)| r[i] = all[k]);
            }
        }
    }

    /// The third layer, in place.
    #[inline]
    fn third(&self, h: &mut [f32]) {
        let n = self.b3.len();
        let mut o = [0f32; 512];
        let o = &mut o[..n];
        o.copy_from_slice(&self.b3);
        // four active inputs at a time
        let mut on = [0u16; 512];
        let mut k = 0;
        for (i, &x) in h[..n].iter().enumerate() {
            on[k] = i as u16;
            k += (x > 0.0) as usize;
        }
        for four in on[..k].chunks(4) {
            let i: [usize; 4] = std::array::from_fn(|j| four[j.min(four.len() - 1)] as usize);
            let x: [f32; 4] = std::array::from_fn(|j| if j < four.len() { h[i[j]] } else { 0.0 });
            let w: [&[f32]; 4] = std::array::from_fn(|j| &self.w3[i[j] * n..][..n]);
            for (c, o) in o.iter_mut().enumerate() {
                *o += x[0] * w[0][c] + x[1] * w[1][c] + x[2] * w[2][c] + x[3] * w[3][c];
            }
        }
        for (h, o) in h.iter_mut().zip(o.iter()) {
            *h = o.max(0.0);
        }
    }
}

/// Recently evaluated positions kept with their layer-1 sums (per net and
/// thread). Leaves of one search differ by a few moves, so the nearest of
/// them is on average 9 changed rows away, a fresh sum 22 (p1, 22 Dec 2026).
const CACHE: usize = 64;

struct Scratch {
    /// One per side.
    views: Vec<View>,
    /// The active groups of four units, one side after the other: their
    /// numbers, layer-1 sums and activations.
    nnz: Vec<u32>,
    sums: Vec<Four<i16>>,
    x: Vec<Four<u8>>,
    h: Buf<f32>,
}

/// Rows to add to and to subtract from the sums of cache entry `near`.
struct Changed {
    near: usize,
    adds: [u16; 68],
    na: usize,
    subs: [u16; 68],
    ns: usize,
}

/// The recent positions as one side sees them.
struct View {
    codes: Vec<Codes>,
    occ: Vec<u64>,
    castling: [u8; CACHE],
    /// Layer-1 sums of the entries, and one spare row: the next result.
    acc: Buf<i16>,
    /// Row of `acc` of each entry; the last one is the spare.
    row: [usize; CACHE + 1],
    next: usize,
}

impl Scratch {
    fn new(net: &McNet) -> Self {
        Scratch {
            views: (0..net.sides).map(|_| View::new(net)).collect(),
            nnz: vec![0; net.sides * net.h1p / 4 + 32],
            sums: vec![[0; 4]; net.sides * net.h1p / 4 + 32],
            x: vec![[0; 4]; net.sides * net.h1p / 4 + 32],
            h: Buf::zeroed(net.h2p),
        }
    }
}

impl View {
    /// Every entry starts as the empty board: no inputs, sums = bias.
    fn new(net: &McNet) -> Self {
        let mut acc = Buf::zeroed((CACHE + 1) * net.h1p);
        for r in acc.chunks_exact_mut(net.h1p) {
            r.copy_from_slice(&net.b1q);
        }
        View {
            codes: vec![Codes([0; 64]); CACHE],
            occ: vec![0; CACHE],
            castling: [0; CACHE],
            acc,
            row: std::array::from_fn(|i| i),
            next: 0,
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<Vec<(u64, Box<Scratch>)>> = const { RefCell::new(Vec::new()) };
}

/// An order of the hidden units that puts units active together into the same
/// group of four, so that fewer groups are nonzero. `on[u]` = the sample
/// positions in which unit u is active, as bits. Greedy: from the most active
/// unit down, each group takes the three units that widen it least.
fn group_units(on: &[Vec<u64>]) -> Vec<usize> {
    let count = |v: &[u64]| v.iter().map(|x| x.count_ones()).sum::<u32>() as i32;
    let n: Vec<i32> = on.iter().map(|v| count(v)).collect();
    let mut left: Vec<usize> = (0..on.len()).collect();
    left.sort_by_key(|&u| std::cmp::Reverse(n[u]));
    let mut order = Vec::with_capacity(on.len());
    while !left.is_empty() {
        let first = left.remove(0);
        order.push(first);
        let mut any = on[first].clone();
        for _ in 0..3.min(left.len()) {
            let cost = |u: usize| 2 * any.iter().zip(&on[u]).map(|(a, b)| (!a & b).count_ones()).sum::<u32>() as i32 - n[u];
            let (i, _) = left.iter().enumerate().map(|(i, &u)| (i, cost(u))).min_by_key(|&(_, c)| c).unwrap();
            let u = left.remove(i);
            order.push(u);
            any.iter_mut().zip(&on[u]).for_each(|(a, b)| *a |= b);
        }
    }
    order
}

/// The order found for a net by a long search on positions of whole games
/// (`experiments/t80-bootstrap/regroup`): fewer active groups than `group_units` gives.
/// A file: a print of layer 2 (`print_of`), then the units as u16.
static ORDERS: [&[u8]; 4] = [include_bytes!("../orders/rows-full-2048.order"), include_bytes!("../orders/policy-2048-long.order"), include_bytes!("../orders/policy-2048-xl.order"), include_bytes!("../orders/rows-full-1024.order")];

/// A net's order may also lie beside it, as `NET.order`; one that belongs to other weights is an error (`load`).
fn known_order(w2: &[f32], h1: usize, beside: &[u8]) -> Option<Vec<usize>> {
    let print = print_of(w2).to_le_bytes();
    let f = ORDERS.iter().chain(std::iter::once(&beside)).find(|f| f.len() > 8 && f[..8] == print && f.len() == 8 + 2 * h1)?;
    let order: Vec<usize> = f[8..].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as usize).collect();
    let mut seen = vec![false; h1];
    order.iter().all(|&u| u < h1 && !std::mem::replace(&mut seen[u], true)).then_some(order)
}

/// FNV-1a over the weights' bits.
pub fn print_of(w: &[f32]) -> u64 {
    w.iter().fold(0xcbf29ce484222325, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3))
}

/// Positions for `group_units`: random games from a few openings and
/// middlegames (search leaves are full of such random moves).
pub fn sample_positions(n: usize) -> Vec<Board> {
    const FROM: [&str; 6] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10",
        "2r2rk1/1bqnbppp/pp1ppn2/8/2PNP3/1PN1BP2/P2Q2PP/2RR1BK1 w - - 0 15",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    ];
    let mut s = 0x9E3779B97F4A7C15u64;
    let mut out = Vec::with_capacity(n);
    let mut game = 0;
    while out.len() < n {
        let mut p = Board::from_fen_plain(FROM[game % FROM.len()]).expect("sample position");
        game += 1;
        for _ in 0..8 {
            let moves = p.legal_moves();
            if moves.is_empty() {
                break;
            }
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            p = p.play(moves[(s % moves.len() as u64) as usize]);
            out.push(p.clone());
        }
    }
    out.truncate(n);
    out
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

/// Active inputs with the threat state of each piece, 6 or 18 `states`.
pub fn threat_features(board: &Board, states: usize) -> Vec<usize> {
    let core = board.core().board();
    let st = if states == 18 { chesscore::threat_states_fine(core).map(|s| s % 18) } else { chesscore::threat_states(core) };
    let flip = if board.side_to_move() == Color::Black { 56 } else { 0 };
    let mut v = features(board);
    for f in v.iter_mut() {
        *f += if *f < 768 { 768 * st[(*f % 64) ^ flip] as usize } else { (states - 1) * 768 };
    }
    v
}

/// The same inputs seen by the other side: ranks mirrored, ours and theirs swapped.
fn other_side(feats: &[usize], states: usize) -> Vec<usize> {
    let first = 768 * states;
    feats.iter().map(|&f| if f < first { f / 768 * 768 + ((f % 768 + 384) % 768 ^ 56) } else { first + ((f - first) ^ 2) }).collect()
}

/// The occupied squares as the side to move sees them.
fn side_occupied(board: &Board) -> u64 {
    let occ = board.core().board().occ_all();
    if board.side_to_move() == Color::Black { occ.swap_bytes() } else { occ }
}

/// `other_side` for codes and castling bits.
fn other_codes(c: &Codes, occ: u64, castling: u8) -> (Codes, u64, u8) {
    let mut o = Codes([0; 64]);
    let mut left = occ;
    while left != 0 {
        let sq = left.trailing_zeros() as usize;
        left &= left - 1;
        let v = c.0[sq] - 1;
        o.0[sq ^ 56] = if v % 12 < 6 { v + 7 } else { v - 5 };
    }
    (o, occ.swap_bytes(), castling >> 2 | (castling & 3) << 2)
}

impl McNet {
    pub fn n_inputs(&self) -> usize {
        768 * self.states + 4
    }

    /// The float weights in file order (policy rows transposed), for the GPU: trunk, then the heads present.
    pub fn float_weights(&self) -> Vec<*const f32> {
        assert!(self.more.plain(), "MCNET4 nets are for the CPU: the GPU library has no move rows (rows-full-1024 is such a net; policy-2048-xl works)");
        let mut v = vec![self.w1.as_ptr(), self.b1.as_ptr(), self.w2.as_ptr(), self.b2.as_ptr()];
        if self.has_policy {
            v.extend([self.wp.as_ptr(), self.bp.as_ptr()]);
        }
        if self.has_value {
            v.extend([self.wv1.as_ptr(), self.bv1.as_ptr(), self.wv2.as_ptr(), self.bv2.as_ptr()]);
        }
        v
    }

    /// Active input rows of a position, in no particular order.
    pub fn inputs(&self, board: &Board) -> Vec<usize> {
        if self.states > 1 { threat_features(board, self.states) } else { features(board) }
    }

    /// The position as codes for the quantised trunk: 1 + input / 64 on each
    /// occupied square of the side-to-move frame, and the castling inputs as
    /// four bits.
    fn codes(&self, board: &Board, maps: Option<&chesscore::Attacks>) -> (Codes, u8) {
        let b = board.core().board();
        let black = board.side_to_move() == Color::Black;
        let mut c = Codes([0; 64]);
        if self.states == 18 {
            match maps {
                Some(m) => chesscore::piece_codes_from(b, m, &mut c.0),
                None => chesscore::piece_codes_fine(b, &mut c.0),
            }
        } else {
            chesscore::piece_codes(b, self.states == 6, &mut c.0);
        }
        let r = b.castling_rights();
        (c, if black { r >> 2 | (r & 3) << 2 } else { r })
    }

    /// Run `f` on the trunk output of `board`.
    #[inline]
    fn with_trunk<T>(&self, board: &Board, f: impl FnOnce(&[f32]) -> T) -> T {
        self.with_trunk_from(board, None, f)
    }

    /// `with_trunk`, with the attack maps if they are at hand.
    fn with_trunk_from<T>(&self, board: &Board, maps: Option<&chesscore::Attacks>, f: impl FnOnce(&[f32]) -> T) -> T {
        if !self.quant && !self.more.plain() {
            return f(&self.trunk_more(board));
        }
        if !self.quant {
            return f(&self.trunk_float(&self.inputs(board)));
        }
        let (codes, castling) = self.codes(board, maps);
        let occ = side_occupied(board);
        if (occ.count_ones() + castling.count_ones()) as usize > self.max_active {
            assert!(self.more.plain(), "more men than the net is made for");
            // the i16 layer-1 sums could overflow
            return f(&self.trunk_float1(&self.inputs(board)));
        }
        let mut rel: Related = [0; chesscore::relation::MOST];
        let nrel = self.more.relations(board, self.h2p, &mut rel); // (before the trunk: the rows come in while it is worked out)
        SCRATCH.with_borrow_mut(|all| {
            let i = all.iter().position(|(id, _)| *id == self.id).unwrap_or_else(|| {
                all.push((self.id, Box::new(Scratch::new(self))));
                all.len() - 1
            });
            let s = &mut *all[i].1;
            let changed = self.changed(&s.views[0], &codes, occ, castling);
            let mut c = self.sums_cached(&mut s.views[0], &changed, &codes, occ, castling, &mut s.nnz, &mut s.sums);
            if self.sides == 2 {
                let (codes, occ, castling) = other_codes(&codes, occ, castling);
                let changed = self.changed(&s.views[1], &codes, occ, castling);
                let more = self.sums_cached(&mut s.views[1], &changed, &codes, occ, castling, &mut s.nnz[c..], &mut s.sums[c..]);
                s.nnz[c..c + more].iter_mut().for_each(|g| *g += self.h1p as u32 / 4);
                c += more;
            }
            let all = c.next_multiple_of(16);
            simd::activate(self.kernel, &s.sums[..all], self.k1, &mut s.x[..all]);
            if self.more.plain() {
                simd::layer2(self.kernel, &s.x[..c], &s.nnz[..c], &self.w2q, &self.w2s, &self.b2p, &mut s.h);
                return f(&s.h[..self.h2]);
            }
            let (m, class) = (self.h2p, if self.more.l2 > 1 { men_class(occ.count_ones()) } else { 0 });
            let size = self.h1p * m;
            let (w, scale, bias) = (&self.w2q[class * size..][..size], &self.w2s[class * m..][..m], &self.b2p[class * m..][..m]);
            if self.more.rel.is_empty() {
                simd::layer2(self.kernel, &s.x[..c], &s.nnz[..c], w, scale, bias, &mut s.h);
            } else {
                let mut b = [0f32; 512];
                self.more.related(&rel[..nrel], bias, &mut b[..m]);
                simd::layer2(self.kernel, &s.x[..c], &s.nnz[..c], w, scale, &b[..m], &mut s.h);
            }
            if !self.more.w3.is_empty() {
                self.more.third(&mut s.h[..self.h2]);
            }
            f(&s.h[..self.h2])
        })
    }

    /// The trunk of a MCNET4 net in f32, in plain code: what the trainer computes.
    pub fn trunk_more(&self, board: &Board) -> Vec<f32> {
        let class = if self.more.l2 > 1 { men_class(board.core().board().occ_all().count_ones()) } else { 0 };
        let (h1, h2) = (self.h1, self.h2);
        let mut h = self.b2[class * h2..][..h2].to_vec();
        for (x, row) in self.layer1(&self.inputs(board)).iter().zip(self.w2[class * h1 * h2..].chunks_exact(h2)) {
            h.iter_mut().zip(row).for_each(|(h, w)| *h += x * w);
        }
        if !self.more.rel.is_empty() {
            let mut rows = [0u32; chesscore::relation::MOST];
            let (n, _) = chesscore::relation::relations(board.core().board(), false, &mut rows);
            for &r in &rows[..n.min(126)] {
                h.iter_mut().zip(&self.more.rel[r as usize * h2..][..h2]).for_each(|(h, w)| *h += w);
            }
        }
        h.iter_mut().for_each(|x| *x = x.max(0.0));
        if !self.more.w3.is_empty() {
            let mut o = self.more.b3.clone();
            for (x, row) in h.iter().zip(self.more.w3.chunks_exact(h2)) {
                o.iter_mut().zip(row).for_each(|(o, w)| *o += x * w);
            }
            h = o.iter().map(|x| x.max(0.0)).collect();
        }
        h
    }

    /// Trunk with layer 1 in f32 and the quantised layer 2: for more active
    /// inputs than the i16 sums allow (old nets with over 32 inputs).
    fn trunk_float1(&self, feats: &[usize]) -> Vec<f32> {
        let a = self.layer1_sides(feats);
        let mut x = vec![0u8; self.sides * self.h1p];
        for (x, a) in x.chunks_exact_mut(self.h1p).zip(a.chunks_exact(self.h1)) {
            for (q, &u) in x.iter_mut().zip(&self.order) {
                *q = (a[u] * self.x_scale + 0.5).clamp(0.0, 127.0) as u8;
            }
        }
        let (nnz, x): (Vec<u32>, Vec<Four<u8>>) = x.chunks_exact(4).enumerate().filter(|(_, x)| *x != [0; 4]).map(|(g, x)| (g as u32, [x[0], x[1], x[2], x[3]])).unzip();
        let mut h = vec![0f32; self.h2p];
        simd::layer2(self.kernel, &x, &nnz, &self.w2q, &self.w2s, &self.b2p, &mut h);
        h.truncate(self.h2);
        h
    }

    /// The rows between a position and the nearest cached one.
    fn changed(&self, s: &View, codes: &Codes, occ: u64, castling: u8) -> Changed {
        let (near, mut diff) = simd::nearest(self.kernel, codes, occ, &s.codes, &s.occ);
        let (mut adds, mut subs) = ([0u16; 68], [0u16; 68]);
        let (mut na, mut ns) = (0, 0);
        let old = &s.codes[near];
        while diff != 0 {
            let sq = diff.trailing_zeros() as usize;
            diff &= diff - 1;
            // an empty square (code 0) writes a value that is not counted
            adds[na] = (codes.0[sq] as u16).wrapping_sub(1).wrapping_mul(64).wrapping_add(sq as u16);
            na += (codes.0[sq] != 0) as usize;
            subs[ns] = (old.0[sq] as u16).wrapping_sub(1).wrapping_mul(64).wrapping_add(sq as u16);
            ns += (old.0[sq] != 0) as usize;
        }
        let first = 768 * self.states as u16;
        let was = s.castling[near];
        for i in 0..4 {
            if (castling & !was) >> i & 1 != 0 {
                adds[na] = first + i;
                na += 1;
            }
            if (was & !castling) >> i & 1 != 0 {
                subs[ns] = first + i;
                ns += 1;
            }
        }
        Changed { near, adds, na, subs, ns }
    }

    /// Quantised layer 1 from the nearest cached position; the result replaces
    /// the oldest entry. The active groups in `nnz`, their sums in `sums`; returns
    /// how many.
    fn sums_cached(&self, s: &mut View, changed: &Changed, codes: &Codes, occ: u64, castling: u8, nnz: &mut [u32], sums: &mut [Four<i16>]) -> usize {
        let Changed { near, adds, na, subs, ns } = changed;
        let (near, na, ns) = (*near, *na, *ns);
        let n = self.h1p;
        let (from, to) = (s.row[near], s.row[CACHE]);
        debug_assert!(from != to);
        let (lo, hi) = s.acc.split_at_mut(from.max(to) * n);
        let (src, dst) = if from < to { (&lo[from * n..][..n], &mut hi[..n]) } else { (&hi[..n], &mut lo[to * n..][..n]) };
        let c = simd::update(self.kernel, dst, src, &self.w1q, &adds[..na], &subs[..ns], self.quiet, nnz, sums);
        let e = s.next;
        s.next = (e + 1) % CACHE;
        s.row.swap(e, CACHE);
        (s.codes[e], s.occ[e], s.castling[e]) = (*codes, occ, castling);
        c
    }

    /// First output of the trunk (timing).
    pub fn trunk_first(&self, board: &Board) -> f32 {
        self.with_trunk(board, |h| h[0])
    }

    /// Policy logits only (`moves` order).
    pub fn policy(&self, board: &Board, moves: &[Move]) -> Vec<f32> {
        // the rows of the head are loading while the trunk is worked out
        if self.more.moves != 0 || self.quant && self.more.bits != 32 {
            assert!(moves.len() <= 256);
            let own = self.move_rows(board, moves);
            let own = &own[..moves.len()];
            let (n, parts) = (self.more.move_cols, self.more.moves.count_ones() as usize);
            for &r in own {
                let at = r as usize * self.h2;
                if self.more.bits == 8 { simd::prefetch(self.more.w8.as_ptr().wrapping_add(at), if self.h2 == 256 { 256 } else { self.h2 }) } else { simd::prefetch(self.more.wpq.as_ptr().wrapping_add(at), self.h2) }
            }
            // the trunk and the further rows read the same maps
            let maps = (self.states == 18).then(|| chesscore::Attacks::of(board.core().board()));
            let mut rows = [std::mem::MaybeUninit::<[u16; 4]>::uninit(); 256];
            let used = if parts > 0 { moves.len() } else { 0 };
            rows[..used].iter_mut().for_each(|r| _ = r.write([0; 4]));
            // SAFETY: the first `used` were just written.
            let rows = unsafe { std::slice::from_raw_parts_mut(rows.as_mut_ptr() as *mut [u16; 4], used) };
            if parts > 0 {
                self.more.further(board, maps.as_ref(), moves, rows);
                for r in rows.iter() {
                    for r in &r[..parts] {
                        simd::prefetch(self.more.wmq.as_ptr().wrapping_add(*r as usize * n), if n == 64 { 64 } else { n });
                    }
                }
            }
            return self.with_trunk_from(board, maps.as_ref(), |h| {
                let mut o = vec![0.0; moves.len()];
                let mut q = [0i16; 512];
                if !self.quant || self.more.bits == 32 {
                    for (i, (o, &r)) in o.iter_mut().zip(own).enumerate() {
                        *o = self.bp[r as usize] + dot(h, &self.wp[r as usize * self.h2..][..self.h2]);
                        if parts > 0 {
                            *o += rows[i][..parts].iter().map(|&r| dot(&h[..n], &self.more.wm[r as usize * n..][..n])).sum::<f32>();
                        }
                    }
                } else if self.more.bits == 8 {
                    let scale = steps(h, &self.more.wps, &mut q);
                    simd::head8(self.kernel, &q[..self.h2], &self.more.w8, &self.bp, own, &self.more.wmq, n, rows, parts, scale, &mut o);
                } else {
                    let scale = steps(h, &self.more.wps, &mut q);
                    simd::head16(self.kernel, &q[..self.h2], &self.more.wpq, &self.bp, own, scale, &mut o);
                    if parts > 0 {
                        let scale = steps(&h[..n], &self.more.wms, &mut q);
                        simd::rows8(self.kernel, &q[..n], &self.more.wmq, rows, parts, scale, &mut o);
                    }
                }
                o
            });
        }
        for &r in self.move_rows(board, &moves[..moves.len().min(256)]).iter().take(moves.len()) {
            simd::prefetch(self.wp.as_ptr().wrapping_add(r as usize * self.h2), self.h2);
        }
        self.with_trunk(board, |h| self.policy_head(h, board, moves))
    }

    /// Win, draw and loss probabilities.
    pub fn wdl(&self, board: &Board) -> [f32; 3] {
        self.with_trunk(board, |h| self.value_head(h))
    }

    /// Value only: W - L.
    pub fn value(&self, board: &Board) -> f32 {
        let w = self.wdl(board);
        w[0] - w[2]
    }

    fn policy_head(&self, h: &[f32], board: &Board, moves: &[Move]) -> Vec<f32> {
        let mut o = vec![0.0; moves.len()];
        assert!(self.more.heads <= 1 && self.more.moves == 0 || self.h2 % 8 == 0 && moves.len() <= 256);
        if self.h2 % 8 == 0 && moves.len() <= 256 {
            simd::head(self.kernel, h, &self.wp, &self.bp, &self.move_rows(board, moves)[..moves.len()], &mut o);
        } else {
            let black = board.side_to_move() == Color::Black;
            for (o, &mv) in o.iter_mut().zip(moves) {
                let j = move_index(mv, black);
                *o = self.bp[j] + dot(&self.wp[j * self.h2..(j + 1) * self.h2], h);
            }
        }
        o
    }

    fn move_rows(&self, board: &Board, moves: &[Move]) -> [u16; 256] {
        let black = board.side_to_move() == Color::Black;
        let mut rows = [0; 256];
        // from * 64 + to, and for the few under-promotions `move_index`
        let flip = if black { 56 * 65 } else { 0 };
        let mut special = 0u16;
        for (r, &mv) in rows.iter_mut().zip(moves) {
            let b = mv.bits();
            *r = ((b & 63) << 6 | b >> 6 & 63) ^ flip;
            // kinds 1 to 3 are knight, bishop and rook promotions
            special |= ((b >> 12 & 7).wrapping_sub(1) < 3) as u16;
        }
        if special != 0 {
            for (r, &mv) in rows.iter_mut().zip(moves) {
                *r = move_index(mv, black) as u16;
            }
        }
        if self.more.heads == MEN_CLASSES {
            let first = (men_class(board.core().board().occ_all().count_ones()) * N_POL) as u16;
            rows[..moves.len()].iter_mut().for_each(|r| *r += first);
        } else if self.more.heads == 6 {
            let b = board.core().board();
            // (the moves of a piece follow each other)
            let (mut from, mut first) = (64, 0);
            for (r, &mv) in rows.iter_mut().zip(moves) {
                if mv.from() != from {
                    (from, first) = (mv.from(), (b.kind_on(mv.from()) * N_POL) as u16);
                }
                *r += first;
            }
        }
        rows
    }


    pub fn load<P: AsRef<Path>>(path: P) -> Result<McNet, String> {
        let data = fs::read(path.as_ref()).map_err(|e| format!("{}: {e}", path.as_ref().display()))?;
        let word = |i: usize| u32::from_le_bytes(data[8 + 4 * i..12 + 4 * i].try_into().unwrap()) as usize;
        // MCNET1: plain inputs, both heads. MCNET2 (train2.py): input kind, heads, H1, H2.
        // MCNET3: the same header, two sides (value nets only).
        let (states, heads, h1, h2, mut off) = match data.get(..24).map(|h| &h[..8]) {
            Some(b"MCNET1\0\0") => (1, 3, word(0), word(1), 16),
            Some(b"MCNET2\0\0" | b"MCNET3\0\0") => {
                let states = *[1, 6, 18].get(word(0)).ok_or(format!("input kind {} is not supported by this engine", word(0)))?;
                (states, word(1), word(2), word(3), 24)
            }
            // MCNET4: six more words, `More`
            Some(b"MCNET4\0\0") if data.len() > 48 => {
                let states = *[1, 6, 18].get(word(0)).ok_or(format!("input kind {} is not supported by this engine", word(0)))?;
                (states, word(1), word(2), word(3), 48)
            }
            _ => return Err("not an MCNET file".into()),
        };
        let sides = if data[5] == b'3' { 2 } else { 1 };
        if sides == 2 && heads != 2 {
            return Err("a two-sided net must have a value head and no policy head".into());
        }
        let (l2s, heads_n, has_rel, has_third, has_moves, move_cols) = if data[5] == b'4' { (word(4), word(5), word(6), word(7), word(8), word(9)) } else { (1, 1, 0, 0, 0, 0) };
        if data[5] == b'4' && (heads != 1 || ![1, MEN_CLASSES].contains(&l2s) || ![1, MEN_CLASSES, 6].contains(&heads_n) || has_rel > 1 || has_third > 1 || has_moves > 15 || move_cols > h2 || move_cols % 16 != 0 || (has_moves != 0) != (move_cols != 0) || h2 % 16 != 0 || h2 > if has_moves != 0 { 256 } else { 512 }) {
            return Err("an MCNET4 file this engine does not know".into());
        }
        let n_in = 768 * states + 4;
        let max_active = if off == 16 { 32 } else { 36 };
        let (has_policy, has_value) = (heads & 1 != 0, heads & 2 != 0);
        let npol = if has_policy { N_POL * heads_n } else { 0 };
        let nv = has_value as usize;
        let mut take = |n: usize| -> Result<Vec<f32>, String> {
            let end = off + 4 * n;
            if end > data.len() {
                return Err("truncated net".into());
            }
            let v = data[off..end].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            off = end;
            Ok(v)
        };
        let w1 = take(n_in * h1)?;
        let b1 = take(h1)?;
        let w2 = take(l2s * sides * h1 * h2)?;
        let b2 = take(l2s * h2)?;
        let rel = take(has_rel * chesscore::relation::ROWS * h2)?;
        let w3 = take(has_third * h2 * h2)?;
        let b3 = take(has_third * h2)?;
        let wp_in = take(h2 * npol)?; // [h2][N_POL]
        let bp = take(npol)?;
        let wm = take(chesscore::moverow::ROWS * move_cols)?;
        let wv1 = take(nv * h2 * 32)?;
        let bv1 = take(nv * 32)?;
        let wv2 = take(nv * 32 * 3)?;
        let bv2 = take(nv * 3)?;
        if off != data.len() {
            return Err(format!("net file has {} bytes, its header asks for {off}", data.len()));
        }
        let mut wp = Buf::<f32>::zeroed(npol * h2);
        for i in 0..h2 {
            for j in 0..npol {
                wp[j * h2 + i] = wp_in[i * npol + j];
            }
        }
        // Activations above the clip are cut. Nets with 18 states have larger ones: with policy-18 the
        // int8 and the float net agree on the best move in 90% of 2,043 game positions at 2.5, in 94% at 4;
        // higher values gain nothing.
        let clip = if states == 18 { 4.0 } else { 2.0 };
        let x_clip = std::env::var("MCTS_XCLIP").ok().and_then(|v| v.parse().ok()).unwrap_or(clip);
        let mut net = McNet {
            states, sides, has_policy, has_value, more: More { l2: l2s, heads: heads_n, rel, relq: Buf::zeroed(0), rels: 0.0, w3, b3, moves: has_moves, move_cols, wm, wmq: Buf::zeroed(0), wms: Vec::new(), wpq: Buf::zeroed(0), wps: Vec::new(), bits: std::env::var("MCTS_HEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(if has_moves != 0 { HEAD_BITS } else { 32 }), w8: Buf::zeroed(0) }, max_active, h1, h2, w1, b1, w2, b2, wp, bp, wv1, bv1, wv2, bv2,
            quant: std::env::var("MCTS_QUANT").map(|v| v != "0").unwrap_or(true),
            kernel: simd::detect(),
            id: 0,
            h1p: h1.div_ceil(64) * 64,
            h2p: h2.div_ceil(16) * 16,
            w1q: Buf::zeroed(0),
            b1q: Buf::zeroed(0),
            order: Vec::new(),
            beside: Vec::new(),
            x_scale: 0.0,
            k1: 0.0,
            quiet: 0,
            w2q: Buf::zeroed(0),
            w2s: Vec::new(),
            b2p: Vec::new(),
        };
        net.beside = fs::read(format!("{}.order", path.as_ref().display())).unwrap_or_default();
        // An order changes no result, only the speed: without one the engine is slower and nobody would know. So a wrong one is refused, a missing one is
        // told, and with MCTS_NEEDORDER=1 (matches) it is refused too.
        let known = !net.quant || net.h1p != net.h1 || known_order(&net.w2, h1, &net.beside).is_some();
        if !net.beside.is_empty() && !known {
            return Err(format!("{}.order does not belong to this net", path.as_ref().display()));
        }
        if !known && has_policy {
            if std::env::var("MCTS_NEEDORDER").is_ok_and(|v| v != "0") {
                return Err(format!("{}: no order of units is known for this net (MCTS_NEEDORDER)", path.as_ref().display()));
            }
            eprintln!("{}: no order of units is known for this net: slower than it could be", path.as_ref().display());
        }
        net.quantise(127.0 / x_clip);
        Ok(net)
    }

    /// `group_units` on random positions, for a net without a known order.
    fn sampled_order(&self, x_scale: f32) -> Vec<usize> {
        let h1 = self.h1;
        let samples = sample_positions(if self.quant { 512 } else { 0 });
        let views: Vec<Vec<usize>> = samples
            .iter()
            .flat_map(|p| {
                let f = self.inputs(p);
                let them = (self.sides == 2).then(|| other_side(&f, self.states));
                std::iter::once(f).chain(them)
            })
            .collect();
        let mut on = vec![vec![0u64; views.len().div_ceil(64)]; h1];
        for (i, f) in views.iter().enumerate() {
            for (u, x) in self.layer1(f).iter().enumerate() {
                on[u][i / 64] |= ((*x * x_scale >= 0.5) as u64) << (i % 64);
            }
        }
        group_units(&on)
    }

    /// Build the quantised trunk from the float weights.
    fn quantise(&mut self, x_scale: f32) {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        self.id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let (h1, h2, n, m) = (self.h1, self.h2, self.h1p, self.h2p);
        let order = if self.quant { known_order(&self.w2, h1, &self.beside) } else { None }.unwrap_or_else(|| self.sampled_order(x_scale));
        let top = |v: &[f32]| v.iter().fold(0f32, |m, &x| m.max(x.abs()));
        let s1 = (32000.0 / (top(&self.b1) + self.max_active as f32 * top(&self.w1)).max(1e-6)).min(1024.0);
        self.k1 = x_scale / s1;
        self.quiet = simd::quiet(self.k1);
        self.w1q = Buf::zeroed(self.w1.len() / h1 * n);
        self.b1q = Buf::zeroed(n);
        for (to, &u) in order.iter().enumerate() {
            self.b1q[to] = (self.b1[u] * s1).round() as i16;
        }
        for (row, src) in self.w1q.chunks_exact_mut(n).zip(self.w1.chunks_exact(h1)) {
            for (to, &u) in order.iter().enumerate() {
                row[to] = (src[u] * s1).round() as i16;
            }
        }
        let classes = self.more.l2.max(1); // (more than one: one side only)
        self.w2q = Buf::zeroed(classes * self.sides * n * m);
        self.w2s = vec![0.0; classes * m];
        self.b2p = vec![0.0; classes * m];
        for c in 0..classes {
            let w2 = &self.w2[c * self.sides * h1 * h2..];
            self.b2p[c * m..][..h2].copy_from_slice(&self.b2[c * h2..][..h2]);
            for j in 0..h2 {
                let top = (0..self.sides * h1).map(|i| w2[i * h2 + j].abs()).fold(1e-12f32, f32::max);
                for side in 0..self.sides {
                    for (to, &u) in order.iter().enumerate() {
                        let to = side * n + to;
                        self.w2q[c * n * m + (to / 4 * m + j) * 4 + to % 4] = (w2[(side * h1 + u) * h2 + j] / top * 127.0).round().clamp(-127.0, 127.0) as i8;
                    }
                }
                self.w2s[c * m + j] = top / 127.0 / x_scale;
            }
        }
        let n = self.more.move_cols;
        let bits = if self.quant && self.has_policy { self.more.bits } else { 32 };
        if bits == 16 {
            if n > 0 {
                self.more.wms = column_steps(&self.more.wm, n, 127.0);
                self.more.wmq = in_steps(&self.more.wm, &self.more.wms, |x| x as i8);
            }
            self.more.wps = column_steps(&self.wp, h2, simd::HEAD_W as f32);
            self.more.wpq = in_steps(&self.wp, &self.more.wps, |x| x as i16);
        } else if bits == 8 {
            self.more.wps = column_steps(&self.wp, h2, 127.0);
            if n > 0 {
                let m = column_steps(&self.more.wm, n, 127.0);
                self.more.wps.iter_mut().zip(&m).for_each(|(s, m)| *s = s.max(*m));
                self.more.wmq = in_steps(&self.more.wm, &self.more.wps[..n], |x| x as i8);
            }
            self.more.w8 = in_steps(&self.wp, &self.more.wps, |x| x as i8);
        }
        if !self.more.rel.is_empty() {
            // 126 rows of the largest weight must fit; a finer step than 1/4096 has no use
            let step = (32000.0 / 126.0 / top(&self.more.rel).max(1e-6)).min(4096.0);
            self.more.rels = 1.0 / step;
            self.more.relq = Buf::zeroed(self.more.rel.len());
            self.more.relq.iter_mut().zip(&self.more.rel).for_each(|(q, w)| *q = (w * step).round() as i16);
        }
        self.order = order;
        self.x_scale = x_scale;
    }

    /// The units (numbered as in the file) that the quantised second layer sees as active, a bit each: what `regroup` reads.
    pub fn active_units(&self, board: &Board) -> Vec<u8> {
        let mut o = vec![0u8; self.h1 / 8];
        for (u, x) in self.layer1(&self.inputs(board)).iter().enumerate() {
            o[u / 8] |= ((x * self.x_scale >= 0.5) as u8) << (u % 8);
        }
        o
    }

    /// Lets go of the float weights that the quantised net does not read (`price`, with many nets in memory).
    pub fn lighten(&mut self) {
        assert!(self.quant);
        (self.w1, self.w2, self.more.wm) = (Vec::new(), Vec::new(), Vec::new());
        if self.more.bits != 32 {
            self.wp = Buf::zeroed(0);
        }
    }

    /// Use kernel `k` from now on (tests).
    pub fn set_kernel(&mut self, k: Kernel) {
        self.kernel = k;
    }

    /// `trunk` with the quantised weights, in plain code and from scratch:
    /// what the kernels and the cache must reproduce exactly.
    pub fn trunk_reference(&self, feats: &[usize]) -> Vec<f32> {
        let n = self.h1p;
        let both = [feats.to_vec(), other_side(feats, self.states)];
        let x: Vec<i32> = (0..self.sides * n)
            .map(|i| {
                let (feats, i) = (&both[i / n], i % n);
                let a = feats.iter().fold(self.b1q[i], |a, &f| a.wrapping_add(self.w1q[f * n + i]));
                (a as f32 * self.k1 + 0.5).clamp(0.0, 127.0) as i32
            })
            .collect();
        (0..self.h2)
            .map(|j| {
                let s: i32 = (0..self.sides * n).map(|i| x[i] * self.w2q[(i / 4 * self.h2p + j) * 4 + i % 4] as i32).sum();
                (s as f32 * self.w2s[j] + self.b2[j]).max(0.0)
            })
            .collect()
    }

    /// Switch the quantised layer 2 on or off (parity tests).
    pub fn is_quantised(&self) -> bool {
        self.quant
    }

    pub fn set_quant(&mut self, on: bool) {
        self.quant = on;
    }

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

    /// Layer-1 activations of every side, ours first.
    fn layer1_sides(&self, feats: &[usize]) -> Vec<f32> {
        let mut a = self.layer1(feats);
        if self.sides == 2 {
            a.extend(self.layer1(&other_side(feats, self.states)));
        }
        a
    }

    /// Trunk in f32, one or two sides.
    fn trunk_float(&self, feats: &[usize]) -> Vec<f32> {
        if self.sides == 1 {
            return self.trunk(feats);
        }
        let mut h = self.b2.clone();
        for (x, row) in self.layer1_sides(feats).iter().zip(self.w2.chunks_exact(self.h2)).filter(|(x, _)| **x > 0.0) {
            for (y, w) in h.iter_mut().zip(row) {
                *y += x * *w;
            }
        }
        h.iter().map(|y| y.max(0.0)).collect()
    }

    /// Hidden trunk output for a feature list, in f32 (one side).
    pub fn trunk(&self, feats: &[usize]) -> Vec<f32> {
        let mut a = self.b1.clone();
        for &f in feats {
            let row = &self.w1[f * self.h1..(f + 1) * self.h1];
            for (x, w) in a.iter_mut().zip(row) {
                *x += *w;
            }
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
        if self.more.moves != 0 {
            return NetOut { logits: self.policy(board, moves), wdl: [0.0, 1.0, 0.0] };
        }
        self.with_trunk(board, |h| NetOut {
            logits: if self.has_policy { self.policy_head(h, board, moves) } else { vec![0.0; moves.len()] },
            wdl: if self.has_value { self.value_head(h) } else { [0.0, 1.0, 0.0] },
        })
    }

    fn value_head(&self, h: &[f32]) -> [f32; 3] {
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
        [e[0] / s, e[1] / s, e[2] / s]
    }
}

fn no_draws(v: f32) -> [f32; 3] {
    [(1.0 + v) / 2.0, 0.0, (1.0 - v) / 2.0]
}

/// A value net for the leaves: a file of `t80-bootstrap/train2.py`, or of
/// Rustduck's trainer (`own_net`, without the MCNET mark).
pub enum ValueNet {
    Mc(McNet),
    Own(own_net::OwnNet),
    Own512(own_net_512::OwnNet),
    /// Experiment (question 34): `search:NODES:SCALE:BINARY`, a UCI engine's search score of the leaf.
    Search(std::sync::Mutex<UciValue>),
}

/// The score of a short search by a UCI engine (Rustduck), as tanh(cp / scale) for the side to move.
/// Its memory (1 MB hash, move histories) is kept from leaf to leaf: clearing it takes longer than the search.
pub struct UciValue {
    child: std::process::Child,
    out: std::io::BufReader<std::process::ChildStdout>,
    nodes: u32,
    scale: f32,
}

impl UciValue {
    fn start(spec: &str) -> Result<UciValue, String> {
        let mut w = spec.splitn(3, ':');
        let (Some(nodes), Some(scale), Some(bin)) = (w.next(), w.next(), w.next()) else { return Err(format!("{spec}: want NODES:SCALE:BINARY")) };
        let mut child = std::process::Command::new(bin)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("{bin}: {e}"))?;
        let out = std::io::BufReader::new(child.stdout.take().unwrap());
        let mut v = UciValue { child, out, nodes: nodes.parse().map_err(|_| "nodes")?, scale: scale.parse().map_err(|_| "scale")? };
        v.send("uci\nsetoption name Hash value 1\nisready\n");
        v.until("readyok");
        Ok(v)
    }

    fn send(&mut self, s: &str) {
        std::io::Write::write_all(self.child.stdin.as_mut().unwrap(), s.as_bytes()).expect("the value engine is gone");
    }

    /// Reads up to the line that starts with `end`; the last exact score before it, in centipawns.
    fn until(&mut self, end: &str) -> Option<f32> {
        let (mut line, mut cp) = (String::new(), None);
        loop {
            line.clear();
            assert!(std::io::BufRead::read_line(&mut self.out, &mut line).expect("the value engine is gone") > 0, "the value engine stopped");
            if line.starts_with(end) {
                return cp;
            }
            let mut w = line.split_whitespace().skip_while(|&x| x != "score").skip(1);
            if let (Some(kind), Some(x), false) = (w.next(), w.next().and_then(|x| x.parse::<f32>().ok()), line.contains("bound")) {
                cp = Some(if kind == "mate" { 1e5f32.copysign(if x > 0.0 { 1.0 } else { -1.0 }) } else { x });
            }
        }
    }

    fn value(&mut self, fen: &str) -> f32 {
        // a first iteration of more than NODES nodes ends without a score: ask for more then
        let mut nodes = self.nodes;
        let cp = loop {
            // NODES 1: the smallest complete search, depth 1 (about 43 nodes)
            let go = if self.nodes == 1 { "depth 1".to_string() } else { format!("nodes {nodes}") };
            self.send(&format!("position fen {fen}\ngo {go}\n"));
            if let Some(cp) = self.until("bestmove") {
                break cp;
            }
            assert!(nodes < 100_000_000, "no score for {fen}");
            nodes *= 4;
        };
        (cp / self.scale).tanh().clamp(-0.999, 0.999)
    }
}

impl Drop for UciValue {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl ValueNet {
    pub fn load(path: &str) -> Result<ValueNet, String> {
        if let Some(spec) = path.strip_prefix("search:") {
            return UciValue::start(spec).map(|v| ValueNet::Search(std::sync::Mutex::new(v)));
        }
        let mut head = Vec::new();
        let f = fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        std::io::Read::read_to_end(&mut std::io::Read::take(f, 5), &mut head).map_err(|e| format!("{path}: {e}"))?;
        if head == b"MCNET" {
            let net = McNet::load(path)?;
            if !net.has_value {
                return Err(format!("{path}: no value head"));
            }
            Ok(ValueNet::Mc(net))
        } else {
            let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
            match own_net_512::OwnNet::from_bytes(&bytes) {
                Ok(n) => Ok(ValueNet::Own512(n)),
                Err(_) => own_net::OwnNet::from_bytes(&bytes).map(ValueNet::Own).map_err(|e| format!("{path}: {e}")),
            }
        }
    }

    /// Win, draw and loss probabilities (the own net knows only W - L: no draws).
    pub fn wdl(&self, board: &Board) -> [f32; 3] {
        match self {
            ValueNet::Mc(n) => n.wdl(board),
            ValueNet::Own(n) => no_draws(n.value(board.core())),
            ValueNet::Own512(n) => no_draws(n.value(board.core())),
            ValueNet::Search(v) => no_draws(v.lock().unwrap().value(&board.to_fen())),
        }
    }
}

/// Evaluator for the search: priors from the net; value from the net, or
/// (ablation) from the NNUE with an optional capture-only search, or a mix.
pub struct McNetEvaluator<'a> {
    /// `MCTS_LATENET`: the small policy net of `MCTS_LATE`.
    pub late: Option<&'a McNet>,
    /// `MCTS_NET2` (measurement only): the policy is the mean of the logits of `net` and of this one.
    pub second: Option<&'a McNet>,
    /// `MCTS_PSHADOW` (timing only): evaluated wherever the policy net is and thrown away, as `shadow` is for values.
    pub shadow_policy: Option<&'a McNet>,
    pub net: &'a McNet,
    /// Separate value net: `net` is then the policy net and runs only when a
    /// node is visited again (lazy expansion); this one runs at every leaf.
    pub vnet: Option<&'a ValueNet>,
    /// Evaluated wherever `vnet` is and thrown away: the cost of a net in the tree of another (timing).
    pub shadow: Option<&'a ValueNet>,
    /// 0 = net value; 1 = NNUE (+ quiescence of `qdepth` plies), tanh(cp / nnue_scale); 2 = mean of both.
    pub value_mode: u32,
    pub qdepth: u32,
    pub nnue_scale: f32,
    /// SEE + delta pruning in the quiescence search.
    pub qprune: bool,
    /// 0: NNUE at every quiescence node; 1: NNUE(leaf) + material-only capture gain.
    pub qmode: u32,
    /// The net judges the position after the best capture line (`resolve`)
    /// instead of the leaf; the NNUE part stays leaf + gain.
    pub vresolve: bool,
    /// The NNUE too judges the position after the best capture line, in place
    /// of leaf + gain (`qmode` 1 only).
    pub nresolve: bool,
    pub kept: Kept,
    /// For `first_capture`.
    pub capture: std::cell::Cell<Option<(Move, i32)>>,
}

const ENDS: usize = 1 << 13;
type Ends = Box<[std::cell::Cell<(u64, i32)>]>;

/// What an evaluator keeps of the NNUE. An evaluator is made for every search, and gets what the last
/// one of its thread left: it depends on nothing but the NNUE, and there is one.
pub struct Kept {
    /// Reused NNUE position for leaf evaluation (no per-leaf allocation).
    scratch: RefCell<Option<Board>>,
    /// The NNUE's value of recent positions, by their keys.
    ends: Ends,
}

thread_local! {
    static LEFT: std::cell::Cell<Option<(Option<Board>, Ends)>> = const { std::cell::Cell::new(None) };
}

impl Default for Kept {
    fn default() -> Self {
        let (scratch, ends) = LEFT.take().unwrap_or_else(|| (None, vec![std::cell::Cell::new((0, 0)); ENDS].into()));
        Kept { scratch: scratch.into(), ends }
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        // (when the thread ends its storage is gone)
        let _ = LEFT.try_with(|l| l.set(Some((self.scratch.take(), std::mem::take(&mut self.ends)))));
    }
}

impl<'a> McNetEvaluator<'a> {
    pub fn new(net: &'a McNet) -> Self {
        McNetEvaluator { late: None, second: None, shadow_policy: None, net, vnet: None, shadow: None, value_mode: 0, qdepth: 0, nnue_scale: 300.0, qprune: false, qmode: 0, vresolve: false, nresolve: false, kept: Default::default(), capture: Default::default() }
    }
}

/// The parts of `evaluate` for a value net, for an evaluator that gets the nets' outputs elsewhere.
impl McNetEvaluator<'_> {
    /// Appends the check bonus of each move.
    pub fn check_bonuses(&self, board: &Board, moves: &[Move], out: &mut Vec<f32>) {
        let at = out.len();
        out.resize(at + moves.len(), 0.0);
        add_check_bonus(&mut out[at..], board, moves);
    }
}

/// `mcts_uci price`: what a search costs with each of several policy nets on one and the same tree. The net named here works at every policy call
/// in place of the played one, and the search goes by the logits that were kept when `fill` was on: so no second net is in the caches.
pub struct Price {
    pub net: *const McNet,
    pub fill: bool,
    /// `mcts_uci units`: what `net` has active at every `.1`th policy call (`.0` counts them).
    pub units: Option<(u32, u32, Vec<u8>)>,
    pub played: std::collections::HashMap<u64, Vec<f32>, std::hash::BuildHasherDefault<KeyHash>>,
}
thread_local! {
    pub static PRICING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub static PRICE: RefCell<Option<Price>> = const { RefCell::new(None) };
}

/// Profiling counters (ns spent in the net and in the NNUE/quiescence value; quiescence nodes).
pub static PROF_NET_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_P_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_Q_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The time, if MCTS_PROF asks for the counters above (reading the clock
/// three times per leaf costs about 2% of a search).
fn prof_now() -> Option<std::time::Instant> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ON.get_or_init(|| std::env::var("MCTS_PROF").is_ok()).then(std::time::Instant::now)
}

/// The result of a finished game for the side to move: -1 mated, 0 stalemate
/// or too little material to win, `None` if the game goes on.
fn exact_value(end: &chesscore::Position) -> Option<f32> {
    if end.insufficient_material() {
        return Some(0.0);
    }
    (!end.has_legal_move()).then(|| if end.is_in_check() { -1.0 } else { 0.0 })
}

/// The end of a leaf's best capture line.
struct LineEnd {
    /// `None`: no capture gains anything, the leaf itself counts.
    pos: Option<chesscore::Position>,
    gain: i32,
    /// The other side is to move at the end.
    odd: bool,
    first: Option<Move>,
    /// Result for the side to move at the end, if the game is over there.
    exact: Option<f32>,
}

impl LineEnd {
    fn new(leaf: &chesscore::Position, depth: u32) -> LineEnd {
        let (gain, line) = crate::policy::material_moves(leaf, depth);
        let moves = line.iter().map_while(|m| *m);
        let odd = moves.clone().count() % 2 == 1;
        let pos = line[0].is_some().then(|| moves.fold(*leaf, |p, mv| p.play(mv)));
        LineEnd { gain, odd, first: line[0], exact: pos.as_ref().and_then(exact_value), pos }
    }
}

/// The position after the best capture line of a leaf, whether the other side is to move there, and the result if the game is over there.
pub fn resolved(leaf: &chesscore::Position, depth: u32) -> (chesscore::Position, bool, Option<f32>) {
    let e = LineEnd::new(leaf, depth);
    (e.pos.unwrap_or(*leaf), e.odd, e.exact)
}

impl McNetEvaluator<'_> {
    /// The policy's logits before the check bonus.
    #[inline]
    pub fn raw_policy(&self, board: &Board, moves: &[Move]) -> Vec<f32> {
        if PRICING.get() {
            return PRICE.with_borrow_mut(|p| {
                let p = p.as_mut().expect("a net to price");
                // SAFETY: `price` in mcts_uci keeps its nets until the last search is over.
                let l = unsafe { &*p.net }.policy(board, moves);
                if let Some((n, every, bits)) = &mut p.units {
                    *n += 1;
                    if *n % *every == 0 {
                        // SAFETY: as above.
                        bits.extend(unsafe { &*p.net }.active_units(board));
                    }
                }
                let key = board.core().hash();
                if p.fill {
                    p.played.insert(key, l.clone());
                    return l;
                }
                std::hint::black_box(l);
                p.played.get(&key).expect("the same tree").clone()
            });
        }
        if let Some(n) = self.shadow_policy {
            std::hint::black_box(n.policy(board, moves));
        }
        let mut l = self.net.policy(board, moves);
        if let Some(n) = self.second {
            l.iter_mut().zip(n.policy(board, moves)).for_each(|(a, b)| *a = 0.5 * (*a + b));
        }
        l
    }

    /// W/D/L of the value net, or of the one net there is.
    #[inline]
    fn leaf_wdl(&self, board: &Board) -> [f32; 3] {
        if let Some(s) = self.shadow {
            std::hint::black_box(s.wdl(board));
        }
        self.vnet.map_or_else(|| self.net.wdl(board), |v| v.wdl(board))
    }

    /// W/D/L of the value net at the end of the line, for the side to move at
    /// the leaf. `None`: the leaf itself counts.
    fn net_at_end(&self, end: &LineEnd) -> Option<[f32; 3]> {
        let pos = end.pos?;
        let mut w = match end.exact {
            Some(v) => [(v == 1.0) as u8 as f32, (v == 0.0) as u8 as f32, (v == -1.0) as u8 as f32],
            None => self.leaf_wdl(&Board::from_core_plain(pos)),
        };
        if end.odd {
            w.swap(0, 2);
        }
        Some(w)
    }

    /// The NNUE's centipawns for the side to move at `pos`.
    fn nnue_cp(&self, pos: &chesscore::Position) -> i32 {
        // The line of a leaf and that of the child it leads to end in the same position.
        let key = pos.hash();
        let slot = &self.kept.ends[key as usize % ENDS];
        if slot.get().0 == key {
            return slot.get().1;
        }
        let v = self.kept.scratch.borrow_mut().get_or_insert_with(|| Board::from_core(*pos)).evaluate_as(pos);
        slot.set((key, v));
        v
    }

    /// The same with the NNUE: its value in -1..1 at the end of the line.
    fn nnue_at_end(&self, leaf: &chesscore::Position, end: &LineEnd) -> f32 {
        let v = end.exact.unwrap_or_else(|| (self.nnue_cp(end.pos.as_ref().unwrap_or(leaf)) as f32 / self.nnue_scale).tanh());
        if end.odd { -v } else { v }
    }
}

impl Evaluator for McNetEvaluator<'_> {
    fn evaluate(&self, board: &Board, moves: &[Move]) -> EvalOut {
        use std::sync::atomic::Ordering::Relaxed;
        let t0 = prof_now();
        let vresolve = self.vresolve && self.value_mode != 1;
        let nresolve = self.nresolve && self.value_mode != 0 && self.qmode == 1;
        let end = (vresolve || nresolve).then(|| LineEnd::new(board.core(), self.qdepth));
        self.capture.set(end.as_ref().and_then(|e| e.first.map(|m| (m, e.gain))));
        let at_end = end.as_ref().filter(|_| vresolve).and_then(|e| self.net_at_end(e));
        let o = match (self.vnet, at_end) {
            // the NNUE alone gives the value: the value net has nothing to say
            (Some(_), _) if self.value_mode == 1 && !dumping() => NetOut { logits: Vec::new(), wdl: [0.0, 1.0, 0.0] },
            (Some(_), Some(wdl)) => NetOut { logits: Vec::new(), wdl },
            (Some(_), None) => NetOut { logits: Vec::new(), wdl: self.leaf_wdl(board) },
            (None, Some(wdl)) => NetOut { logits: self.net.policy(board, moves), wdl },
            (None, None) => self.net.eval(board, moves),
        };
        let t1 = prof_now();
        if let (Some(a), Some(b)) = (t0, t1) {
            PROF_NET_NS.fetch_add((b - a).as_nanos() as u64, Relaxed);
        }
        let netv = o.wdl[0] - o.wdl[2];
        let value = if self.value_mode == 0 {
            netv
        } else {
            // Tree positions carry no NNUE state (cheap clones); attach a fresh
            // accumulator here, so the cost is one refresh per leaf.
            let mut resolved = None;
            let cp = if let Some(e) = end.as_ref().filter(|_| nresolve) {
                resolved = Some(self.nnue_at_end(board.core(), e));
                if dumping() { (resolved.unwrap().clamp(-0.9999, 0.9999).atanh() * self.nnue_scale) as i32 } else { 0 }
            } else if self.qmode == 1 {
                let g = end.as_ref().map(|e| e.gain).unwrap_or_else(|| crate::policy::material_q(board.core(), 0, 30_000, self.qdepth));
                if board.has_net() {
                    board.evaluate() + g // materialises the node's accumulator too
                } else {
                    self.nnue_cp(board.core()) + g
                }
            } else {
            // Tree positions with a net attached evaluate incrementally from the
            // parent's accumulator (cheap); plain ones get a full refresh.
            let mut own;
            let mut sb = self.kept.scratch.borrow_mut();
            let nb: &mut Board = if board.has_net() {
                // materialise the node's own accumulator first, so its children
                // (cloned from it) start from a computed entry, not the root's
                let _ = board.evaluate();
                own = board.clone();
                &mut own
            } else {
                let nb = sb.get_or_insert_with(|| Board::from_core(board.core().clone()));
                nb.evaluate_as(board.core());
                nb
            };
            if self.qdepth == 0 { nb.evaluate() } else if self.qprune { crate::policy::quiesce_pruned(nb, -30_000, 30_000, self.qdepth) } else { crate::policy::quiesce_fast(nb, -30_000, 30_000, self.qdepth) }
            };
            if let Some(t) = t1 {
                PROF_Q_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            }
            let nv = resolved.unwrap_or_else(|| (cp as f32 / self.nnue_scale).tanh());
            dump_leaf(board, netv, cp, &o.wdl);
            if self.value_mode == 1 { nv } else { let w = vmix(); w * netv + (1.0 - w) * nv }
        };
        let mut logits = o.logits;
        if !logits.is_empty() {
            add_check_bonus(&mut logits, board, moves);
        }
        EvalOut { logits, value }
    }

    fn lazy(&self) -> bool {
        self.vnet.is_some()
    }

    fn first_capture(&self) -> Option<(Move, i32)> {
        self.capture.get()
    }

    fn early_policy(&self, board: &Board, moves: &[Move]) -> Vec<f32> {
        let mut l = self.late.unwrap_or(self.net).policy(board, moves);
        add_check_bonus(&mut l, board, moves);
        l
    }

    fn policy(&self, board: &Board, moves: &[Move]) -> Vec<f32> {
        let t0 = prof_now();
        let mut l = self.raw_policy(board, moves);
        add_check_bonus(&mut l, board, moves);
        if let Some(t) = t0 {
            PROF_P_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        l
    }
}

/// `MCTS_ORACLE` (measurement only, one thread): what a much better policy would be worth, its time not counted. Before each
/// search one of `MCTS_ORACLE` simulations runs from an empty tree; at its nodes with `MCTS_ORACLEMIN` visits or more the
/// policy is moved by `mix` from the net's towards that search's shares of visits.
pub struct Oracle<'a, 'b> {
    pub inner: &'b McNetEvaluator<'a>,
    pub shares: std::collections::HashMap<u64, Vec<(Move, u32)>>,
    pub mix: f32,
    /// Calls answered with shares, all calls; sums of the entropy of the shares and of the cross-entropy of the
    /// net's policy and of the mixed one.
    pub sums: std::cell::Cell<[f64; 5]>,
}

impl Evaluator for Oracle<'_, '_> {
    fn evaluate(&self, board: &Board, moves: &[Move]) -> EvalOut {
        self.inner.evaluate(board, moves)
    }
    fn lazy(&self) -> bool {
        self.inner.lazy()
    }
    fn first_capture(&self) -> Option<(Move, i32)> {
        self.inner.first_capture()
    }
    fn policy(&self, board: &Board, moves: &[Move]) -> Vec<f32> {
        let mut l = self.inner.raw_policy(board, moves);
        let mut st = self.sums.get();
        st[1] += 1.0;
        if let Some(v) = self.shares.get(&board.core().hash()) {
            let top = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let sum: f32 = l.iter().map(|x| (x - top).exp()).sum();
            let all: u32 = v.iter().map(|x| x.1).sum();
            st[0] += 1.0;
            for (l, mv) in l.iter_mut().zip(moves) {
                let p = (*l - top).exp() / sum;
                let s = v.iter().find(|x| x.0 == *mv).map_or(0.0, |x| x.1 as f32 / all as f32);
                *l = ((1.0 - self.mix) * p + self.mix * s).max(1e-9).ln();
                if s > 0.0 {
                    st[2] -= (s * s.ln()) as f64;
                    st[3] -= (s * p.max(1e-9).ln()) as f64;
                    st[4] -= (s * *l) as f64;
                }
            }
        }
        self.sums.set(st);
        add_check_bonus(&mut l, board, moves);
        l
    }
}

fn add_check_bonus(logits: &mut [f32], board: &Board, moves: &[Move]) {
    let cb = check_bonus();
    if cb != 0.0 {
        for (l, c) in logits.iter_mut().zip(chesscore::checking_flags(board.core().board(), moves)) {
            if c {
                *l += cb;
            }
        }
    }
    let sp = see_penalty();
    if sp != 0.0 {
        for (l, &mv) in logits.iter_mut().zip(moves) {
            if !chesscore::see_ge(board.core().board(), mv, 0) {
                *l -= sp;
            }
        }
    }
}

/// Taken from the policy logit of a move that loses material by static
/// exchange (MCTS_SEEPEN, off): the net is not told where a move lands
/// (`experiments/t80-bootstrap/NETS-DESIGN.md`).
fn see_penalty() -> f32 {
    static P: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("MCTS_SEEPEN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}

/// Is a leaf dump asked for (see `dump_leaf`)?
fn dumping() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MCTS_DUMP").is_ok())
}

/// Leaf dump for value-net data (MCTS_DUMP=prefix, MCTS_DUMP_RATE, default
/// 0.05): a sample of evaluated leaves as `fen \t net_v \t nnue_q_cp \t
/// w d l` lines in `prefix.<pid>` (one process per game, so files split by game).
fn dump_leaf(board: &Board, netv: f32, cp: i32, wdl: &[f32; 3]) {
    use std::io::Write;
    thread_local! {
        static D: std::cell::RefCell<Option<(std::io::BufWriter<std::fs::File>, f64, u64)>> = std::cell::RefCell::new(
            std::env::var("MCTS_DUMP").ok().map(|p| {
                let f = std::fs::File::create(format!("{p}.{}", std::process::id())).expect("dump file");
                let r = std::env::var("MCTS_DUMP_RATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.05);
                (std::io::BufWriter::new(f), r, std::process::id() as u64 * 0x9E3779B97F4A7C15 | 1)
            }),
        );
    }
    D.with(|d| {
        if let Some((w, rate, st)) = d.borrow_mut().as_mut() {
            *st ^= *st << 13;
            *st ^= *st >> 7;
            *st ^= *st << 17;
            if (*st % 1_000_000) as f64 / 1e6 < *rate {
                let _ = writeln!(w, "{}\t{:.4}\t{}\t{:.4} {:.4} {:.4}", board.to_fen(), netv, cp, wdl[0], wdl[1], wdl[2]);
                let _ = w.flush();
            }
        }
    });
}

/// Weight of the net value in the mixed value (MCTS_VMIX, default 0.35).
fn vmix() -> f32 {
    static W: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("MCTS_VMIX").ok().and_then(|v| v.parse().ok()).unwrap_or(0.35))
}

/// Policy logit bonus for checking moves (MCTS_CHECKBONUS, default 1: +38 Elo vs v1 on CI, 0.260 vs 0.220 over 200 games each): the
/// policy rarely explores quiet-looking checks that start forced mates.
fn check_bonus() -> f32 {
    static B: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("MCTS_CHECKBONUS").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0))
}

impl crate::mcts::BatchEvaluator for McNetEvaluator<'_> {
    fn evaluate_batch(&self, reqs: &[(&Board, &[Move])]) -> Vec<EvalOut> {
        reqs.iter().map(|(b, m)| self.evaluate(b, m)).collect()
    }
}

/// Zobrist keys are random already: use them as their own hash.
#[derive(Default)]
pub struct KeyHash(u64);

impl std::hash::Hasher for KeyHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys");
    }
    fn write_u64(&mut self, k: u64) {
        self.0 = k;
    }
}

pub type EvalCache = std::collections::HashMap<u64, EvalOut, std::hash::BuildHasherDefault<KeyHash>>;

/// Evaluation cache keyed by the Zobrist key, kept across moves of a game:
/// the subtree of the move played is evaluated again next move, and
/// transpositions inside one tree are evaluated once. Cleared when full.
pub struct CachedEval<'a> {
    pub inner: &'a dyn Evaluator,
    pub cache: &'a RefCell<EvalCache>,
    pub cap: usize,
}

impl Evaluator for CachedEval<'_> {
    fn evaluate(&self, board: &Board, moves: &[Move]) -> EvalOut {
        let key = board.hash();
        if let Some(e) = self.cache.borrow().get(&key) {
            if e.logits.len() == moves.len() || self.inner.lazy() {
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

    fn lazy(&self) -> bool {
        self.inner.lazy()
    }

    /// Not kept: the entry's policy is the main net's.
    fn early_policy(&self, board: &Board, moves: &[Move]) -> Vec<f32> {
        self.inner.early_policy(board, moves)
    }

    /// The policy joins the position's cache entry (which holds its value).
    fn policy(&self, board: &Board, moves: &[Move]) -> Vec<f32> {
        let key = board.hash();
        if let Some(e) = self.cache.borrow().get(&key) {
            if e.logits.len() == moves.len() {
                return e.logits.clone();
            }
        }
        let l = self.inner.policy(board, moves);
        if let Some(e) = self.cache.borrow_mut().get_mut(&key) {
            e.logits = l.clone();
        }
        l
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A net file with random weights of realistic size.
    pub(super) fn random_net(states: usize, h1: usize, h2: usize) -> McNet {
        random_net_file(states, h1, h2, 1)
    }

    fn random_net_file(states: usize, h1: usize, h2: usize, sides: usize) -> McNet {
        let mut s = 0x2545F4914F6CDD1Du64;
        let mut rnd = |scale: f32| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 20001) as f32 / 10000.0 - 1.0) * scale
        };
        let mut d = if sides == 2 { b"MCNET3\0\0" } else { b"MCNET2\0\0" }.to_vec();
        let pol = (sides == 1) as usize;
        for v in [[1, 6, 18].iter().position(|&s| s == states).unwrap() as u32, 2 + pol as u32, h1 as u32, h2 as u32] {
            d.extend(v.to_le_bytes());
        }
        let n_in = 768 * states + 4;
        for (n, scale) in [(n_in * h1, 0.2), (h1, 0.3), (sides * h1 * h2, 0.1), (h2, 0.2), (pol * h2 * N_POL, 0.1), (pol * N_POL, 0.1), (h2 * 32, 0.1), (32, 0.1), (96, 0.3), (3, 0.1)] {
            for _ in 0..n {
                d.extend(rnd(scale).to_le_bytes());
            }
        }
        // tests run in parallel: a file of its own for every call
        static CALL: AtomicU64 = AtomicU64::new(0);
        let call = CALL.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("mcnet-test-{}-{call}.mcn", std::process::id()));
        std::fs::write(&p, d).unwrap();
        let net = McNet::load(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        net
    }

    /// Every capture tried in turn with the same SEE filter and no window or
    /// pruning: the first best line, as `capture_line` in t80-bootstrap's
    /// `pack` (branch nets-cuda), which labels positions for the value net.
    fn plain_line(p: &mut chesscore::Position, depth: u32) -> (i32, Vec<Move>) {
        let mut best = (0, Vec::new());
        if depth == 0 {
            return best;
        }
        let mut caps = Vec::new();
        p.captures_into(&mut caps);
        for mv in caps {
            if let Some(g) = capture_gain(p, mv).filter(|_| chesscore::see(p.board(), mv) >= 0) {
                let u = p.make(mv);
                let (reply, line) = plain_line(p, depth - 1);
                p.unmake(mv, u);
                if g - reply > best.0 {
                    best = (g - reply, std::iter::once(mv).chain(line).collect());
                }
            }
        }
        best
    }

    fn capture_gain(p: &chesscore::Position, mv: Move) -> Option<i32> {
        use crate::policy::value_of;
        let victim = p.board().piece_on(mv.to()).map(|q| value_of(q.kind)).or(mv.is_en_passant().then_some(100))?;
        Some(victim + mv.promotion().map_or(0, |k| value_of(k) - 100))
    }

    /// Signed material of a line, each move checked to be a legal capture.
    fn line_sum(p: &chesscore::Position, line: &[Move]) -> (i32, chesscore::Position) {
        let (mut q, mut sum, mut sign) = (p.clone(), 0, 1);
        for &mv in line {
            assert!(q.legal_moves().contains(&mv), "illegal line move");
            sum += sign * capture_gain(&q, mv).expect("a capture");
            sign = -sign;
            q.make(mv);
        }
        (sum, q)
    }

    /// `material_line`: the gain of `material_q`, a legal line of captures
    /// worth exactly that gain; how often pruning or the end of the depth
    /// changes the result, and how often the mirrored position gives another line.
    #[test]
    fn capture_line_earns_the_gain() {
        use crate::policy::{material_line, material_q};
        let (mut n, mut lines, mut pruned, mut ties, mut more, mut mirrored) = (0, 0, 0, 0, 0, 0);
        let place = |fen: &str| fen.split(' ').next().unwrap().to_string();
        for p in sample_positions(10_000) {
            let mut core = p.core().clone();
            let want = material_q(&core, 0, 30_000, 8);
            let (gain, line) = material_line(&core, 8);
            assert_eq!(gain, want);
            let (sum, end) = line_sum(p.core(), &line);
            assert_eq!(sum, gain, "{}", p.to_fen());
            let end_fen = end.to_fen();
            n += 1;
            lines += !line.is_empty() as usize;
            more += (!line.is_empty() && material_q(&end, 0, 30_000, 8) > 0) as usize;
            let (g, plain) = plain_line(&mut core, 8);
            if g != gain {
                pruned += 1;
            } else {
                ties += (place(&line_sum(p.core(), &plain).1.to_fen()) != place(&end_fen)) as usize;
            }
            let m = chesscore::Position::from_fen(&mirror(&p.to_fen())).unwrap();
            let (g, l) = material_line(&m, 8);
            assert_eq!(g, gain);
            let (_, end) = line_sum(&m, &l);
            mirrored += (place(&end.to_fen()) != place(&mirror(&end_fen))) as usize;
        }
        println!("{n} positions, {lines} with a line. Against the unpruned search: other gain {pruned}, same gain but other end position {ties}. Lines ending where a capture still gains {more}; mirrored positions ending elsewhere {mirrored}");
        assert!(lines > n / 10);
        assert_eq!(mirrored, 0, "equal lines are ordered by piece and square, not by generation");
    }

    /// The FEN with colours swapped and the board turned upside down.
    fn mirror(fen: &str) -> String {
        let swap = |s: &str| -> String { s.chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect() };
        let f: Vec<&str> = fen.split(' ').collect();
        let board: Vec<String> = f[0].split('/').rev().map(swap).collect();
        let ep = if f[3] == "-" { "-".into() } else { format!("{}{}", &f[3][..1], if &f[3][1..] == "3" { 6 } else { 3 }) };
        format!("{} {} {} {} {} {}", board.join("/"), if f[1] == "w" { "b" } else { "w" }, swap(f[2]), ep, f[4], f[5])
    }

    /// MCTS_VRESOLVE: the net's value at the end of the line, turned to the
    /// side to move at the leaf; exact results for finished games; the NNUE
    /// is not touched when the net alone gives the value.
    #[test]
    fn resolved_value() {
        let net = random_net(6, 128, 32);
        let mut e = McNetEvaluator::new(&net);
        let v = ValueNet::Mc(random_net(6, 128, 32));
        e.vnet = Some(&v);
        (e.vresolve, e.qdepth, e.qmode) = (true, 8, 1);
        let mut resolved = 0;
        for p in sample_positions(2000) {
            let moves = p.legal_moves();
            if moves.is_empty() {
                continue;
            }
            let (_, line) = crate::policy::material_line(p.core(), 8);
            let (_, end) = line_sum(p.core(), &line);
            let sign = if line.len() % 2 == 1 { -1.0 } else { 1.0 };
            let over = end.legal_moves().is_empty();
            let want = if over { end.is_in_check() as u8 as f32 * -1.0 } else { net.value(&Board::from_core_plain(end)) };
            assert!((e.evaluate(&p, &moves).value - sign * want).abs() < 1e-6, "{}", p.to_fen());
            resolved += !line.is_empty() as usize;
        }
        assert!(resolved > 200);
        assert!(e.kept.scratch.borrow().is_none(), "no NNUE state");
        let value = |fen: &str| {
            let p = Board::from_fen_plain(fen).unwrap();
            e.evaluate(&p, &p.legal_moves()).value
        };
        assert_eq!(value("4r1k1/5ppp/8/8/8/8/8/K3R3 w - - 0 1"), 1.0, "Rxe8 mates");
        assert_eq!(value("k3r3/8/8/8/8/8/5PPP/4R1K1 b - - 0 1"), 1.0, "the same for Black");
        assert_eq!(value("7k/5Q2/8/8/8/8/8/Kn6 w - - 0 1"), 0.0, "Kxb1 stalemates");
        assert_eq!(value("k7/8/8/8/8/8/1q6/K7 w - - 0 1"), 0.0, "Kxb2 leaves bare kings");
    }

    /// Files that are no value net of a known shape are refused.
    #[test]
    fn value_net_files() {
        let p = std::env::temp_dir().join(format!("vnet-test-{}", std::process::id()));
        for bad in [&b"MCNET2\0\0"[..], b"RDN8\x02\0\0\0", b"", &[0; 4096]] {
            std::fs::write(&p, bad).unwrap();
            assert!(ValueNet::load(p.to_str().unwrap()).is_err());
        }
        std::fs::remove_file(&p).unwrap();
        assert!(ValueNet::load(p.to_str().unwrap()).is_err(), "no file");
        assert_eq!((own_net::WIDTH, own_net_512::WIDTH), (1024, 512));
    }

    /// Two sides: codes and rows agree on the other side's view, every kernel
    /// and the cache give the plain result, and the f32 path is close to it.
    #[test]
    fn two_sided_net() {
        for states in [1, 6, 18] {
            let mut net = random_net_file(states, 192, 32, 2);
            for (n, p) in sample_positions(1500).iter().enumerate() {
                let feats = net.inputs(p);
                // the other side's rows are those of the board with colours swapped
                let mut them = other_side(&feats, states);
                let mut want = net.inputs(&Board::from_fen_plain(&mirror_same_mover(&p.to_fen())).unwrap());
                them.sort_unstable();
                want.sort_unstable();
                assert_eq!(them, want, "{}", p.to_fen());
                let k = simd::available();
                net.set_kernel(k[n % k.len()]);
                let got = net.with_trunk(p, |h| h.to_vec());
                assert_eq!(got, net.trunk_reference(&feats), "{}", p.to_fen());
                net.set_quant(false);
                let float = net.with_trunk(p, |h| h.to_vec());
                net.set_quant(true);
                assert!(got.iter().zip(&float).all(|(a, b)| (a - b).abs() < 0.2));
            }
        }
    }

    /// MCNET4: every part, alone and together. The int8 trunk stays near the float one, all kernels agree to the bit, the logits are those
    /// of the rows worked out by hand; and a file without parts is the plain net.
    #[test]
    fn nets_with_more_parts() {
        let (h1, h2) = (192usize, 32usize);
        let cols = |moves: usize| [0, 32, 16][(moves != 0) as usize + (moves == 15) as usize];
        let write = |l2: usize, heads: usize, rel: usize, third: usize, moves: usize| {
            let mut s = 0x2545F4914F6CDD1Du64;
            let mut d = b"MCNET4\0\0".to_vec();
            [2, 1, h1, h2, l2, heads, rel, third, moves, cols(moves)].iter().for_each(|&v| d.extend((v as u32).to_le_bytes()));
            for (n, scale) in [(13828 * h1, 0.2), (h1, 0.3), (l2 * h1 * h2, 0.1), (l2 * h2, 0.2), (rel * chesscore::relation::ROWS * h2, 0.1), (third * h2 * h2, 0.1), (third * h2, 0.1), (heads * h2 * N_POL, 0.1), (heads * N_POL, 0.1), (chesscore::moverow::ROWS * cols(moves), 0.1)] {
                for _ in 0..n {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    d.extend((((s % 20001) as f32 / 10000.0 - 1.0) * scale).to_le_bytes());
                }
            }
            let p = std::env::temp_dir().join(format!("mcnet4-{}-{l2}{heads}{rel}{third}-{moves}.mcn", std::process::id()));
            std::fs::write(&p, &d).unwrap();
            d[..8].copy_from_slice(b"MCNET2\0\0");
            let plain = (l2 * heads == 1 && rel + third + moves == 0).then(|| {
                d.drain(24..48);
                let q = p.with_extension("plain");
                std::fs::write(&q, &d).unwrap();
                let n = McNet::load(&q).unwrap();
                std::fs::remove_file(&q).unwrap();
                n
            });
            let n = McNet::load(&p).unwrap();
            std::fs::remove_file(&p).unwrap();
            (n, plain)
        };
        let ps = sample_positions(400);
        let few = ["8/2p5/3p4/KP5r/1R3pk1/4P1p1/5P2/8 b - - 0 1", "r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15", "8/P4k2/8/8/8/8/5K2/8 w - - 0 1", "8/1p3pk1/2p3p1/3r4/1P1P4/2R2NP1/5PK1/8 w - - 0 1"].map(|f| Board::from_fen_plain(f).unwrap());
        let mut classes = [0; MEN_CLASSES];
        for (l2, heads, rel, third, parts) in [(1, 1, 0, 0, 0), (4, 1, 0, 0, 0), (1, 4, 0, 0, 0), (1, 6, 0, 0, 0), (1, 1, 1, 0, 0), (1, 1, 0, 1, 0), (1, 1, 0, 0, 2), (4, 6, 1, 1, 15)] {
            let (mut net, plain) = write(l2, heads, rel, third, parts);
            for p in ps.iter().chain(&few) {
                let men = p.core().board().occ_all().count_ones();
                classes[men_class(men)] += 1;
                let moves = p.legal_moves();
                let got = net.with_trunk(p, |h| h.to_vec());
                for k in simd::available() {
                    net.set_kernel(k);
                    // (another position in between, so that this one is worked out again)
                    net.with_trunk(&ps[7], |_| ());
                    assert_eq!(net.with_trunk(p, |h| h.to_vec()), got, "{k:?}");
                }
                let logits = net.policy(p, &moves);
                let mut rows = vec![[0u16; 4]; moves.len()];
                chesscore::moverow::move_rows(p.core().board(), &moves, &mut rows);
                for ((&mv, l), r) in moves.iter().zip(&logits).zip(&rows) {
                    let kind = chesscore::position::kind_index(p.core().board().piece_on(mv.from()).unwrap().kind);
                    let j = move_index(mv, p.side_to_move() == Color::Black) + N_POL * [0, 0, 0, 0, men_class(men), 0, kind][heads];
                    let dot = |w: &[f32]| got.iter().zip(w).map(|(a, b)| a * b).sum::<f32>();
                    let more: f32 = (0..4).filter(|k| parts >> k & 1 != 0).map(|k| dot(&net.more.wm[r[k] as usize * cols(parts)..][..cols(parts)])).sum();
                    let want = net.bp[j] + dot(&net.wp[j * h2..]) + more;
                    // (the further rows are in 8 bits: a 254th of 0.1 for each of 4 times 32 products at the worst)
                    assert!((want - l).abs() < 1e-3 * (1.0 + want.abs()) + if parts != 0 { 0.05 * got.iter().fold(1.0, |a: f32, b| a.max(*b)) } else { 0.0 }, "{want} {l}");
                }
                let float = net.trunk_more(p);
                let far = got.iter().zip(&float).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(far < 0.3, "{far} {l2} {heads} {rel} {third}");
                if let Some(plain) = &plain {
                    assert_eq!(plain.policy(p, &moves), logits);
                    let f = plain.trunk_float(&plain.inputs(p));
                    assert!(f.iter().zip(&float).all(|(a, b)| (a - b).abs() < 1e-3 * (1.0 + a.abs())));
                }
            }
        }
        assert!(classes.iter().all(|&c| c > 0));
    }

    /// The same board with the other side to move, no en passant square.
    fn mirror_same_mover(fen: &str) -> String {
        let f: Vec<&str> = fen.split(' ').collect();
        format!("{} {} {} - 0 1", f[0], if f[1] == "w" { "b" } else { "w" }, f[2])
    }

    /// Above `max_active` inputs layer 1 runs in f32 but layer 2 stays
    /// quantised: close to the all-quantised trunk, the same for every kernel.
    #[test]
    fn many_inputs_keep_the_quantised_layer_2() {
        let mut net = random_net(1, 192, 64);
        let start = &sample_positions(1)[0];
        let feats = net.inputs(start);
        assert!(feats.len() > 32);
        let quantised = net.trunk_reference(&feats);
        net.max_active = 32;
        let mut first: Option<Vec<f32>> = None;
        for k in simd::available() {
            net.set_kernel(k);
            let got = net.with_trunk(start, |h| h.to_vec());
            assert_eq!(got, net.trunk_float1(&feats));
            let first = first.get_or_insert_with(|| got.clone());
            assert_eq!(&got, first, "{k:?}");
        }
        let (got, float) = (first.unwrap(), net.trunk(&feats));
        let off = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        // i8 weights in layer 2: near the quantised trunk, not equal to the f32 one
        assert!(off(&got, &quantised) < 0.1, "{}", off(&got, &quantised));
        assert!(got != float);
    }

    /// MCTS_NRESOLVE: the NNUE's value at the end of the line, turned to the
    /// side to move at the leaf, exact for finished games; alone and mixed.
    #[test]
    fn resolved_nnue() {
        let net = random_net(6, 128, 32);
        let mut e = McNetEvaluator::new(&net);
        let v = ValueNet::Mc(random_net(6, 128, 32));
        e.vnet = Some(&v);
        (e.nresolve, e.qdepth, e.qmode, e.value_mode) = (true, 8, 1, 1);
        let (mut resolved, mut odd) = (0, 0);
        for p in sample_positions(2000) {
            let moves = p.legal_moves();
            if moves.is_empty() {
                continue;
            }
            let (_, line) = crate::policy::material_line(p.core(), 8);
            let end = line.iter().fold(*p.core(), |q, &mv| q.play(mv));
            let sign = if line.len() % 2 == 1 { -1.0 } else { 1.0 };
            let want = sign * if !end.has_legal_move() {
                -(end.is_in_check() as u8 as f32)
            } else if end.insufficient_material() {
                0.0
            } else {
                (Board::from_core(end).evaluate() as f32 / 300.0).tanh()
            };
            (e.value_mode, e.vresolve) = (1, false);
            assert!((e.evaluate(&p, &moves).value - want).abs() < 1e-6, "{}", p.to_fen());
            // both nets at the end of the same line
            (e.value_mode, e.vresolve) = (0, true);
            let own = e.evaluate(&p, &moves).value;
            e.value_mode = 2;
            let mix = e.evaluate(&p, &moves).value;
            assert!((mix - (vmix() * own + (1.0 - vmix()) * want)).abs() < 1e-5, "{}", p.to_fen());
            resolved += !line.is_empty() as usize;
            odd += (line.len() % 2) as usize;
        }
        assert!(resolved > 200 && odd > 100);
        (e.value_mode, e.vresolve) = (1, false);
        let value = |fen: &str| {
            let p = Board::from_fen_plain(fen).unwrap();
            e.evaluate(&p, &p.legal_moves()).value
        };
        assert_eq!(value("4r1k1/5ppp/8/8/8/8/8/K3R3 w - - 0 1"), 1.0, "Rxe8 mates");
        assert_eq!(value("k3r3/8/8/8/8/8/5PPP/4R1K1 b - - 0 1"), 1.0, "the same for Black");
    }

    /// Review tool: RV_FENS (one FEN a line) in, RV_OUT out: a line of
    /// `fen | captures | gain | end fen | resolved | leaf | leaf+gain | mix | today's mix`.
    /// One evaluator and one cache serve all positions; the resolved value must
    /// equal an NNUE built from the end position's FEN.
    #[test]
    #[ignore]
    fn review_resolved_lines() {
        use std::io::Write;
        let nets = std::env::var("RV_NETS").unwrap();
        let (p, v) = (McNet::load(format!("{nets}/p1b.mcn")).unwrap(), ValueNet::load(&format!("{nets}/v1.mcn")).unwrap());
        let mk = |mode, on| {
            let mut e = McNetEvaluator::new(&p);
            (e.vnet, e.qdepth, e.qmode, e.value_mode, e.nresolve) = (Some(&v), 8, 1, mode, on);
            e
        };
        let (alone, mix, old, old_mix) = (mk(1, true), mk(2, true), mk(1, false), mk(2, false));
        let cache = RefCell::new(EvalCache::default());
        let cached = CachedEval { inner: &mix, cache: &cache, cap: 5000 };
        let mut out = std::io::BufWriter::new(fs::File::create(std::env::var("RV_OUT").unwrap()).unwrap());
        for fen in fs::read_to_string(std::env::var("RV_FENS").unwrap()).unwrap().lines() {
            let b = Board::from_fen_plain(fen).unwrap();
            let moves = b.legal_moves();
            let (gain, line) = crate::policy::material_line(b.core(), 8);
            let end = line.iter().fold(*b.core(), |q, &mv| q.play(mv));
            let end = Board::from_core_plain(end).to_fen();
            let mut fresh = Board::from_fen(&end).unwrap();
            let cp = fresh.evaluate();
            let sign = if line.len() % 2 == 1 { -1.0 } else { 1.0 };
            let r = alone.evaluate(&b, &moves).value;
            // only a line can end the game: a leaf that is over is never evaluated
            if line.is_empty() || exact_value(fresh.core()).is_none() {
                assert_eq!(r, sign * (cp as f32 / 300.0).tanh(), "{fen}");
            }
            let m = mix.evaluate(&b, &moves).value;
            let w = v.wdl(&b);
            assert!((m - (0.35 * (w[0] - w[2]) + 0.65 * r)).abs() < 1e-6, "{fen}");
            for _ in 0..2 {
                assert_eq!(cached.evaluate(&b, &moves).value, m, "{fen}");
            }
            let leaf = (Board::from_fen(fen).unwrap().evaluate() as f32 / 300.0).tanh();
            let caps: Vec<String> = line.iter().map(|&mv| Board::uci(mv)).collect();
            writeln!(out, "{fen}|{}|{gain}|{end}|{r}|{leaf}|{}|{m}|{}", caps.join(" "), old.evaluate(&b, &moves).value, old_mix.evaluate(&b, &moves).value).unwrap();
        }
    }

    /// The 18-state input rows of 1,000 positions as the trainer's data tool
    /// wrote them (nets-cuda: FEN, tab, sorted rows).
    #[test]
    fn fine_rows_match_the_trainer() {
        let net = random_net(18, 8, 8);
        for line in include_str!("../testdata/fine18.tsv").lines() {
            let (fen, rows) = line.split_once('\t').unwrap();
            let p = Board::from_fen_plain(fen).unwrap();
            let mut got = net.inputs(&p);
            got.sort();
            assert_eq!(got.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(" "), rows, "{fen}");
        }
    }

    /// Unknown input kinds and files of the wrong length are refused.
    #[test]
    fn bad_files_are_refused() {
        let p = std::env::temp_dir().join(format!("mcnet-bad-{}.mcn", std::process::id()));
        let try_file = |kind: u32, extra: isize| {
            let mut d = b"MCNET2\0\0".to_vec();
            for v in [kind, 2, 8, 8] {
                d.extend(v.to_le_bytes()); // value head only
            }
            let states = [1, 6, 18, 36][kind as usize];
            let floats = (768 * states + 4) * 8 + 8 + 64 + 8 + 8 * 32 + 32 + 96 + 3;
            d.resize((d.len() + 4 * floats).saturating_add_signed(extra), 0);
            fs::write(&p, d).unwrap();
            McNet::load(&p).map(|n| n.states).map_err(|_| ())
        };
        assert_eq!([try_file(0, 0), try_file(1, 0), try_file(2, 0)], [Ok(1), Ok(6), Ok(18)]);
        assert_eq!([try_file(3, 0), try_file(2, 4), try_file(2, -4), try_file(1, 1)], [Err(()); 4]);
        fs::remove_file(&p).unwrap();
    }

    /// The cached trunk equals a plain computation from scratch, bit for bit,
    /// for every kernel, over random games (with castling, promotions, both
    /// sides to move) and jumps between them.
    #[test]
    fn cached_trunk_matches_reference() {
        for (states, h1, h2) in [(6, 256, 32), (1, 192, 64), (6, 100, 40), (18, 256, 32), (18, 100, 40)] {
            let mut net = random_net(states, h1, h2);
            for k in simd::available() {
                net.set_kernel(k);
                // a fresh id: this kernel starts from an empty cache
                net.id += 1000;
                let mut some_on = 0;
                for (i, p) in sample_positions(600).iter().enumerate() {
                    let feats = net.inputs(p);
                    let (codes, castling) = net.codes(p, None);
                    let mut from_codes: Vec<usize> = (0..64).filter(|&s| codes.0[s] != 0).map(|s| (codes.0[s] as usize - 1) * 64 + s).collect();
                    from_codes.extend((0..4).filter(|b| castling >> b & 1 != 0).map(|b| 768 * states + b));
                    let mut sorted = feats.clone();
                    sorted.sort();
                    from_codes.sort();
                    assert_eq!(sorted, from_codes);
                    let want = net.trunk_reference(&feats);
                    some_on += want.iter().filter(|x| **x > 0.0).count();
                    net.with_trunk(p, |h| assert!(h == &want[..], "{k:?} {states} {h1}/{h2} position {i}"));
                }
                assert!(some_on > 1000);
            }
        }
    }
}

#[cfg(test)]
mod row_tests {
    use super::*;

    /// `move_rows` gives `move_index` for every legal move of random positions and of ones with promotions.
    #[test]
    fn rows_of_moves() {
        let net = super::tests::random_net(1, 64, 16);
        let mut ps = sample_positions(600);
        for f in ["1n2k3/P1P5/8/8/8/8/1p1p4/R3K2R w KQ - 0 1", "1n2k3/P1P5/8/8/8/8/1p1p4/R1B1K3 b - - 0 1"] {
            ps.push(Board::from_fen_plain(f).unwrap());
        }
        let mut under = 0;
        for p in ps {
            let m = p.legal_moves();
            let rows = net.move_rows(&p, &m);
            for (r, &mv) in rows.iter().zip(&m) {
                assert_eq!(*r as usize, move_index(mv, p.side_to_move() == Color::Black));
                under += (*r >= 4096) as u32;
            }
        }
        assert!(under > 10);
    }
}
