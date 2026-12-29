//! Tiny policy-network inference.
//!
//! The policy net is the small factorised MLP described in
//! `experiments/policy-net/README.md`:
//!
//! ```text
//! input  768 binary features: rel_colour (2) x piece kind (6) x square (64)
//! hidden 256, ReLU
//! output 128 = 64 "from" logits + 64 "to" logits
//! logit(move from -> to) = out[from] + out[64 + to]
//! ```
//!
//! Weights are stored quantised in a `.rdpol` file (see `read` below). The
//! Python side (`experiments/policy-net/model_io.py`) writes the same format
//! and is the source of truth for training/export.

use std::fs;
use std::path::Path;

use chesscore_nnue::Position as Board;
use chesscore::Move;

use crate::mcts::{EvalOut, Evaluator};

pub const MAGIC: &[u8; 8] = b"RDPOL1\0\0";
pub const N_IN: usize = 768;
pub const N_HIDDEN: usize = 256;
pub const N_OUT_HALF: usize = 64;
pub const N_OUT: usize = 128;

/// Piece-square feature indices active for a position (0..768).
///
/// For each piece: 0=own/1=opponent relative to side to move, kind
/// 0=Pawn..5=King, square a1=0..h8=63. Index = rel*384 + kind*64 + sq.
pub fn features(board: &Board) -> Vec<usize> {
    let stm = board.side_to_move();
    board
        .pieces()
        .map(|(sq, color, kind)| {
            let rel = if color == stm { 0usize } else { 1usize };
            rel * 384 + chesscore::position::kind_index(kind) * 64 + sq as usize
        })
        .collect()
}

pub struct PolicyNet {
    pub s1: Vec<f32>,
    pub b1: Vec<f32>,
    pub s2: Vec<f32>,
    pub b2: Vec<f32>,
    pub w1: Vec<i8>,
    /// `w1` transposed to feature-major `[i][j]`, so one active feature adds a
    /// contiguous row of hidden units (vectorises; used by the batch path).
    pub w1_t: Vec<i8>,
    pub w2: Vec<i8>,
}

/// Lanes per batch in [`PolicyNet::logits_batch`]. Positions are evaluated in
/// groups of this size so each layer-2 weight is read once per group.
pub const LANES: usize = 16;

impl PolicyNet {
    /// Load a `.rdpol` file.
    ///
    /// Layout (little-endian):
    /// ```text
    /// 0   8   magic "RDPOL1\0\0"
    /// 8   4   u32 n_in   (768)
    /// 12  4   u32 n_hidden (256)
    /// 16  4   u32 n_out  (128)
    /// 20      f32 s1[n_hidden], f32 b1[n_hidden],
    ///         f32 s2[n_out],    f32 b2[n_out]
    ///         i8  w1[n_hidden * n_in]   row-major [j][i]
    ///         i8  w2[n_out * n_hidden]  row-major [o][j]
    /// ```
    pub fn load<P: AsRef<Path>>(path: P) -> Result<PolicyNet, String> {
        let data = fs::read(path.as_ref()).map_err(|e| format!("read net: {e}"))?;
        PolicyNet::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> Result<PolicyNet, String> {
        if data.len() < 20 {
            return Err("policy net file too short".into());
        }
        if &data[..8] != MAGIC {
            return Err("bad policy net magic (expected RDPOL1)".into());
        }
        let n_in = read_u32(data, 8) as usize;
        let n_hidden = read_u32(data, 12) as usize;
        let n_out = read_u32(data, 16) as usize;
        if (n_in, n_hidden, n_out) != (N_IN, N_HIDDEN, N_OUT) {
            return Err(format!(
                "unsupported policy net shape ({n_in}, {n_hidden}, {n_out}); expected (768, 256, 128)"
            ));
        }
        let mut off = 20usize;
        let s1 = read_f32_vec(data, &mut off, n_hidden)?;
        let b1 = read_f32_vec(data, &mut off, n_hidden)?;
        let s2 = read_f32_vec(data, &mut off, n_out)?;
        let b2 = read_f32_vec(data, &mut off, n_out)?;
        let w1_len = n_hidden * n_in;
        let w2_len = n_out * n_hidden;
        if data.len() != off + w1_len + w2_len {
            return Err(format!(
                "policy net size mismatch: got {} bytes, expected {}",
                data.len(),
                off + w1_len + w2_len
            ));
        }
        let w1 = data[off..off + w1_len]
            .iter()
            .map(|&b| b as i8)
            .collect::<Vec<i8>>();
        off += w1_len;
        let w2 = data[off..off + w2_len]
            .iter()
            .map(|&b| b as i8)
            .collect::<Vec<i8>>();
        let mut w1_t = vec![0i8; n_in * n_hidden];
        for j in 0..n_hidden {
            for i in 0..n_in {
                w1_t[i * n_hidden + j] = w1[j * n_in + i];
            }
        }
        Ok(PolicyNet {
            s1,
            b1,
            s2,
            b2,
            w1,
            w1_t,
            w2,
        })
    }

    /// Batched forward pass: same arithmetic as [`PolicyNet::logits`] per
    /// position (identical f32 results), but positions are processed in groups
    /// of [`LANES`]. Layer 1 accumulates integer sums over feature-major rows;
    /// layer 2 reads each weight once per group and applies it to all lanes.
    pub fn logits_batch(&self, boards: &[&Board]) -> Vec<Vec<f32>> {
        let mut result = Vec::with_capacity(boards.len());
        for group in boards.chunks(LANES) {
            let n = group.len();
            // Layer 1: integer sums, one row of N_HIDDEN per lane.
            let mut sums = vec![[0i32; LANES]; N_HIDDEN];
            for (lane, &board) in group.iter().enumerate() {
                for idx in features(board) {
                    let row = &self.w1_t[idx * N_HIDDEN..(idx + 1) * N_HIDDEN];
                    for j in 0..N_HIDDEN {
                        sums[j][lane] += row[j] as i32;
                    }
                }
            }
            // Hidden activations, lane-major so layer 2 reads them contiguously.
            let mut hidden = vec![[0f32; LANES]; N_HIDDEN];
            for j in 0..N_HIDDEN {
                for lane in 0..n {
                    hidden[j][lane] =
                        (self.b1[j] + self.s1[j] * sums[j][lane] as f32).max(0.0);
                }
            }
            // Layer 2: each weight row is read once and applied to every lane.
            let mut out = vec![[0f32; LANES]; N_OUT];
            for o in 0..N_OUT {
                let row = &self.w2[o * N_HIDDEN..(o + 1) * N_HIDDEN];
                let mut acc = [0f32; LANES];
                for j in 0..N_HIDDEN {
                    let w = row[j] as f32;
                    let h = &hidden[j];
                    for lane in 0..LANES {
                        acc[lane] += w * h[lane];
                    }
                }
                for lane in 0..n {
                    out[o][lane] = self.b2[o] + self.s2[o] * acc[lane];
                }
            }
            for lane in 0..n {
                result.push((0..N_OUT).map(|o| out[o][lane]).collect());
            }
        }
        result
    }

    /// Forward pass: 128 logits (first 64 = "from" squares, next 64 = "to").
    pub fn logits(&self, board: &Board) -> Vec<f32> {
        let active = features(board);
        let h = N_HIDDEN;
        let mut sums = vec![0i32; h];
        for &idx in &active {
            for (j, sum) in sums.iter_mut().enumerate() {
                *sum += self.w1[j * N_IN + idx] as i32;
            }
        }
        let hidden: Vec<f32> = (0..h)
            .map(|j| (self.b1[j] + self.s1[j] * sums[j] as f32).max(0.0))
            .collect();
        let mut out = vec![0f32; N_OUT];
        for (o, slot) in out.iter_mut().enumerate() {
            let row = &self.w2[o * h..(o + 1) * h];
            let mut sum = 0f32;
            for j in 0..h {
                sum += row[j] as f32 * hidden[j];
            }
            *slot = self.b2[o] + self.s2[o] * sum;
        }
        out
    }

    /// Per-legal-move logits and implied prior probabilities.
    pub fn move_scores(&self, board: &Board, moves: &[Move]) -> Vec<f32> {
        let out = self.logits(board);
        moves
            .iter()
            .map(|mv| out[mv.from() as usize] + out[N_OUT_HALF + mv.to() as usize])
            .collect()
    }
}

fn read_u32(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(data[off..off + 4].try_into().unwrap())
}

fn read_f32_vec(data: &[u8], off: &mut usize, n: usize) -> Result<Vec<f32>, String> {
    let end = *off + n * 4;
    if data.len() < end {
        return Err("policy net truncated in float header".into());
    }
    let v = data[*off..end]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    *off = end;
    Ok(v)
}

/// Policy-net priors with the handcrafted evaluation as the value estimate
/// (until a learned value head is added).
pub struct NetEvaluator<'a> {
    pub net: &'a PolicyNet,
    pub value_scale_cp: f32,
    /// See `NetBatch::qdepth`.
    pub qdepth: u32,
}

impl<'a> NetEvaluator<'a> {
    pub fn new(net: &'a PolicyNet) -> Self {
        NetEvaluator {
            net,
            value_scale_cp: 400.0,
            qdepth: 0,
        }
    }
}

impl<'a> Evaluator for NetEvaluator<'a> {
    fn evaluate(&self, board: &Board, moves: &[Move]) -> EvalOut {
        let logits = self.net.move_scores(board, moves);
        let cp = if self.qdepth == 0 {
            board.evaluate()
        } else {
            quiesce(board, -30_000, 30_000, self.qdepth)
        } as f32;
        EvalOut {
            logits,
            value: (cp / self.value_scale_cp).tanh(),
        }
    }
}

/// Batched policy-net evaluator for [`crate::mcts::search_lockstep`]: one
/// `logits_batch` call per lockstep step, value from the NNUE evaluation.
pub struct NetBatch<'a> {
    pub net: &'a PolicyNet,
    pub value_scale_cp: f32,
    /// 0: the leaf value is the static NNUE evaluation. >0: the leaf value is a
    /// capture-only search (quiescence) of this many plies, with the static
    /// evaluation as stand-pat. Ablation: does tactical resolution at leaves help?
    pub qdepth: u32,
}

/// Capture-only alpha-beta from the side to move (centipawns). Stand-pat is the
/// NNUE static evaluation; captures are tried most-valuable-victim first. Not
/// exact in check (no check evasions), which is a known limit of this ablation.
pub fn quiesce(pos: &Board, mut alpha: i32, beta: i32, depth: u32) -> i32 {
    let stand = pos.evaluate();
    if depth == 0 || stand >= beta {
        return stand;
    }
    if stand > alpha {
        alpha = stand;
    }
    let board = pos.core().board();
    let mut caps: Vec<(i32, Move)> = pos
        .legal_moves()
        .into_iter()
        .filter(|mv| board.piece_on(mv.to()).is_some() || mv.is_en_passant())
        .map(|mv| {
            let victim = board.piece_on(mv.to()).map_or(100, |p| crate::policy::value_of(p.kind));
            (victim, mv)
        })
        .collect();
    caps.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, mv) in caps {
        let child = pos.play(mv);
        let score = -quiesce(&child, -beta, -alpha, depth - 1);
        if score >= beta {
            return score;
        }
        if score > alpha {
            alpha = score;
        }
    }
    alpha
}

/// Same value as [`quiesce`] (same move set, alpha-beta is order-independent
/// at a full window), on make/unmake with captures-only generation: no
/// position clones and no full legal-move lists.
pub fn quiesce_fast(pos: &mut Board, alpha: i32, beta: i32, depth: u32) -> i32 {
    let mut bufs: Vec<Vec<Move>> = (0..=depth).map(|_| Vec::with_capacity(32)).collect();
    qf(pos, alpha, beta, depth, &mut bufs, false)
}

/// [`quiesce_fast`] with pruning: captures that lose material by static
/// exchange (SEE < 0) are skipped, and so are captures that cannot lift the
/// score to alpha even if they win their SEE plus a 200 cp margin (delta).
pub fn quiesce_pruned(pos: &mut Board, alpha: i32, beta: i32, depth: u32) -> i32 {
    let mut bufs: Vec<Vec<Move>> = (0..=depth).map(|_| Vec::with_capacity(32)).collect();
    qf(pos, alpha, beta, depth, &mut bufs, true)
}

/// Quiescence nodes visited (profiling).
pub static Q_NODES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn qf(pos: &mut Board, mut alpha: i32, beta: i32, depth: u32, bufs: &mut [Vec<Move>], prune: bool) -> i32 {
    Q_NODES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let stand = pos.evaluate();
    if depth == 0 || stand >= beta {
        return stand;
    }
    if stand > alpha {
        alpha = stand;
    }
    let (mine, rest) = bufs.split_first_mut().unwrap();
    pos.captures_into(mine);
    let board = pos.core().board();
    let mut caps: Vec<(i32, Move)> = mine
        .iter()
        .filter(|mv| board.piece_on(mv.to()).is_some() || mv.is_en_passant())
        .map(|&mv| (board.piece_on(mv.to()).map_or(100, |p| value_of(p.kind)), mv))
        .filter(|&(_, mv)| {
            if !prune {
                return true;
            }
            let g = chesscore::see(board, mv);
            g >= 0 && stand + g + 200 > alpha
        })
        .collect();
    caps.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, mv) in caps {
        let undo = pos.make(mv);
        let score = -qf(pos, -beta, -alpha, depth - 1, rest, prune);
        pos.unmake(mv, undo);
        if score >= beta {
            return score;
        }
        if score > alpha {
            alpha = score;
        }
    }
    alpha
}

/// Material-only capture search (centipawns gained by the side to move from
/// here, >= 0 by stand-pat), with SEE and delta pruning; no NNUE calls. The
/// leaf value is then NNUE(leaf) + this gain: one network evaluation per leaf.
pub fn material_q(pos: &chesscore::Position, alpha: i32, beta: i32, depth: u32) -> i32 {
    material_search::<false>(pos, alpha, beta, depth, &mut NO_LINE.clone())
}

/// `material_q` over the full window, and the captures that earn the gain.
/// Every line is cut at `depth`, and a line may stop early where delta pruning
/// skipped a further capture; the moves given always sum to the gain.
pub fn material_line(pos: &chesscore::Position, depth: u32) -> (i32, Vec<Move>) {
    let (gain, line) = material_moves(pos, depth);
    (gain, line.into_iter().flatten().collect())
}

/// A line of captures, from the front on.
pub type Line = [Option<Move>; 16];
pub const NO_LINE: Line = [None; 16];

/// `material_line` without an allocation (`depth` at most 16).
pub fn material_moves(pos: &chesscore::Position, depth: u32) -> (i32, Line) {
    assert!(depth <= 16);
    let mut line = NO_LINE;
    let gain = material_search::<true>(pos, 0, 30_000, depth, &mut line);
    (gain, line)
}

/// Copies the 80-byte position for each move. A `LINE` is left in `line`
/// (untouched unless a capture raised alpha).
fn material_search<const LINE: bool>(pos: &chesscore::Position, alpha: i32, beta: i32, depth: u32, line: &mut Line) -> i32 {
    // a count for one search thread: load and store, not a locked add
    use std::sync::atomic::Ordering::Relaxed;
    Q_NODES.store(Q_NODES.load(Relaxed) + 1, Relaxed);
    // stand pat = 0 (no further gain); the gain so far is carried by the caller's window
    if depth == 0 || 0 >= beta {
        return 0;
    }
    let mut alpha = alpha.max(0);
    let board = pos.board();
    let moves = pos.capture_list();
    if moves.is_empty() {
        return alpha;
    }
    // The captures that can lift alpha, sorted downwards: best gain first,
    // equal gains by cheapest capturing piece, then by lowest from- and
    // to-square as the side to move sees the board. So the line found depends
    // neither on the order of generation nor on the colour. Entry: gain,
    // 7 - piece kind, 4095 - squares, index (promotions of one pawn to one
    // square differ in gain). 16 pieces give at most 128 captures.
    let flip = if pos.side_to_move() == chesscore::Color::Black { 56 } else { 0 };
    let mut caps = [0u64; 128];
    let mut n = 0;
    for (i, &mv) in moves.iter().enumerate() {
        let Some(victim) = chesscore::captured_kind(board, mv) else { continue };
        let gain = value_of(victim) + mv.promotion().map_or(0, |p| value_of(p) - 100);
        if gain + 200 <= alpha {
            continue;
        }
        let mut at = n;
        let squares = ((mv.from() ^ flip) as u64) << 6 | (mv.to() ^ flip) as u64;
        let kind = board.piece_on(mv.from()).map_or(0, |p| chesscore::position::kind_index(p.kind)) as u64;
        let entry = (gain as u64) << 24 | (7 - kind) << 20 | (4095 - squares) << 8 | i as u64;
        while at > 0 && caps[at - 1] < entry {
            caps[at] = caps[at - 1];
            at -= 1;
        }
        caps[at] = entry;
        n += 1;
    }
    let mut reply = NO_LINE;
    for &entry in &caps[..n] {
        let (gain, mv) = ((entry >> 24) as i32, moves[(entry & 255) as usize]);
        // looked at only when its turn comes: a cutoff before it saves the exchange
        if !chesscore::see_ge(board, mv, 0) {
            continue;
        }
        if LINE {
            reply = NO_LINE;
        }
        let score = gain - material_search::<LINE>(&pos.play(mv), gain - beta, gain - alpha, depth - 1, &mut reply);
        if score >= beta {
            return score;
        }
        if score > alpha {
            alpha = score;
            if LINE {
                line[0] = Some(mv);
                line[1..].copy_from_slice(&reply[..15]);
            }
        }
    }
    alpha
}

pub(crate) fn value_of(kind: chesscore::PieceType) -> i32 {
    match kind {
        chesscore::PieceType::Pawn => 100,
        chesscore::PieceType::Knight => 320,
        chesscore::PieceType::Bishop => 330,
        chesscore::PieceType::Rook => 500,
        chesscore::PieceType::Queen => 900,
        chesscore::PieceType::King => 0,
    }
}

impl<'a> crate::mcts::BatchEvaluator for NetBatch<'a> {
    fn evaluate_batch(&self, reqs: &[(&Board, &[Move])]) -> Vec<crate::mcts::EvalOut> {
        let boards: Vec<&Board> = reqs.iter().map(|r| r.0).collect();
        let outs = self.net.logits_batch(&boards);
        reqs.iter()
            .zip(outs)
            .map(|((board, moves), out)| {
                let logits = moves
                    .iter()
                    .map(|mv| out[mv.from() as usize] + out[N_OUT_HALF + mv.to() as usize])
                    .collect();
                let cp = if self.qdepth == 0 {
                    board.evaluate()
                } else {
                    quiesce(board, -30_000, 30_000, self.qdepth)
                } as f32;
                crate::mcts::EvalOut {
                    logits,
                    value: (cp / self.value_scale_cp).tanh(),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_layout_matches_spec() {
        let board = Board::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        let feats = features(&board);
        // White king e1 = sq 4: rel 0, kind 5 (King) -> 5*64 + 4 = 324.
        assert!(feats.contains(&324));
        // White pawn e2 = sq 12: kind 0 -> 12.
        assert!(feats.contains(&12));
        // Black king e8 = sq 60: rel 1 -> 384 + 5*64 + 60 = 764.
        assert!(feats.contains(&764));
    }

    #[test]
    fn load_rejects_bad_magic() {
        assert!(PolicyNet::from_bytes(b"nope").is_err());
    }

    /// A synthetic net with pseudo-random weights in the .rdpol layout.
    fn synthetic_net() -> PolicyNet {
        let mut data = Vec::new();
        data.extend_from_slice(MAGIC);
        for v in [N_IN as u32, N_HIDDEN as u32, N_OUT as u32] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..(2 * N_HIDDEN + 2 * N_OUT) {
            let x = (next() % 1000) as f32 / 1000.0 * 0.02 - 0.01;
            data.extend_from_slice(&x.to_le_bytes());
        }
        for _ in 0..(N_HIDDEN * N_IN + N_OUT * N_HIDDEN) {
            data.push((next() % 255) as u8);
        }
        PolicyNet::from_bytes(&data).unwrap()
    }

    #[test]
    fn batch_logits_are_bit_identical_to_scalar() {
        let net = synthetic_net();
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "6k1/5ppp/8/8/8/8/5PPP/R5K1 b - - 0 1",
            "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
        ];
        // 20 boards: more than one group of LANES, and a partial last group.
        let boards: Vec<Board> = (0..20)
            .map(|i| Board::from_fen(fens[i % fens.len()]).unwrap())
            .collect();
        let refs: Vec<&Board> = boards.iter().collect();
        let batch = net.logits_batch(&refs);
        assert_eq!(batch.len(), boards.len());
        for (b, got) in boards.iter().zip(&batch) {
            let want = net.logits(b);
            for (a, c) in want.iter().zip(got) {
                assert_eq!(a.to_bits(), c.to_bits());
            }
        }
    }

    /// Throughput of scalar vs batched inference. Run with
    /// `cargo test --release -- --ignored --nocapture bench_`.
    #[test]
    #[ignore]
    fn bench_batch_vs_scalar() {
        use std::time::Instant;
        let net = synthetic_net();
        let fen = "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
        let boards: Vec<Board> = (0..LANES * 64).map(|_| Board::from_fen(fen).unwrap()).collect();
        let reps = 20;
        let t = Instant::now();
        let mut sink = 0f32;
        for _ in 0..reps {
            for b in &boards {
                sink += net.logits(b)[0];
            }
        }
        let scalar = (reps * boards.len()) as f64 / t.elapsed().as_secs_f64();
        let t = Instant::now();
        for _ in 0..reps {
            let refs: Vec<&Board> = boards.iter().collect();
            sink += net.logits_batch(&refs)[0][0];
        }
        let batch = (reps * boards.len()) as f64 / t.elapsed().as_secs_f64();
        println!("scalar {scalar:.0} pos/s, batch {batch:.0} pos/s, x{:.2} (sink {sink})", batch / scalar);
    }
}
