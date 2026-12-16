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

use v0_engine::board::Board;
use v0_engine::types::Move;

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
    let mut out = Vec::with_capacity(32);
    for (sq, cell) in board.squares.iter().enumerate() {
        if let Some(piece) = cell {
            let rel = if piece.color == board.side_to_move {
                0usize
            } else {
                1usize
            };
            let idx = rel * 384 + piece.kind.index() * 64 + sq;
            out.push(idx);
        }
    }
    out
}

pub struct PolicyNet {
    pub s1: Vec<f32>,
    pub b1: Vec<f32>,
    pub s2: Vec<f32>,
    pub b2: Vec<f32>,
    pub w1: Vec<i8>,
    pub w2: Vec<i8>,
}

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
        Ok(PolicyNet {
            s1,
            b1,
            s2,
            b2,
            w1,
            w2,
        })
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
            .map(|mv| out[mv.from as usize] + out[N_OUT_HALF + mv.to as usize])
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
}

impl<'a> NetEvaluator<'a> {
    pub fn new(net: &'a PolicyNet) -> Self {
        NetEvaluator {
            net,
            value_scale_cp: 400.0,
        }
    }
}

impl<'a> Evaluator for NetEvaluator<'a> {
    fn evaluate(&self, board: &Board, moves: &[Move]) -> EvalOut {
        let logits = self.net.move_scores(board, moves);
        let cp = board.evaluate() as f32;
        EvalOut {
            logits,
            value: (cp / self.value_scale_cp).tanh(),
        }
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
}
