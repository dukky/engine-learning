//! NNUE evaluation: a neural network scores the position.
//!
//! NNUE ("Efficiently Updatable Neural Network") is still a black box at
//! heart: we feed it a list of piece-square features and it returns a score.
//! The trick that makes it fast is the **incremental accumulator**.  Each
//! perspective has a vector of `H` numbers:
//!
//!   `acc[perspective] = ft_b + sum of ft_w[feature] for every piece`
//!
//! Moving a piece removes its old feature row and adds its new one, so a
//! search node only does a couple of vector additions instead of rebuilding
//! the whole accumulator.  Only a king move that crosses a king-bucket
//! boundary (or the mirror line) changes the feature numbers of every piece
//! for that perspective, and then we refresh that perspective from scratch.
//!
//! The net file (embedded in the binary) comes from the main engine and has
//! this layout, all little-endian `i16`, no header:
//!
//!   feature weights: 16 king buckets * 768 features * H
//!   feature biases:  H
//!   output weights:  8 piece-count buckets * 2 perspectives * H
//!   output biases:   8
//!   head, per output bucket:  W1 (32 * H), b1 (32), W2 (32 * 32),
//!                             b2 (32), W3 (32), b3 (1)
//!
//! Evaluation is a linear SCReLU dot product plus a small `32 -> 32 -> 1`
//! head.  The head is only ~400k weights and combines pairwise products of
//! accumulator halves, which adds nonlinearity without making the
//! incremental part expensive.

use std::sync::OnceLock;

use crate::types::{Color, Piece, PieceKind};

/// Number of features for one perspective inside one king bucket.
pub const INPUTS: usize = 768;
/// Size of each accumulator vector.
pub const H: usize = 1536;
/// King buckets in the active net layout (`kb16m`).
const KB: usize = 16;
/// Output buckets, selected by how many pieces are on the board.
const BUCKETS: usize = 8;

const QA: i32 = 255;
const QB: i32 = 64;
const SCALE: i32 = 400;
const EVAL_LIMIT: i32 = 20_000;

const H1: usize = 32;
const H2: usize = 32;
const HALF: usize = H / 2;
const N_IN: usize = H;
const CHUNKS: usize = N_IN / 4;
const HEAD_Q: f32 = 8192.0;
const Z1_DIV: f32 = 65025.0 / 512.0 * 64.0;

const NET_BYTES: usize = (KB * INPUTS * H
    + H
    + BUCKETS * 2 * H
    + BUCKETS
    + BUCKETS * (H1 * N_IN + H1 + H2 * H1 + H2 + H2 + 1))
    * 2;

const EMBEDDED_NET: &[u8] = include_bytes!("../net/nnue.bin");

/// King-square bucket table `kb16m`, with horizontal mirroring.
/// `mirrored([a,b,c,d, ...])` fills each rank's a-d half and copies it to
/// e-h in reverse, so files a and h share a bucket, b and g, and so on.
const fn mirrored(half: [u8; 32]) -> [u8; 64] {
    let mut table = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        let r = i / 4;
        let f = i % 4;
        table[r * 8 + f] = half[i];
        table[r * 8 + 7 - f] = half[i];
        i += 1;
    }
    table
}

#[rustfmt::skip]
const KING_BUCKETS: [u8; 64] = mirrored([
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  8,  9,  9,
    10, 10, 11, 11,
    12, 12, 13, 13,
    14, 14, 14, 14,
    15, 15, 15, 15,
    15, 15, 15, 15,
]);

/// Feature block and mirror flag for one perspective's king.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KingCtx {
    pub base: usize,
    pub flip: u8,
}

/// Perspective-relative king square: flip the board for Black, then mirror
/// the files when the king is on the e-h half.
pub fn king_ctx(persp: Color, king_sq: u8) -> KingCtx {
    let s = if persp == Color::White { king_sq } else { king_sq ^ 56 };
    let flip = if s & 7 >= 4 { 7 } else { 0 };
    KingCtx {
        base: KING_BUCKETS[s as usize] as usize * INPUTS,
        flip,
    }
}

/// Feature number of piece `p` on `sq` for perspective `persp`.
///
/// The first 384 features are our own pieces (pawn..king), the next 384
/// are the opponent's.  Squares are seen from the perspective's side
/// (Black flips ranks), XOR with 7 mirrors files for kings on e-h.
pub fn feature(persp: Color, p: Piece, sq: u8, ctx: KingCtx) -> usize {
    let side = if p.color == persp { 0 } else { 384 };
    let s = if persp == Color::White { sq } else { sq ^ 56 };
    ctx.base + side + p.kind.index() * 64 + (s ^ ctx.flip) as usize
}

pub(crate) struct Network {
    /// Feature-major: feature `f`'s row is `ft_w[f*H .. (f+1)*H]`.
    ft_w: Vec<i16>,
    ft_b: [i16; H],
    /// Bucket-major, side-to-move half first: `out_w[b*2H .. b*2H + 2H]`.
    out_w: Vec<i16>,
    out_b: [i16; BUCKETS],
    /// Head L1 stored chunk-major: `w1[(b*CHUNKS + c)*H1*4 + k*4 + j]`.
    /// Values are the file's `W1q` (i8, already multiplied by 64).
    head_w1: Vec<i8>,
    head_b1: Vec<f32>,
    /// Transposed: `w2[(b*H1 + k)*H2 + m]` = file's `W2[m][k]`.
    head_w2: Vec<f32>,
    head_b2: Vec<f32>,
    head_w3: Vec<f32>,
    head_b3: [f32; BUCKETS],
}

fn quantize_w1(v: i32) -> i8 {
    // File stores W1 * 8192; head inference wants round(W1 * 64) = v / 128.
    let q = if v >= 0 { (v + 64) / 128 } else { (v - 64) / 128 };
    q.clamp(-127, 127) as i8
}

impl Network {
    fn from_embedded() -> Network {
        assert_eq!(EMBEDDED_NET.len(), NET_BYTES, "embedded NNUE net has wrong size");
        let mut words = EMBEDDED_NET
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]));

        let mut ft_w = Vec::with_capacity(KB * INPUTS * H);
        for _ in 0..KB * INPUTS * H {
            ft_w.push(words.next().unwrap());
        }
        let mut ft_b = [0i16; H];
        for v in ft_b.iter_mut() {
            *v = words.next().unwrap();
        }
        let mut out_w = Vec::with_capacity(BUCKETS * 2 * H);
        for _ in 0..BUCKETS * 2 * H {
            out_w.push(words.next().unwrap());
        }
        let mut out_b = [0i16; BUCKETS];
        for v in out_b.iter_mut() {
            *v = words.next().unwrap();
        }

        let mut head_w1 = vec![0i8; BUCKETS * CHUNKS * H1 * 4];
        let mut head_b1 = vec![0f32; BUCKETS * H1];
        let mut head_w2 = vec![0f32; BUCKETS * H1 * H2];
        let mut head_b2 = vec![0f32; BUCKETS * H2];
        let mut head_w3 = vec![0f32; BUCKETS * H2];
        let mut head_b3 = [0f32; BUCKETS];

        for b in 0..BUCKETS {
            for k in 0..H1 {
                for i in 0..N_IN {
                    let q = quantize_w1(words.next().unwrap() as i32);
                    let c = i / 4;
                    let j = i % 4;
                    head_w1[((b * CHUNKS + c) * H1 + k) * 4 + j] = q;
                }
            }
            for k in 0..H1 {
                head_b1[b * H1 + k] = words.next().unwrap() as f32 / HEAD_Q;
            }
            for m in 0..H2 {
                for k in 0..H1 {
                    head_w2[(b * H1 + k) * H2 + m] = words.next().unwrap() as f32 / HEAD_Q;
                }
            }
            for m in 0..H2 {
                head_b2[b * H2 + m] = words.next().unwrap() as f32 / HEAD_Q;
            }
            for m in 0..H2 {
                head_w3[b * H2 + m] = words.next().unwrap() as f32 / HEAD_Q;
            }
            head_b3[b] = words.next().unwrap() as f32 / HEAD_Q;
        }
        assert!(words.next().is_none(), "trailing bytes in embedded NNUE net");

        Network {
            ft_w,
            ft_b,
            out_w,
            out_b,
            head_w1,
            head_b1,
            head_w2,
            head_b2,
            head_w3,
            head_b3,
        }
    }

    #[inline]
    fn row(&self, feature: usize) -> &[i16] {
        &self.ft_w[feature * H..(feature + 1) * H]
    }
}

/// The embedded network, parsed once on first use.
pub fn net() -> &'static Network {
    static NET: OnceLock<Network> = OnceLock::new();
    NET.get_or_init(Network::from_embedded)
}

/// Add or subtract one piece's feature row from a perspective accumulator.
#[inline]
pub fn apply_piece(
    acc: &mut [i16; H],
    persp: Color,
    color: Color,
    kind: PieceKind,
    sq: u8,
    ctx: KingCtx,
    add: bool,
) {
    let p = Piece::new(color, kind);
    let f = feature(persp, p, sq, ctx);
    let row = net().row(f);
    if add {
        for (a, &w) in acc.iter_mut().zip(row) {
            *a = a.wrapping_add(w);
        }
    } else {
        for (a, &w) in acc.iter_mut().zip(row) {
            *a = a.wrapping_sub(w);
        }
    }
}

/// Build one perspective's accumulator from scratch from the piece
/// bitboards and that perspective's king square.
pub fn refresh_perspective(
    pieces: &[[u64; 6]; 2],
    king_sq: u8,
    persp: Color,
) -> [i16; H] {
    let net = net();
    let ctx = king_ctx(persp, king_sq);
    let mut acc = net.ft_b;
    for color in [Color::White, Color::Black] {
        for kind in [
            PieceKind::Pawn,
            PieceKind::Knight,
            PieceKind::Bishop,
            PieceKind::Rook,
            PieceKind::Queen,
            PieceKind::King,
        ] {
            let mut bits = pieces[color.index()][kind.index()];
            while bits != 0 {
                let sq = crate::bitboard::pop_lsb(&mut bits);
                let f = feature(persp, Piece::new(color, kind), sq, ctx);
                let row = net.row(f);
                for (a, &w) in acc.iter_mut().zip(row) {
                    *a = a.wrapping_add(w);
                }
            }
        }
    }
    acc
}

impl Network {
    /// The small nonlinear head.  `x` holds the pairwise SCReLU inputs:
    /// first the side-to-move's 768 values, then the opponent's.
    fn head_forward(&self, b: usize, x: &[u8; N_IN]) -> f32 {
        // Find nonzero 4-byte chunks: most accumulator outputs are zero, so
        // skipping them makes L1 several times cheaper.
        let mut nnz = [0u16; CHUNKS];
        let mut n = 0usize;
        for c in 0..CHUNKS {
            let i = c * 4;
            if x[i] | x[i + 1] | x[i + 2] | x[i + 3] != 0 {
                nnz[n] = c as u16;
                n += 1;
            }
        }

        let mut sums = [0i32; H1];
        for &cc in &nnz[..n] {
            let c = cc as usize;
            let base = (b * CHUNKS + c) * H1 * 4;
            let xi = c * 4;
            let (x0, x1, x2, x3) = (
                x[xi] as i32,
                x[xi + 1] as i32,
                x[xi + 2] as i32,
                x[xi + 3] as i32,
            );
            for k in 0..H1 {
                let w = base + k * 4;
                sums[k] += x0 * self.head_w1[w] as i32
                    + x1 * self.head_w1[w + 1] as i32
                    + x2 * self.head_w1[w + 2] as i32
                    + x3 * self.head_w1[w + 3] as i32;
            }
        }

        let mut z1 = [0f32; H1];
        for k in 0..H1 {
            z1[k] = sums[k] as f32 * (1.0 / Z1_DIV) + self.head_b1[b * H1 + k];
        }

        let mut z2 = [0f32; H2];
        z2.copy_from_slice(&self.head_b2[b * H2..(b + 1) * H2]);
        for k in 0..H1 {
            let c = z1[k].clamp(0.0, 1.0);
            let u = c * c;
            let w2 = &self.head_w2[(b * H1 + k) * H2..(b * H1 + k + 1) * H2];
            for m in 0..H2 {
                z2[m] += w2[m] * u;
            }
        }

        let mut t = [0f32; H2];
        for m in 0..H2 {
            let c = z2[m].clamp(0.0, 1.0);
            t[m] = self.head_w3[b * H2 + m] * (c * c);
        }
        // Fixed pairwise tree sum, matching the main engine's head exactly.
        let mut width = H2 / 2;
        while width > 0 {
            for m in 0..width {
                t[m] += t[m + width];
            }
            width /= 2;
        }
        self.head_b3[b] + t[0]
    }
}

#[inline]
fn bucket(pieces: u32) -> usize {
    ((pieces.saturating_sub(2) as usize * BUCKETS) / 32).min(BUCKETS - 1)
}

/// Score the position from the side-to-move's point of view, in the net's
/// units (roughly centipawns before the search's usual `/ 2` scaling).
pub fn evaluate(acc: &[[i16; H]; 2], stm: Color, pieces: u32) -> i32 {
    let net = net();
    let (us, them) = match stm {
        Color::White => (&acc[0], &acc[1]),
        Color::Black => (&acc[1], &acc[0]),
    };
    let b = bucket(pieces);

    // Linear SCReLU output: clamp each accumulator value to 0..255, square
    // it, and dot with the output weights.
    let ow = &net.out_w[b * 2 * H..(b + 1) * 2 * H];
    let mut sum = 0i64;
    for i in 0..H {
        let cu = (us[i] as i32).clamp(0, QA) as i64;
        let ct = (them[i] as i32).clamp(0, QA) as i64;
        sum += cu * cu * ow[i] as i64;
        sum += ct * ct * ow[H + i] as i64;
    }

    // Pairwise inputs for the head: half the accumulator is multiplied
    // with the other half, clamped and scaled to 0..127.
    let mut x = [0u8; N_IN];
    for i in 0..HALF {
        let a = (us[i] as i32).clamp(0, QA);
        let c = (us[i + HALF] as i32).clamp(0, QA);
        x[i] = ((a * c + 256) >> 9) as u8;
        let a = (them[i] as i32).clamp(0, QA);
        let c = (them[i + HALF] as i32).clamp(0, QA);
        x[HALF + i] = ((a * c + 256) >> 9) as u8;
    }
    let head = net.head_forward(b, &x);

    let lin = (sum / QA as i64 + net.out_b[b] as i64) as f64 / (QA * QB) as f64;
    let raw = (lin + head as f64) * SCALE as f64;
    raw.round().clamp(-EVAL_LIMIT as f64, EVAL_LIMIT as f64) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_net_loads() {
        let n = net();
        assert_eq!(n.ft_w.len(), KB * INPUTS * H);
        assert_eq!(n.out_w.len(), BUCKETS * 2 * H);
    }

    #[test]
    fn king_contexts_match_layout() {
        assert_eq!(
            king_ctx(Color::White, 14),
            KingCtx { base: 5 * INPUTS, flip: 7 }
        );
        assert_eq!(
            king_ctx(Color::Black, 43),
            KingCtx { base: 9 * INPUTS, flip: 0 }
        );
        assert_eq!(
            king_ctx(Color::Black, 7),
            KingCtx { base: 15 * INPUTS, flip: 7 }
        );
    }

    #[test]
    fn features_are_in_range() {
        for persp in [Color::White, Color::Black] {
            for ksq in 0..64 {
                let ctx = king_ctx(persp, ksq);
                for color in [Color::White, Color::Black] {
                    for kind in [
                        PieceKind::Pawn,
                        PieceKind::Knight,
                        PieceKind::Bishop,
                        PieceKind::Rook,
                        PieceKind::Queen,
                        PieceKind::King,
                    ] {
                        for sq in 0..64 {
                            let f = feature(persp, Piece::new(color, kind), sq, ctx);
                            assert!(f < KB * INPUTS);
                        }
                    }
                }
            }
        }
    }
}
