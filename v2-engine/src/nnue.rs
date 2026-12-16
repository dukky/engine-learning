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
//! v2 keeps v1's net and exact integer arithmetic, but the hot loops are
//! written with SIMD:
//!
//!   * accumulator updates and refreshes (NEON, AVX2, AVX-512)
//!   * the linear SCReLU dot product
//!   * the pairwise input for the small head
//!   * the head's sparse `32`-neuron first layer
//!
//! The x86 paths are selected at runtime, so the same binary runs on an old
//! x86-64 CPU (scalar), an AVX2 machine, or an AVX-512/VNNI machine.  On
//! aarch64 NEON is always present; DotProd is detected for the head.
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

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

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

/// Head input order, copied from the main engine's `nnue_layout.rs`.
///
/// Reordering both halves of the head input, and the matching W1 columns,
/// leaves every dot product unchanged.  It groups pair products that tend to
/// activate together, so the sparse first layer skips more zero chunks.
#[rustfmt::skip]
const ORDER: [usize; HALF] = [
    722, 380, 190, 108, 731, 121, 127, 491, 479, 305, 736, 531, 206, 462, 38, 39, 683, 348, 241, 685,
    427, 1, 212, 349, 9, 663, 143, 139, 14, 171, 174, 133, 284, 25, 197, 302, 148, 215, 364, 689,
    713, 162, 12, 499, 735, 592, 542, 401, 155, 595, 488, 645, 274, 681, 581, 187, 57, 588, 707, 458,
    644, 390, 754, 310, 671, 482, 626, 601, 56, 298, 720, 765, 135, 544, 41, 342, 518, 2, 260, 22,
    535, 34, 726, 128, 586, 496, 334, 523, 153, 410, 323, 208, 552, 122, 266, 596, 606, 557, 489, 585,
    486, 452, 710, 376, 331, 152, 718, 69, 15, 526, 408, 522, 668, 679, 335, 533, 85, 92, 665, 194,
    21, 642, 303, 536, 168, 192, 655, 116, 89, 572, 340, 265, 178, 156, 213, 29, 350, 758, 81, 180,
    312, 262, 43, 17, 242, 154, 170, 115, 695, 112, 696, 549, 386, 129, 8, 528, 741, 0, 558, 30,
    163, 16, 455, 224, 199, 438, 76, 136, 201, 593, 344, 60, 393, 316, 534, 589, 295, 48, 293, 366,
    442, 417, 660, 559, 144, 627, 761, 711, 61, 96, 515, 460, 545, 285, 102, 304, 766, 252, 756, 740,
    617, 687, 369, 755, 53, 246, 113, 546, 339, 471, 578, 449, 700, 416, 636, 300, 345, 576, 504, 336,
    253, 508, 403, 610, 6, 497, 516, 564, 620, 580, 532, 166, 244, 688, 290, 474, 749, 62, 273, 605,
    640, 250, 226, 459, 759, 562, 492, 355, 261, 415, 651, 763, 359, 721, 487, 280, 140, 728, 150, 678,
    161, 195, 615, 757, 424, 467, 327, 324, 234, 341, 411, 289, 641, 151, 287, 198, 725, 433, 351, 702,
    131, 220, 466, 74, 744, 118, 248, 259, 78, 609, 104, 628, 318, 185, 712, 363, 326, 352, 727, 556,
    237, 676, 225, 79, 84, 4, 42, 566, 282, 117, 95, 202, 182, 426, 292, 603, 82, 495, 315, 470,
    625, 337, 395, 425, 443, 142, 177, 65, 446, 555, 205, 616, 176, 493, 396, 717, 483, 332, 91, 251,
    236, 704, 98, 126, 83, 519, 288, 674, 703, 565, 362, 629, 656, 432, 481, 751, 419, 338, 167, 329,
    613, 692, 18, 594, 429, 230, 124, 575, 716, 123, 267, 94, 299, 319, 239, 582, 739, 35, 465, 569,
    378, 748, 229, 33, 3, 705, 732, 247, 498, 277, 537, 478, 28, 730, 398, 157, 412, 308, 297, 630,
    402, 125, 469, 223, 159, 399, 240, 494, 107, 715, 444, 422, 513, 441, 311, 313, 100, 7, 436, 734,
    238, 529, 317, 210, 669, 664, 59, 71, 258, 169, 619, 650, 353, 245, 503, 577, 686, 510, 50, 44,
    659, 525, 146, 461, 507, 646, 196, 738, 216, 591, 501, 360, 51, 24, 181, 602, 64, 764, 709, 291,
    347, 382, 540, 373, 553, 590, 232, 281, 368, 26, 149, 328, 453, 387, 255, 164, 183, 543, 742, 23,
    138, 435, 58, 400, 86, 278, 662, 673, 635, 632, 106, 330, 608, 420, 752, 109, 160, 584, 296, 189,
    307, 214, 322, 31, 547, 385, 249, 440, 476, 243, 66, 367, 428, 314, 472, 475, 256, 439, 325, 454,
    105, 268, 36, 548, 600, 477, 701, 405, 500, 309, 675, 431, 73, 132, 204, 587, 37, 743, 346, 233,
    714, 343, 598, 767, 624, 219, 175, 413, 75, 375, 599, 99, 40, 697, 418, 541, 456, 573, 279, 111,
    647, 254, 517, 658, 200, 97, 694, 554, 184, 270, 505, 55, 450, 623, 670, 301, 70, 68, 611, 698,
    63, 648, 119, 77, 158, 32, 506, 484, 397, 320, 5, 188, 54, 286, 568, 414, 691, 457, 19, 130,
    653, 520, 90, 680, 560, 172, 561, 485, 46, 72, 45, 747, 222, 356, 20, 361, 52, 684, 667, 370,
    607, 657, 652, 173, 719, 231, 737, 464, 101, 227, 283, 672, 80, 639, 447, 165, 666, 88, 654, 269,
    631, 637, 463, 579, 47, 272, 357, 612, 388, 394, 406, 407, 147, 217, 618, 49, 480, 514, 521, 530,
    468, 145, 228, 571, 354, 723, 502, 10, 11, 13, 27, 67, 87, 93, 103, 110, 114, 120, 134, 137,
    141, 179, 186, 191, 193, 203, 207, 209, 211, 218, 221, 235, 257, 263, 264, 271, 275, 276, 294, 306,
    321, 333, 358, 365, 371, 372, 374, 377, 379, 381, 383, 384, 389, 391, 392, 404, 409, 421, 423, 430,
    434, 437, 445, 448, 451, 473, 490, 509, 511, 512, 524, 527, 538, 539, 550, 551, 563, 567, 570, 574,
    583, 597, 604, 614, 621, 622, 633, 634, 638, 643, 649, 661, 677, 682, 690, 693, 699, 706, 708, 724,
    729, 733, 745, 746, 750, 753, 760, 762,
];

const _: () = {
    let mut seen = [false; ORDER.len()];
    let mut i = 0;
    while i < ORDER.len() {
        assert!(!seen[ORDER[i]]);
        seen[ORDER[i]] = true;
        i += 1;
    }
};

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
    /// True when every output weight fits the `|w| <= 127` SIMD dot bound.
    small_out: bool,
    /// Head L1 stored chunk-major, in `ORDER` space:
    /// `w1[(b*CHUNKS + c)*H1*4 + k*4 + j]`.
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

/// Apply `ORDER` to the W1 columns, matching `ordered_head_inputs`.
fn reorder_head_w1(w: &mut [i8]) {
    let old = w.to_vec();
    for b in 0..BUCKETS {
        for half in 0..2 {
            for dst in 0..HALF {
                let dst = half * HALF + dst;
                let src = half * HALF + ORDER[dst % HALF];
                let (dc, dj) = (dst / 4, dst % 4);
                let (sc, sj) = (src / 4, src % 4);
                for k in 0..H1 {
                    let dst_i = ((b * CHUNKS + dc) * H1 + k) * 4 + dj;
                    let src_i = ((b * CHUNKS + sc) * H1 + k) * 4 + sj;
                    w[dst_i] = old[src_i];
                }
            }
        }
    }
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
        let small_out = out_w.iter().all(|&w| (-127..=127).contains(&(w as i32)));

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

        reorder_head_w1(&mut head_w1);

        Network {
            ft_w,
            ft_b,
            out_w,
            out_b,
            small_out,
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

#[allow(dead_code)]
#[inline]
fn apply_row_scalar(acc: &mut [i16; H], row: &[i16], add: bool) {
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

#[cfg(target_arch = "aarch64")]
unsafe fn apply_row_neon(acc: &mut [i16; H], row: &[i16], add: bool) {
    // SAFETY: H is a multiple of 32, and both slices cover H i16s.
    unsafe {
        let p = acc.as_mut_ptr();
        let r = row.as_ptr();
        let mut i = 0;
        while i < H {
            let a = vld1q_s16_x4(p.add(i));
            let b = vld1q_s16_x4(r.add(i));
            let v0 = if add { vaddq_s16(a.0, b.0) } else { vsubq_s16(a.0, b.0) };
            let v1 = if add { vaddq_s16(a.1, b.1) } else { vsubq_s16(a.1, b.1) };
            let v2 = if add { vaddq_s16(a.2, b.2) } else { vsubq_s16(a.2, b.2) };
            let v3 = if add { vaddq_s16(a.3, b.3) } else { vsubq_s16(a.3, b.3) };
            vst1q_s16_x4(p.add(i), int16x8x4_t(v0, v1, v2, v3));
            i += 32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_row_avx2(acc: &mut [i16; H], row: &[i16], add: bool) {
    // SAFETY: H is a multiple of 16, and both slices cover H i16s.
    unsafe {
        let p = acc.as_mut_ptr();
        let r = row.as_ptr();
        let mut i = 0;
        while i < H {
            let a = _mm256_loadu_si256(p.add(i) as *const __m256i);
            let b = _mm256_loadu_si256(r.add(i) as *const __m256i);
            let v = if add { _mm256_add_epi16(a, b) } else { _mm256_sub_epi16(a, b) };
            _mm256_storeu_si256(p.add(i) as *mut __m256i, v);
            i += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn apply_row_avx512(acc: &mut [i16; H], row: &[i16], add: bool) {
    // SAFETY: H is a multiple of 32, and both slices cover H i16s.
    unsafe {
        let p = acc.as_mut_ptr();
        let r = row.as_ptr();
        let mut i = 0;
        while i < H {
            let a = _mm512_loadu_si512(p.add(i) as *const __m512i);
            let b = _mm512_loadu_si512(r.add(i) as *const __m512i);
            let v = if add { _mm512_add_epi16(a, b) } else { _mm512_sub_epi16(a, b) };
            _mm512_storeu_si512(p.add(i) as *mut __m512i, v);
            i += 32;
        }
    }
}

#[inline]
fn apply_row(acc: &mut [i16; H], row: &[i16], add: bool) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { apply_row_neon(acc, row, add) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_enabled() {
            // SAFETY: AVX-512F/BW detected at runtime.
            unsafe { apply_row_avx512(acc, row, add) };
        } else if avx2_enabled() {
            // SAFETY: AVX2 detected at runtime.
            unsafe { apply_row_avx2(acc, row, add) };
        } else {
            apply_row_scalar(acc, row, add);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        apply_row_scalar(acc, row, add);
    }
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
    apply_row(acc, row, add);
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
                apply_row(&mut acc, net.row(f), true);
            }
        }
    }
    acc
}

// ---------------------------------------------------------------------------
// Runtime SIMD selection
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_enabled() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx512_enabled() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn avxvnni_enabled() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni")
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx512vnni_enabled() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vnni")
    })
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn dotprod_enabled() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

/// Which NNUE kernel set this process uses (for logs and CI).
pub fn simd_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512vnni_enabled() {
            "avx512vnni"
        } else if avx512_enabled() {
            "avx512bw"
        } else if avxvnni_enabled() {
            "avxvnni"
        } else if avx2_enabled() {
            "avx2"
        } else {
            "scalar"
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if dotprod_enabled() {
            "neon+dotprod"
        } else {
            "neon"
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "scalar"
    }
}

// ---------------------------------------------------------------------------
// SCReLU dot product
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[inline]
fn screlu_dot_scalar(acc: &[i16; H], w: &[i16]) -> i64 {
    let mut sum = 0i64;
    for i in 0..H {
        let c = (acc[i] as i32).clamp(0, QA);
        sum += (c * w[i] as i32 * c) as i64;
    }
    sum
}

/// Exact for any i16 weights; used only if the net ever stops being
/// `small_out` (the current net has `|out_w| <= 127`).
#[allow(dead_code)]
fn screlu_dot_wide_scalar(acc: &[i16; H], w: &[i16]) -> i64 {
    let mut sum = 0i64;
    for i in 0..H {
        let c = (acc[i] as i32).clamp(0, QA) as i64;
        sum += c * c * w[i] as i64;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn screlu_dot_neon(acc: &[i16; H], w: &[i16]) -> i64 {
    // SAFETY: H is a multiple of 32; all loads are in bounds.
    unsafe {
        let zero = vdupq_n_s16(0);
        let qa = vdupq_n_s16(QA as i16);
        let mut s = [vdupq_n_s32(0); 8];
        let mut i = 0;
        while i < H {
            for j in 0..4 {
                let c = vminq_s16(vmaxq_s16(vld1q_s16(acc.as_ptr().add(i + 8 * j)), zero), qa);
                let cw = vmulq_s16(c, vld1q_s16(w.as_ptr().add(i + 8 * j)));
                s[2 * j] = vmlal_s16(s[2 * j], vget_low_s16(cw), vget_low_s16(c));
                s[2 * j + 1] = vmlal_high_s16(s[2 * j + 1], cw, c);
            }
            i += 32;
        }
        s.iter().map(|&x| vaddlvq_s32(x)).sum()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn screlu_dot_avx2(acc: &[i16; H], w: &[i16]) -> i64 {
    // SAFETY: H is a multiple of 16; all loads are in bounds.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        let mut sum = _mm256_setzero_si256();
        let mut i = 0;
        while i < H {
            let a = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
            let c = _mm256_min_epi16(_mm256_max_epi16(a, zero), qa);
            let wv = _mm256_loadu_si256(w.as_ptr().add(i) as *const __m256i);
            let cw = _mm256_mullo_epi16(c, wv);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(cw, c));
            i += 16;
        }
        // Each i32 lane holds H/8 products; reduce in i64.
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, sum);
        lanes.iter().map(|&x| x as i64).sum()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn screlu_dot_avx512(acc: &[i16; H], w: &[i16]) -> i64 {
    // SAFETY: H is a multiple of 64; all loads are in bounds.
    unsafe {
        let zero = _mm512_setzero_si512();
        let qa = _mm512_set1_epi16(QA as i16);
        let mut s0 = _mm512_setzero_si512();
        let mut s1 = _mm512_setzero_si512();
        let mut i = 0;
        while i < H {
            let a0 = _mm512_loadu_si512(acc.as_ptr().add(i) as *const __m512i);
            let a1 = _mm512_loadu_si512(acc.as_ptr().add(i + 32) as *const __m512i);
            let c0 = _mm512_min_epi16(_mm512_max_epi16(a0, zero), qa);
            let c1 = _mm512_min_epi16(_mm512_max_epi16(a1, zero), qa);
            let w0 = _mm512_loadu_si512(w.as_ptr().add(i) as *const __m512i);
            let w1 = _mm512_loadu_si512(w.as_ptr().add(i + 32) as *const __m512i);
            s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(_mm512_mullo_epi16(c0, w0), c0));
            s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(_mm512_mullo_epi16(c1, w1), c1));
            i += 64;
        }
        let s = _mm512_add_epi32(s0, s1);
        let lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(s));
        let hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(s));
        _mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi))
    }
}

#[inline]
fn screlu_dot(acc: &[i16; H], w: &[i16]) -> i64 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { screlu_dot_neon(acc, w) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_enabled() {
            // SAFETY: AVX-512F/BW detected at runtime.
            unsafe { screlu_dot_avx512(acc, w) }
        } else if avx2_enabled() {
            // SAFETY: AVX2 detected at runtime.
            unsafe { screlu_dot_avx2(acc, w) }
        } else {
            screlu_dot_scalar(acc, w)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        screlu_dot_scalar(acc, w)
    }
}

// ---------------------------------------------------------------------------
// Pairwise head inputs
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[inline]
fn pairwise_scalar(us: &[i16; H], them: &[i16; H], x: &mut [u8; N_IN]) {
    for i in 0..HALF {
        let a = (us[i] as i32).clamp(0, QA);
        let c = (us[i + HALF] as i32).clamp(0, QA);
        x[i] = ((a * c + 256) >> 9) as u8;
        let a = (them[i] as i32).clamp(0, QA);
        let c = (them[i + HALF] as i32).clamp(0, QA);
        x[HALF + i] = ((a * c + 256) >> 9) as u8;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn pairwise_neon(us: &[i16; H], them: &[i16; H], x: &mut [u8; N_IN]) {
    // SAFETY: HALF is a multiple of 16; all loads/stores are in bounds.
    unsafe {
        let zero = vdupq_n_s16(0);
        let qa = vdupq_n_s16(QA as i16);
        let mut i = 0;
        while i < HALF {
            let a0 = vminq_s16(vmaxq_s16(vld1q_s16(us.as_ptr().add(i)), zero), qa);
            let a1 = vminq_s16(vmaxq_s16(vld1q_s16(us.as_ptr().add(i + 8)), zero), qa);
            let b0 = vminq_s16(vmaxq_s16(vld1q_s16(us.as_ptr().add(i + HALF)), zero), qa);
            let b1 = vminq_s16(vmaxq_s16(vld1q_s16(us.as_ptr().add(i + HALF + 8)), zero), qa);
            let a = vcombine_u8(vqmovun_s16(a0), vqmovun_s16(a1));
            let b = vcombine_u8(vqmovun_s16(b0), vqmovun_s16(b1));
            let lo = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vget_low_u8(a), vget_low_u8(b))));
            let v = vrshrn_high_n_u16::<8>(lo, vshrq_n_u16::<1>(vmull_high_u8(a, b)));
            vst1q_u8(x.as_mut_ptr().add(i), v);

            let a0 = vminq_s16(vmaxq_s16(vld1q_s16(them.as_ptr().add(i)), zero), qa);
            let a1 = vminq_s16(vmaxq_s16(vld1q_s16(them.as_ptr().add(i + 8)), zero), qa);
            let b0 = vminq_s16(vmaxq_s16(vld1q_s16(them.as_ptr().add(i + HALF)), zero), qa);
            let b1 = vminq_s16(vmaxq_s16(vld1q_s16(them.as_ptr().add(i + HALF + 8)), zero), qa);
            let a = vcombine_u8(vqmovun_s16(a0), vqmovun_s16(a1));
            let b = vcombine_u8(vqmovun_s16(b0), vqmovun_s16(b1));
            let lo = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vget_low_u8(a), vget_low_u8(b))));
            let v = vrshrn_high_n_u16::<8>(lo, vshrq_n_u16::<1>(vmull_high_u8(a, b)));
            vst1q_u8(x.as_mut_ptr().add(HALF + i), v);
            i += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pairwise_avx2(us: &[i16; H], them: &[i16; H], x: &mut [u8; N_IN]) {
    // SAFETY: HALF is a multiple of 16; all loads/stores are in bounds.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        let mut i = 0;
        while i < HALF {
            let a = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(us.as_ptr().add(i) as *const __m256i), zero),
                qa,
            );
            let b = _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(us.as_ptr().add(i + HALF) as *const __m256i),
                    zero,
                ),
                qa,
            );
            let v = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(a), b);
            let packed = _mm_packus_epi16(
                _mm256_castsi256_si128(v),
                _mm256_extracti128_si256(v, 1),
            );
            _mm_storeu_si128(x.as_mut_ptr().add(i) as *mut __m128i, packed);

            let a = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(them.as_ptr().add(i) as *const __m256i), zero),
                qa,
            );
            let b = _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(them.as_ptr().add(i + HALF) as *const __m256i),
                    zero,
                ),
                qa,
            );
            let v = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(a), b);
            let packed = _mm_packus_epi16(
                _mm256_castsi256_si128(v),
                _mm256_extracti128_si256(v, 1),
            );
            _mm_storeu_si128(x.as_mut_ptr().add(HALF + i) as *mut __m128i, packed);
            i += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pairwise_avx512(us: &[i16; H], them: &[i16; H], x: &mut [u8; N_IN]) {
    // SAFETY: HALF is a multiple of 32; all loads/stores are in bounds.
    unsafe {
        let zero = _mm512_setzero_si512();
        let qa = _mm512_set1_epi16(QA as i16);
        let mut i = 0;
        while i < HALF {
            let a = _mm512_min_epi16(
                _mm512_max_epi16(_mm512_loadu_si512(us.as_ptr().add(i) as *const __m512i), zero),
                qa,
            );
            let b = _mm512_min_epi16(
                _mm512_max_epi16(
                    _mm512_loadu_si512(us.as_ptr().add(i + HALF) as *const __m512i),
                    zero,
                ),
                qa,
            );
            let v = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(a), b);
            let packed = _mm512_cvtusepi16_epi8(v);
            _mm256_storeu_si256(x.as_mut_ptr().add(i) as *mut __m256i, packed);

            let a = _mm512_min_epi16(
                _mm512_max_epi16(_mm512_loadu_si512(them.as_ptr().add(i) as *const __m512i), zero),
                qa,
            );
            let b = _mm512_min_epi16(
                _mm512_max_epi16(
                    _mm512_loadu_si512(them.as_ptr().add(i + HALF) as *const __m512i),
                    zero,
                ),
                qa,
            );
            let v = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(a), b);
            let packed = _mm512_cvtusepi16_epi8(v);
            _mm256_storeu_si256(x.as_mut_ptr().add(HALF + i) as *mut __m256i, packed);
            i += 32;
        }
    }
}

#[inline]
fn pairwise(us: &[i16; H], them: &[i16; H], x: &mut [u8; N_IN]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { pairwise_neon(us, them, x) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_enabled() {
            // SAFETY: AVX-512F/BW detected at runtime.
            unsafe { pairwise_avx512(us, them, x) };
        } else if avx2_enabled() {
            // SAFETY: AVX2 detected at runtime.
            unsafe { pairwise_avx2(us, them, x) };
        } else {
            pairwise_scalar(us, them, x);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        pairwise_scalar(us, them, x);
    }
}

/// Pairwise inputs in `ORDER` space, matching `reorder_head_w1`.
#[inline]
fn ordered_head_inputs(us: &[i16; H], them: &[i16; H]) -> [u8; N_IN] {
    let mut raw = [0u8; N_IN];
    pairwise(us, them, &mut raw);
    let mut x = [0u8; N_IN];
    for dst in 0..HALF {
        let src = ORDER[dst];
        x[dst] = raw[src];
        x[HALF + dst] = raw[HALF + src];
    }
    x
}

// ---------------------------------------------------------------------------
// Head first layer (sparse i8 dot products)
// ---------------------------------------------------------------------------

#[inline]
fn l1_scalar(w: &[i8], x: &[u8; N_IN], nnz: &[u16]) -> [i32; H1] {
    let mut out = [0i32; H1];
    for &c in nnz {
        let c = c as usize;
        let base = c * H1 * 4;
        let xi = c * 4;
        let (x0, x1, x2, x3) = (
            x[xi] as i32,
            x[xi + 1] as i32,
            x[xi + 2] as i32,
            x[xi + 3] as i32,
        );
        for k in 0..H1 {
            let wi = base + k * 4;
            out[k] += x0 * w[wi] as i32
                + x1 * w[wi + 1] as i32
                + x2 * w[wi + 2] as i32
                + x3 * w[wi + 3] as i32;
        }
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot(mut acc: int32x4_t, x: int8x16_t, w: int8x16_t) -> int32x4_t {
    // SAFETY: register-only instruction; callers enable DotProd.
    unsafe {
        std::arch::asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) acc, in(vreg) x, in(vreg) w, options(pure, nomem, nostack));
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn l1_neon(w: &[i8], x: &[u8; N_IN], nnz: &[u16]) -> [i32; H1] {
    // SAFETY: every chunk index is < CHUNKS, so all loads are in bounds.
    unsafe {
        const NR: usize = H1 / 4;
        let z = vdupq_n_s32(0);
        let mut acc = [[z; NR]; 2];
        let xp = x.as_ptr() as *const u32;
        let wp = w.as_ptr();
        let mut i = 0;
        while i + 1 < nnz.len() {
            for s in 0..2 {
                let c = nnz[i + s] as usize;
                let xv = vreinterpretq_s8_u32(vdupq_n_u32(xp.add(c).read_unaligned()));
                for g in 0..NR / 4 {
                    let wv = vld1q_s8_x4(wp.add(c * H1 * 4 + 64 * g));
                    let wv = [wv.0, wv.1, wv.2, wv.3];
                    for r in 0..4 {
                        acc[s][4 * g + r] = sdot(acc[s][4 * g + r], xv, wv[r]);
                    }
                }
            }
            i += 2;
        }
        if i < nnz.len() {
            let c = nnz[i] as usize;
            let xv = vreinterpretq_s8_u32(vdupq_n_u32(xp.add(c).read_unaligned()));
            for r in 0..NR {
                acc[0][r] = sdot(acc[0][r], xv, vld1q_s8(wp.add(c * H1 * 4 + 16 * r)));
            }
        }
        let mut out = [0i32; H1];
        for r in 0..NR {
            vst1q_s32(out.as_mut_ptr().add(4 * r), vaddq_s32(acc[0][r], acc[1][r]));
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn l1_avx2(w: &[i8], x: &[u8; N_IN], nnz: &[u16]) -> [i32; H1] {
    // SAFETY: every chunk index is < CHUNKS, so all loads are in bounds.
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_si256(); 4];
        let xp = x.as_ptr();
        let wp = w.as_ptr();
        for &c in nnz {
            let c = c as usize;
            let xv = _mm256_set1_epi32((xp.add(c * 4) as *const i32).read_unaligned());
            for q in 0..4 {
                let wv = _mm256_loadu_si256(wp.add(c * H1 * 4 + q * 32) as *const __m256i);
                let prod = _mm256_maddubs_epi16(xv, wv);
                acc[q] = _mm256_add_epi32(acc[q], _mm256_madd_epi16(prod, ones));
            }
        }
        let mut out = [0i32; H1];
        for q in 0..4 {
            _mm256_storeu_si256(out.as_mut_ptr().add(q * 8) as *mut __m256i, acc[q]);
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn l1_avxvnni(w: &[i8], x: &[u8; N_IN], nnz: &[u16]) -> [i32; H1] {
    // SAFETY: every chunk index is < CHUNKS, so all loads are in bounds.
    unsafe {
        let mut acc = [_mm256_setzero_si256(); 4];
        let xp = x.as_ptr();
        let wp = w.as_ptr();
        for &c in nnz {
            let c = c as usize;
            let xv = _mm256_set1_epi32((xp.add(c * 4) as *const i32).read_unaligned());
            for q in 0..4 {
                let wv = _mm256_loadu_si256(wp.add(c * H1 * 4 + q * 32) as *const __m256i);
                acc[q] = _mm256_dpbusd_epi32(acc[q], xv, wv);
            }
        }
        let mut out = [0i32; H1];
        for q in 0..4 {
            _mm256_storeu_si256(out.as_mut_ptr().add(q * 8) as *mut __m256i, acc[q]);
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn l1_avx512vnni(w: &[i8], x: &[u8; N_IN], nnz: &[u16]) -> [i32; H1] {
    // SAFETY: every chunk index is < CHUNKS, so all loads are in bounds.
    unsafe {
        let mut acc = [_mm512_setzero_si512(); 2];
        let xp = x.as_ptr();
        let wp = w.as_ptr();
        for &c in nnz {
            let c = c as usize;
            let xv = _mm512_set1_epi32((xp.add(c * 4) as *const i32).read_unaligned());
            for q in 0..2 {
                let wv = _mm512_loadu_si512(wp.add(c * H1 * 4 + q * 64) as *const __m512i);
                acc[q] = _mm512_dpbusd_epi32(acc[q], xv, wv);
            }
        }
        let mut out = [0i32; H1];
        _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, acc[0]);
        _mm512_storeu_si512(out.as_mut_ptr().add(16) as *mut __m512i, acc[1]);
        out
    }
}

#[inline]
fn l1(w: &[i8], x: &[u8; N_IN], nnz: &[u16]) -> [i32; H1] {
    #[cfg(target_arch = "aarch64")]
    {
        if dotprod_enabled() {
            // SAFETY: DotProd detected at runtime.
            unsafe { l1_neon(w, x, nnz) }
        } else {
            l1_scalar(w, x, nnz)
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx512vnni_enabled() {
            // SAFETY: AVX-512F/BW/VNNI detected at runtime.
            unsafe { l1_avx512vnni(w, x, nnz) }
        } else if avxvnni_enabled() {
            // SAFETY: AVX2/AVX-VNNI detected at runtime.
            unsafe { l1_avxvnni(w, x, nnz) }
        } else if avx2_enabled() {
            // SAFETY: AVX2 detected at runtime.
            unsafe { l1_avx2(w, x, nnz) }
        } else {
            l1_scalar(w, x, nnz)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        l1_scalar(w, x, nnz)
    }
}

impl Network {
    /// The small nonlinear head.  `x` holds the pairwise SCReLU inputs in
    /// `ORDER` space: first the side-to-move's 768 values, then the
    /// opponent's.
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

        let w1 = &self.head_w1[b * CHUNKS * H1 * 4..(b + 1) * CHUNKS * H1 * 4];
        let sums = l1(w1, x, &nnz[..n]);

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
    let sum = if net.small_out {
        screlu_dot(us, &ow[..H]) + screlu_dot(them, &ow[H..])
    } else {
        screlu_dot_wide_scalar(us, &ow[..H]) + screlu_dot_wide_scalar(them, &ow[H..])
    };

    // Pairwise inputs for the head, reordered to match the W1 layout.
    let x = ordered_head_inputs(us, them);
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
        assert!(n.small_out);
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

    fn rng(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn head_forward_scalar_w1(net: &Network, b: usize, x: &[u8; N_IN], w1: &[i8]) -> f32 {
        let mut nnz = [0u16; CHUNKS];
        let mut n = 0usize;
        for c in 0..CHUNKS {
            let i = c * 4;
            if x[i] | x[i + 1] | x[i + 2] | x[i + 3] != 0 {
                nnz[n] = c as u16;
                n += 1;
            }
        }
        let sums = l1_scalar(w1, x, &nnz[..n]);
        let mut z1 = [0f32; H1];
        for k in 0..H1 {
            z1[k] = sums[k] as f32 * (1.0 / Z1_DIV) + net.head_b1[b * H1 + k];
        }
        let mut z2 = [0f32; H2];
        z2.copy_from_slice(&net.head_b2[b * H2..(b + 1) * H2]);
        for k in 0..H1 {
            let c = z1[k].clamp(0.0, 1.0);
            let u = c * c;
            let w2 = &net.head_w2[(b * H1 + k) * H2..(b * H1 + k + 1) * H2];
            for m in 0..H2 {
                z2[m] += w2[m] * u;
            }
        }
        let mut t = [0f32; H2];
        for m in 0..H2 {
            let c = z2[m].clamp(0.0, 1.0);
            t[m] = net.head_w3[b * H2 + m] * (c * c);
        }
        let mut width = H2 / 2;
        while width > 0 {
            for m in 0..width {
                t[m] += t[m + width];
            }
            width /= 2;
        }
        net.head_b3[b] + t[0]
    }

    fn head_forward_scalar(net: &Network, b: usize, x: &[u8; N_IN]) -> f32 {
        let w1 = &net.head_w1[b * CHUNKS * H1 * 4..(b + 1) * CHUNKS * H1 * 4];
        head_forward_scalar_w1(net, b, x, w1)
    }

    fn evaluate_scalar_ref(acc: &[[i16; H]; 2], stm: Color, pieces: u32) -> i32 {
        let net = net();
        let (us, them) = match stm {
            Color::White => (&acc[0], &acc[1]),
            Color::Black => (&acc[1], &acc[0]),
        };
        let b = bucket(pieces);
        let ow = &net.out_w[b * 2 * H..(b + 1) * 2 * H];
        let sum = screlu_dot_scalar(us, &ow[..H]) + screlu_dot_scalar(them, &ow[H..]);
        let mut raw = [0u8; N_IN];
        pairwise_scalar(us, them, &mut raw);
        let mut x = [0u8; N_IN];
        for dst in 0..HALF {
            let src = ORDER[dst];
            x[dst] = raw[src];
            x[HALF + dst] = raw[HALF + src];
        }
        let head = head_forward_scalar(net, b, &x);
        let lin = (sum / QA as i64 + net.out_b[b] as i64) as f64 / (QA * QB) as f64;
        let raw = (lin + head as f64) * SCALE as f64;
        raw.round().clamp(-EVAL_LIMIT as f64, EVAL_LIMIT as f64) as i32
    }

    #[test]
    fn order_preserves_head() {
        let net = net();
        let mut raw_w1 = net.head_w1.clone();
        for b in 0..BUCKETS {
            for half in 0..2 {
                for dst in 0..HALF {
                    let dst = half * HALF + dst;
                    let src = half * HALF + ORDER[dst % HALF];
                    let (dc, dj) = (dst / 4, dst % 4);
                    let (sc, sj) = (src / 4, src % 4);
                    for k in 0..H1 {
                        let raw_i = ((b * CHUNKS + sc) * H1 + k) * 4 + sj;
                        let ord_i = ((b * CHUNKS + dc) * H1 + k) * 4 + dj;
                        raw_w1[raw_i] = net.head_w1[ord_i];
                    }
                }
            }
        }
        let board = crate::board::Board::startpos();
        let (us, them) = (&board.acc[0], &board.acc[1]);
        let b = bucket(board.occ_all().count_ones());
        let mut raw = [0u8; N_IN];
        pairwise_scalar(us, them, &mut raw);
        let mut ordered = [0u8; N_IN];
        for dst in 0..HALF {
            let src = ORDER[dst];
            ordered[dst] = raw[src];
            ordered[HALF + dst] = raw[HALF + src];
        }
        let raw_w1_slice = &raw_w1[b * CHUNKS * H1 * 4..(b + 1) * CHUNKS * H1 * 4];
        let got = head_forward_scalar_w1(net, b, &raw, raw_w1_slice);
        let want = head_forward_scalar(net, b, &ordered);
        assert_eq!(got.to_bits(), want.to_bits(), "raw {got} ordered {want}");
    }

    #[test]
    fn scalar_reference_matches_simd_evaluate() {
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/6P1/8/PPPPPP1P/RNBQKBNR b KQkq g3 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ] {
            let board = crate::board::Board::from_fen(fen).unwrap();
            let pieces = board.occ_all().count_ones();
            let got = evaluate(&board.acc, board.side_to_move, pieces);
            let want = evaluate_scalar_ref(&board.acc, board.side_to_move, pieces);
            assert_eq!(got, want, "{fen}");
        }
    }

    #[test]
    fn simd_apply_row_matches_scalar() {
        let mut state = 0x1111_2222_3333_4444u64;
        for _ in 0..20 {
            let mut acc = [0i16; H];
            let mut row = [0i16; H];
            for i in 0..H {
                acc[i] = (rng(&mut state) as i16) % 600;
                row[i] = (rng(&mut state) as i16) % 600;
            }
            for add in [true, false] {
                let mut want = acc;
                apply_row_scalar(&mut want, &row, add);
                let mut got = acc;
                apply_row(&mut got, &row, add);
                assert_eq!(got, want);
            }
        }
    }

    #[test]
    fn simd_screlu_dot_matches_scalar() {
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..20 {
            let mut acc = [0i16; H];
            let mut w = [0i16; H];
            for i in 0..H {
                acc[i] = (rng(&mut state) as i16) % 600;
                w[i] = ((rng(&mut state) as i16) % 255).clamp(-127, 127);
            }
            assert_eq!(screlu_dot(&acc, &w), screlu_dot_scalar(&acc, &w));
        }
    }

    #[test]
    fn simd_pairwise_matches_scalar() {
        let mut state = 0x0bad_f00d_dead_beefu64;
        for _ in 0..20 {
            let mut us = [0i16; H];
            let mut them = [0i16; H];
            for i in 0..H {
                us[i] = (rng(&mut state) as i16) % 600;
                them[i] = (rng(&mut state) as i16) % 600;
            }
            let mut want = [0u8; N_IN];
            let mut got = [0u8; N_IN];
            pairwise_scalar(&us, &them, &mut want);
            pairwise(&us, &them, &mut got);
            assert_eq!(got, want);
        }
    }

    #[test]
    fn simd_l1_matches_scalar() {
        let mut state = 0xfeed_face_cafe_babeu64;
        let net = net();
        for b in 0..BUCKETS {
            let w = &net.head_w1[b * CHUNKS * H1 * 4..(b + 1) * CHUNKS * H1 * 4];
            let mut x = [0u8; N_IN];
            for v in x.iter_mut() {
                *v = (rng(&mut state) % 128) as u8;
            }
            let mut nnz = [0u16; CHUNKS];
            let mut n = 0;
            for c in 0..CHUNKS {
                if x[c * 4..c * 4 + 4].iter().any(|&v| v != 0) {
                    nnz[n] = c as u16;
                    n += 1;
                }
            }
            assert_eq!(l1(w, &x, &nnz[..n]), l1_scalar(w, &x, &nnz[..n]));
        }
    }
}
