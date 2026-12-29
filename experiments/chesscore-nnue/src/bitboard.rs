use super::*;

/// Piece/occupancy bitboards maintained incrementally alongside the mailbox
/// board. Square 0 = a1 maps to bit 0, square 63 = h8 to bit 63.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct BoardBB {
    pub(crate) pieces: [[u64; 6]; 2],
    pub(crate) occ: [u64; 2],
}

pub(crate) fn kind_index(kind: PieceType) -> usize {
    match kind {
        PieceType::Pawn => 0,
        PieceType::Knight => 1,
        PieceType::Bishop => 2,
        PieceType::Rook => 3,
        PieceType::Queen => 4,
        PieceType::King => 5,
    }
}

impl BoardBB {
    pub(crate) fn of(b: &Board) -> Self {
        let pieces = b.pieces_by_color();
        BoardBB { pieces, occ: pieces.map(|s| s.iter().fold(0, |m, &x| m | x)) }
    }

    pub(crate) fn toggle(&mut self, sq: u8, p: Piece) {
        let bit = 1u64 << sq;
        let c = color_index(p.color);
        self.pieces[c][kind_index(p.kind)] ^= bit;
        self.occ[c] ^= bit;
    }

    pub(crate) fn occ_all(&self) -> u64 {
        self.occ[0] | self.occ[1]
    }
}

const fn knight_attacks_from(sq: usize) -> u64 {
    let f = (sq % 8) as i32;
    let r = (sq / 8) as i32;
    let deltas = [
        (1, 2),
        (2, 1),
        (2, -1),
        (1, -2),
        (-1, -2),
        (-2, -1),
        (-2, 1),
        (-1, 2),
    ];
    let mut att = 0u64;
    let mut i = 0;
    while i < 8 {
        let nf = f + deltas[i].0;
        let nr = r + deltas[i].1;
        if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
            att |= 1u64 << (nr * 8 + nf);
        }
        i += 1;
    }
    att
}

const fn king_attacks_from(sq: usize) -> u64 {
    let f = (sq % 8) as i32;
    let r = (sq / 8) as i32;
    let mut att = 0u64;
    let mut df = -1;
    while df <= 1 {
        let mut dr = -1;
        while dr <= 1 {
            if !(df == 0 && dr == 0) {
                let nf = f + df;
                let nr = r + dr;
                if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                    att |= 1u64 << (nr * 8 + nf);
                }
            }
            dr += 1;
        }
        df += 1;
    }
    att
}

/// Squares from which a pawn of `color` attacks `sq`.
const fn pawn_attackers_of(sq: usize, color_idx: usize) -> u64 {
    let f = (sq % 8) as i32;
    let r = (sq / 8) as i32;
    // A white pawn attacks from one rank below the target; black from above.
    let pr = if color_idx == 0 { r - 1 } else { r + 1 };
    let mut att = 0u64;
    if pr >= 0 && pr < 8 {
        if f > 0 {
            att |= 1u64 << (pr * 8 + f - 1);
        }
        if f < 7 {
            att |= 1u64 << (pr * 8 + f + 1);
        }
    }
    att
}

const fn build_knight_table() -> [u64; 64] {
    let mut t = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        t[sq] = knight_attacks_from(sq);
        sq += 1;
    }
    t
}

const fn build_king_table() -> [u64; 64] {
    let mut t = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        t[sq] = king_attacks_from(sq);
        sq += 1;
    }
    t
}

const fn build_pawn_attacker_table() -> [[u64; 64]; 2] {
    let mut t = [[0u64; 64]; 2];
    let mut sq = 0;
    while sq < 64 {
        t[0][sq] = pawn_attackers_of(sq, 0);
        t[1][sq] = pawn_attackers_of(sq, 1);
        sq += 1;
    }
    t
}

const fn build_ray_table(dirs: [(i32, i32); 4]) -> [[u64; 64]; 4] {
    let mut t = [[0u64; 64]; 4];
    let mut d = 0;
    while d < 4 {
        let mut sq = 0;
        while sq < 64 {
            let f0 = (sq % 8) as i32;
            let r0 = (sq / 8) as i32;
            let mut att = 0u64;
            let mut f = f0 + dirs[d].0;
            let mut r = r0 + dirs[d].1;
            while f >= 0 && f < 8 && r >= 0 && r < 8 {
                att |= 1u64 << (r * 8 + f);
                f += dirs[d].0;
                r += dirs[d].1;
            }
            t[d][sq] = att;
            sq += 1;
        }
        d += 1;
    }
    t
}

/// Directional ray tables. The first two directions of each set run toward
/// higher bit indices (blocker found via trailing_zeros), the last two toward
/// lower ones (leading_zeros).
pub(crate) static DIAG_RAYS: [[u64; 64]; 4] =
    build_ray_table([(1, 1), (-1, 1), (1, -1), (-1, -1)]);
pub(crate) static ORTHO_RAYS: [[u64; 64]; 4] =
    build_ray_table([(0, 1), (1, 0), (0, -1), (-1, 0)]);

/// Squares strictly between two squares on a common line (else empty).
pub(crate) static BETWEEN: [[u64; 64]; 64] = {
    let diag = build_ray_table([(1, 1), (-1, 1), (1, -1), (-1, -1)]);
    let ortho = build_ray_table([(0, 1), (1, 0), (0, -1), (-1, 0)]);
    let mut t = [[0u64; 64]; 64];
    let mut a = 0;
    while a < 64 {
        let mut d = 0;
        while d < 8 {
            let rays = if d < 4 { &diag } else { &ortho };
            let ray = rays[d % 4][a];
            let mut b = 0;
            while b < 64 {
                if ray & (1u64 << b) != 0 {
                    // Squares on the ray from a, minus those from b onwards.
                    t[a][b] = ray & !rays[d % 4][b] & !(1u64 << b);
                }
                b += 1;
            }
            d += 1;
        }
        a += 1;
    }
    t
};

/// All that the search looks up about one square, in one cache line: 4 KB in
/// all. As a table per piece the same took 5 KB and up to six lines a square, and the
/// search keeps losing its lines to the net's rows.
#[derive(Copy, Clone)]
#[repr(C, align(64))]
struct Square {
    /// The lines through the square, without it. Slider attacks are computed
    /// from these: a table of the attacks by occupancy takes 841 KB.
    diag: u64,
    anti: u64,
    file: u64,
    /// Its bit with the ranks in reverse order.
    back: u64,
    knight: u64,
    king: u64,
    /// Where a white and a black pawn attack it from.
    pawns: [u64; 2],
}
// `Onto::sliders` loads the first four fields as one vector.
const _: () = assert!(std::mem::offset_of!(Square, diag) == 0 && std::mem::offset_of!(Square, back) == 24);

static SQUARES: [Square; 64] = {
    let (knight, king, pawns) = (build_knight_table(), build_king_table(), build_pawn_attacker_table());
    let mut t = [Square { diag: 0, anti: 0, file: 0, back: 0, knight: 0, king: 0, pawns: [0; 2] }; 64];
    let mut s = 0;
    while s < 64 {
        t[s] = Square {
            diag: DIAG_RAYS[0][s] | DIAG_RAYS[3][s],
            anti: DIAG_RAYS[1][s] | DIAG_RAYS[2][s],
            file: ORTHO_RAYS[0][s] | ORTHO_RAYS[2][s],
            back: (1u64 << s).swap_bytes(),
            knight: knight[s],
            king: king[s],
            pawns: [pawns[0][s], pawns[1][s]],
        };
        s += 1;
    }
    t
};

#[inline(always)]
pub(crate) fn knight_attacks(sq: usize) -> u64 {
    SQUARES[sq].knight
}

#[inline(always)]
pub(crate) fn king_attacks(sq: usize) -> u64 {
    SQUARES[sq].king
}

/// Squares from which a pawn of `color` attacks `sq`.
#[inline(always)]
pub(crate) fn pawn_attackers(color: usize, sq: usize) -> u64 {
    SQUARES[sq].pawns[color]
}

/// Bishop attacks on an empty board.
#[inline(always)]
pub(crate) fn empty_bishop(sq: usize) -> u64 {
    SQUARES[sq].diag | SQUARES[sq].anti
}

/// Rook attacks on an empty board.
#[inline(always)]
pub(crate) fn empty_rook(sq: usize) -> u64 {
    SQUARES[sq].file | ((0xff << (sq & 56)) ^ (1 << sq))
}

/// Attacks along a rank, by the occupancy of its six inner squares (the edges
/// never block anything behind them) and the slider's file.
static RANK_ATTACKS: [u8; 512] = {
    let mut t = [0u8; 512];
    let mut i = 0;
    while i < 512 {
        let (occ, file) = ((i / 8) << 1, i % 8);
        let mut to = file;
        while to < 7 {
            to += 1;
            t[i] |= 1 << to;
            if occ >> to & 1 != 0 {
                break;
            }
        }
        to = file;
        while to > 0 {
            to -= 1;
            t[i] |= 1 << to;
            if occ >> to & 1 != 0 {
                break;
            }
        }
        i += 1;
    }
    t
};

/// Attacks along a `line` that has one square per rank. Taking the slider's
/// bit from the blockers borrows from the nearest one above it, which changes
/// just the bits up to and including that one; with the ranks reversed the
/// same finds the squares below.
#[inline(always)]
fn along(occ: u64, line: u64, bit: u64, back: u64) -> u64 {
    let blockers = occ & line;
    let up = blockers.wrapping_sub(bit);
    let down = blockers.swap_bytes().wrapping_sub(back).swap_bytes();
    (up ^ down) & line
}

/// Attacks from `sq` along its rank.
#[inline(always)]
fn along_rank(sq: usize, occ: u64) -> u64 {
    let rank = sq & 56;
    let inner = (occ >> rank) as usize & 0x7e;
    (RANK_ATTACKS[inner * 4 + sq % 8] as u64) << rank
}

/// Sliding attacks from `sq` over occupancy `occ` along diagonal rays.
#[inline(always)]
pub(crate) fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    let (l, bit) = (&SQUARES[sq], 1u64 << sq);
    along(occ, l.diag, bit, l.back) | along(occ, l.anti, bit, l.back)
}

/// Sliding attacks from `sq` over occupancy `occ` along orthogonal rays.
#[inline(always)]
pub(crate) fn rook_attacks(sq: usize, occ: u64) -> u64 {
    let l = &SQUARES[sq];
    along(occ, l.file, 1u64 << sq, l.back) | along_rank(sq, occ)
}

/// The sliders among `diag` and `ortho` (bishops and queens, rooks and queens)
/// that see one square, for one or more occupancies: both kinds of line are
/// worked out together, on AVX2 in one vector.
#[derive(Copy, Clone)]
pub(crate) struct Onto {
    sq: usize,
    diag: u64,
    ortho: u64,
}

impl Onto {
    #[inline(always)]
    pub(crate) fn new(sq: usize, diag: u64, ortho: u64) -> Self {
        Self { sq, diag, ortho }
    }

    #[cfg(not(target_feature = "avx2"))]
    #[inline(always)]
    pub(crate) fn sliders(&self, occ: u64) -> u64 {
        bishop_attacks(self.sq, occ) & self.diag | rook_attacks(self.sq, occ) & self.ortho
    }

    #[cfg(target_feature = "avx2")]
    #[inline(always)]
    pub(crate) fn sliders(&self, occ: u64) -> u64 {
        use std::arch::x86_64::*;
        let l = &SQUARES[self.sq];
        // SAFETY: AVX2 is enabled for the whole build. `Square` is `repr(C)`
        // and aligned to 64 bytes: its first four fields are one whole vector.
        let slanted = unsafe {
            let reverse = _mm256_set_epi8(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
            // Both diagonals, the file and `back`, which the sets leave out.
            let line = _mm256_load_si256(l as *const Square as *const __m256i);
            let sets = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_set1_epi64x(self.diag as i64)), _mm_cvtsi64_si128(self.ortho as i64));
            let back = _mm256_set1_epi64x(l.back as i64);
            let blockers = _mm256_and_si256(_mm256_set1_epi64x(occ as i64), line);
            // As `along`, on three lines at once.
            let up = _mm256_sub_epi64(blockers, _mm256_shuffle_epi8(back, reverse));
            let down = _mm256_sub_epi64(_mm256_shuffle_epi8(blockers, reverse), back);
            let seen = _mm256_and_si256(_mm256_xor_si256(up, _mm256_shuffle_epi8(down, reverse)), _mm256_and_si256(line, sets));
            let two = _mm_or_si128(_mm256_castsi256_si128(seen), _mm256_extracti128_si256::<1>(seen));
            _mm_cvtsi128_si64(_mm_or_si128(two, _mm_unpackhi_epi64(two, two))) as u64
        };
        slanted | along_rank(self.sq, occ) & self.ortho
    }
}

/// Attacks of the slider on `sq`; `kind`: 1 bishop, 2 rook, 3 queen. Its three slanted lines at once, as `Onto::sliders`.
#[cfg(target_feature = "avx2")]
#[inline(always)]
pub(crate) fn slider_attacks(sq: usize, kind: usize, occ: u64) -> u64 {
    use std::arch::x86_64::*;
    #[repr(C, align(32))]
    struct Lines([[u64; 4]; 4]);
    // Both diagonals, the file; `back` never.
    static LINES: Lines = Lines([[0; 4], [!0, !0, 0, 0], [0, 0, !0, 0], [!0, !0, !0, 0]]);
    let l = &SQUARES[sq];
    // SAFETY: AVX2 is enabled for the whole build; both loads are of 32 aligned bytes.
    let slanted = unsafe {
        let reverse = _mm256_set_epi8(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
        let line = _mm256_load_si256(l as *const Square as *const __m256i);
        let back = _mm256_set1_epi64x(l.back as i64);
        let blockers = _mm256_and_si256(_mm256_set1_epi64x(occ as i64), line);
        let up = _mm256_sub_epi64(blockers, _mm256_set1_epi64x(1i64 << sq));
        let down = _mm256_sub_epi64(_mm256_shuffle_epi8(blockers, reverse), back);
        let used = _mm256_and_si256(line, _mm256_load_si256(LINES.0[kind & 3].as_ptr() as *const __m256i));
        let seen = _mm256_and_si256(_mm256_xor_si256(up, _mm256_shuffle_epi8(down, reverse)), used);
        let two = _mm_or_si128(_mm256_castsi256_si128(seen), _mm256_extracti128_si256::<1>(seen));
        _mm_cvtsi128_si64(_mm_or_si128(two, _mm_unpackhi_epi64(two, two))) as u64
    };
    slanted | along_rank(sq, occ) & ((kind >> 1) as u64).wrapping_neg()
}

