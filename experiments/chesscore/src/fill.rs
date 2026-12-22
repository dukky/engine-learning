//! Attack maps of a whole side. With AVX-512 the sliders of all eight
//! directions are filled at once in one register (parallel-prefix fill, the
//! textbook method), which touches no lookup table; elsewhere the per-piece
//! tables are used. Both give the same maps (tested).
use crate::bitboard::{bishop_attacks, rook_attacks, KING_ATTACKS};
use crate::{Board, Color};

pub(crate) const NOT_A_FILE: u64 = 0xfefe_fefe_fefe_fefe;
pub(crate) const NOT_H_FILE: u64 = 0x7f7f_7f7f_7f7f_7f7f;

#[inline(always)]
pub(crate) fn pawn_attacks(pawns: u64, by: Color) -> u64 {
    if by == Color::White {
        ((pawns << 7) & NOT_H_FILE) | ((pawns << 9) & NOT_A_FILE)
    } else {
        ((pawns >> 9) & NOT_H_FILE) | ((pawns >> 7) & NOT_A_FILE)
    }
}

#[inline(always)]
pub(crate) fn knight_attacks(n: u64) -> u64 {
    let one = ((n >> 1) & NOT_H_FILE) | ((n << 1) & NOT_A_FILE);
    let two = ((n >> 2) & 0x3f3f_3f3f_3f3f_3f3f) | ((n << 2) & 0xfcfc_fcfc_fcfc_fcfc);
    (one << 16) | (one >> 16) | (two << 8) | (two >> 8)
}

/// Squares attacked by any of the `diag` sliders along diagonals and by any of
/// the `ortho` sliders along ranks and files, blocked by `occ`.
#[allow(dead_code)] // the AVX-512 build uses it in tests only
#[inline(always)]
pub(crate) fn slider_map_tables(mut diag: u64, mut ortho: u64, occ: u64) -> u64 {
    let mut out = 0;
    while diag != 0 {
        out |= bishop_attacks(diag.trailing_zeros() as usize, occ);
        diag &= diag - 1;
    }
    while ortho != 0 {
        out |= rook_attacks(ortho.trailing_zeros() as usize, occ);
        ortho &= ortho - 1;
    }
    out
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
fn slider_fill(diag: u64, ortho: u64, occ: u64) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    /// Left-rotation per lane: NE, NW, SE, SW, N, E, S, W.
    #[repr(align(64))]
    struct A([u64; 8]);
    static S1: A = A([9, 7, 57, 55, 8, 1, 56, 63]);
    static S2: A = A([18, 14, 50, 46, 16, 2, 48, 62]);
    static S4: A = A([36, 28, 36, 28, 32, 4, 32, 60]);
    // Squares a step in the lane's direction can land on (no wrap-around).
    const N1: u64 = !0xff;
    const S8: u64 = !0 >> 8;
    static M: A = A([
        NOT_A_FILE & N1,
        NOT_H_FILE & N1,
        NOT_A_FILE & S8,
        NOT_H_FILE & S8,
        N1,
        NOT_A_FILE,
        S8,
        NOT_H_FILE,
    ]);
    // SAFETY: AVX-512F is enabled for the whole build (cfg above); the loads
    // read 64 aligned bytes of the statics.
    unsafe {
        let ld = |a: &A| _mm512_load_si512(a.0.as_ptr() as *const _);
        let (s1, s2, s4, m) = (ld(&S1), ld(&S2), ld(&S4), ld(&M));
        let mut g = _mm512_mask_blend_epi64(0xf0, _mm512_set1_epi64(diag as i64), _mm512_set1_epi64(ortho as i64));
        let mut p = _mm512_and_si512(_mm512_set1_epi64(!occ as i64), m);
        // g |= p & rol(g, s)  (ternary 0xf8 = a | (b & c))
        g = _mm512_ternarylogic_epi64::<0xf8>(g, p, _mm512_rolv_epi64(g, s1));
        p = _mm512_and_si512(p, _mm512_rolv_epi64(p, s1));
        g = _mm512_ternarylogic_epi64::<0xf8>(g, p, _mm512_rolv_epi64(g, s2));
        p = _mm512_and_si512(p, _mm512_rolv_epi64(p, s2));
        g = _mm512_ternarylogic_epi64::<0xf8>(g, p, _mm512_rolv_epi64(g, s4));
        _mm512_and_si512(_mm512_rolv_epi64(g, s1), m)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
pub(crate) fn slider_map(diag: u64, ortho: u64, occ: u64) -> u64 {
    if diag | ortho == 0 {
        return 0;
    }
    // SAFETY: AVX-512F is enabled for the whole build (cfg above).
    unsafe { std::arch::x86_64::_mm512_reduce_or_epi64(slider_fill(diag, ortho, occ)) as u64 }
}

/// The diagonal and the orthogonal half of `slider_map`, kept apart.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
pub(crate) fn slider_map_split(diag: u64, ortho: u64, occ: u64) -> (u64, u64) {
    use std::arch::x86_64::*;
    if diag | ortho == 0 {
        return (0, 0);
    }
    let f = slider_fill(diag, ortho, occ);
    // SAFETY: AVX-512F is enabled for the whole build (cfg above).
    unsafe { (_mm512_mask_reduce_or_epi64(0x0f, f) as u64, _mm512_mask_reduce_or_epi64(0xf0, f) as u64) }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
#[inline(always)]
pub(crate) fn slider_map(diag: u64, ortho: u64, occ: u64) -> u64 {
    slider_map_tables(diag, ortho, occ)
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
#[inline(always)]
pub(crate) fn slider_map_split(diag: u64, ortho: u64, occ: u64) -> (u64, u64) {
    (slider_map_tables(diag, 0, occ), slider_map_tables(0, ortho, occ))
}

/// Every square `by` attacks, sliders blocked by `occ`.
#[inline(always)]
pub(crate) fn attack_map(board: &Board, by: Color, occ: u64) -> u64 {
    let own = board.occ[by as usize];
    let p = board.kinds.map(|k| k & own);
    let king = if p[5] != 0 { KING_ATTACKS[p[5].trailing_zeros() as usize] } else { 0 };
    pawn_attacks(p[0], by) | knight_attacks(p[1]) | king | slider_map(p[2] | p[4], p[3] | p[4], occ)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fills_match_tables() {
        let mut s = 0x1357_9bdf_0246_8aceu64;
        let mut r = || crate::tt::splitmix64(&mut s);
        for i in 0..200_000 {
            let occ = if i % 2 == 0 { r() } else { r() & r() };
            let (d, o) = (occ & r() & r() & r(), occ & r() & r() & r());
            assert_eq!(slider_map(d, o, occ), slider_map_tables(d, o, occ));
            assert_eq!(slider_map_split(d, o, occ), (slider_map_tables(d, 0, occ), slider_map_tables(0, o, occ)));
            let n = r() & r() & r();
            let mut want = 0;
            let mut b = n;
            while b != 0 {
                want |= crate::bitboard::KNIGHT_ATTACKS[b.trailing_zeros() as usize];
                b &= b - 1;
            }
            assert_eq!(knight_attacks(n), want);
        }
    }
}
