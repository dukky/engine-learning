//! Integer kernels for the McNet trunk (22 Dec 2026). Three steps, each with
//! an AVX-512 VNNI, an AVX2, a NEON (`sdot`) and a scalar version that give
//! identical results; the version is chosen at run time.
//!
//! * [`nearest`]: which cached position differs from this one in the fewest
//!   layer-1 inputs (positions as 64 piece codes, 0 = empty square);
//! * [`update`]: that position's layer-1 sums plus and minus the rows of the
//!   changed inputs, and in the same pass the groups of four units with an
//!   active one: their numbers and their sums, close together;
//! * [`activate`]: the u8 activations of those groups. Three in four groups
//!   are quiet, so this is far less than all units;
//! * [`layer2`]: u8 activations x i8 weights as i32 sums over the listed
//!   groups (weights stored per group: `[group][output][4]`).
//!
//! No sum saturates: activations and weights are at most 127 in size, so a
//! `maddubs` pair is at most 32258.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Scalar,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

/// The best kernel of this CPU; MCTS_SIMD=0 or avx2 asks for a lesser one.
pub fn detect() -> Kernel {
    let want = std::env::var("MCTS_SIMD").unwrap_or_default();
    if want == "0" {
        return Kernel::Scalar;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        return Kernel::Neon;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if want != "avx2" && has_avx512() {
            return Kernel::Avx512;
        }
        if has_avx2() {
            return Kernel::Avx2;
        }
    }
    Kernel::Scalar
}

#[cfg(target_arch = "x86_64")]
fn has_avx512() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("popcnt")
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt")
}

/// All kernels this CPU can run (tests).
pub fn available() -> Vec<Kernel> {
    #[allow(unused_mut)]
    let mut v = vec![Kernel::Scalar];
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        v.push(Kernel::Neon);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            v.push(Kernel::Avx2);
        }
        if has_avx512() {
            v.push(Kernel::Avx512);
        }
    }
    v
}

/// Piece codes by square, 0 = empty.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C, align(64))]
pub struct Codes(pub [u8; 64]);

impl Codes {
    /// Bit mask of the occupied squares.
    #[inline(always)]
    pub fn occupied(&self) -> u64 {
        self.0.iter().enumerate().fold(0, |m, (i, &c)| m | ((c != 0) as u64) << i)
    }

    /// Bit mask of the squares whose codes differ.
    #[inline(always)]
    pub fn differ(&self, o: &Codes) -> u64 {
        (0..64).fold(0, |m, i| m | ((self.0[i] != o.0[i]) as u64) << i)
    }
}

/// Index of the entry of `cache` nearest to `q` (occupied squares `qo`):
/// fewest rows to add and subtract; the first one on ties. `occ` holds the
/// occupied squares of each entry. Also the mask of the differing squares.
#[inline]
pub fn nearest(k: Kernel, q: &Codes, qo: u64, cache: &[Codes], occ: &[u64]) -> (usize, u64) {
    assert!(!cache.is_empty() && cache.len() == occ.len());
    match k {
        Kernel::Scalar => nearest_with(qo, occ, |i| q.differ(&cache[i])),
        // SAFETY (all arms): the kernel is only chosen when its CPU features are detected.
        #[cfg(target_arch = "aarch64")]
        Kernel::Neon => unsafe { neon::nearest(q, qo, cache, occ) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2::nearest(q, qo, cache, occ) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => unsafe { avx512::nearest(q, qo, cache, occ) },
    }
}

#[inline(always)]
fn nearest_with(qo: u64, occ: &[u64], differ: impl Fn(usize) -> u64) -> (usize, u64) {
    let (mut best, mut bd, mut bm) = (0, u32::MAX, 0);
    for (i, &o) in occ.iter().enumerate() {
        let m = differ(i);
        let d = (m & qo).count_ones() + (m & o).count_ones();
        if d < bd {
            (best, bd, bm) = (i, d, m);
        }
    }
    (best, bm)
}

/// Four sums, or four activations, of a group.
pub type Four<T> = [T; 4];

/// The largest sum whose activation (`activate`) is 0: a group is listed if one of its sums is larger.
pub fn quiet(scale: f32) -> i16 {
    (0..i16::MAX).find(|&d| act(d + 1, scale) != 0).unwrap_or(i16::MAX)
}

#[inline(always)]
fn act(d: i16, scale: f32) -> u8 {
    (d as f32 * scale + 0.5).clamp(0.0, 127.0) as u8
}

/// `dst = src + rows of adds - rows of subs` (wrapping i16; a row is
/// `w[f * n..][..n]`), and the groups of four with a sum above `quiet`: their
/// numbers go to `nnz`, their sums to `sums`. Returns how many. `n = dst.len()`
/// is a multiple of 64; both lists need `n / 4 + 16` places.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn update(k: Kernel, dst: &mut [i16], src: &[i16], w: &[i16], adds: &[u16], subs: &[u16], quiet: i16, nnz: &mut [u32], sums: &mut [Four<i16>]) -> usize {
    let n = dst.len();
    assert!(n % 64 == 0 && src.len() == n && sums.len() >= n / 4 + 16 && nnz.len() >= n / 4 + 16);
    assert!(adds.iter().chain(subs).all(|&f| (f as usize + 1) * n <= w.len()));
    match k {
        Kernel::Scalar => update_scalar(dst, src, w, adds, subs, quiet, nnz, sums),
        // SAFETY (all arms): features as in `nearest`; the sizes are checked above.
        #[cfg(target_arch = "aarch64")]
        Kernel::Neon => unsafe { neon::update(dst, src, w, adds, subs, quiet, nnz, sums) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2::update(dst, src, w, adds, subs, quiet, nnz, sums) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => unsafe { avx512::update(dst, src, w, adds, subs, quiet, nnz, sums) },
    }
}

#[allow(clippy::too_many_arguments)]
fn update_scalar(dst: &mut [i16], src: &[i16], w: &[i16], adds: &[u16], subs: &[u16], quiet: i16, nnz: &mut [u32], sums: &mut [Four<i16>]) -> usize {
    let n = dst.len();
    dst.copy_from_slice(src);
    for &f in adds {
        for (d, r) in dst.iter_mut().zip(&w[f as usize * n..]) {
            *d = d.wrapping_add(*r);
        }
    }
    for &f in subs {
        for (d, r) in dst.iter_mut().zip(&w[f as usize * n..]) {
            *d = d.wrapping_sub(*r);
        }
    }
    let mut c = 0;
    for (i, g) in dst.chunks_exact(4).enumerate() {
        if g.iter().any(|&d| d > quiet) {
            nnz[c] = i as u32;
            sums[c].copy_from_slice(g);
            c += 1;
        }
    }
    c
}

/// `x = (sum * scale + 0.5)` clipped to 0..=127, for the listed groups.
/// Both lists have a multiple of 16 places, which may all be worked on.
#[inline]
pub fn activate(k: Kernel, sums: &[Four<i16>], scale: f32, x: &mut [Four<u8>]) {
    assert!(sums.len() == x.len() && x.len() % 16 == 0);
    match k {
        Kernel::Scalar => {
            for (x, s) in x.iter_mut().zip(sums) {
                *x = s.map(|d| act(d, scale));
            }
        }
        // SAFETY (all arms): features as in `nearest`; the sizes are checked above.
        #[cfg(target_arch = "aarch64")]
        Kernel::Neon => unsafe { neon::activate(sums, scale, x) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2::activate(sums, scale, x) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => unsafe { avx512::activate(sums, scale, x) },
    }
}

/// `out[j] = max(0, scale[j] * sum + bias[j])`, where `sum` is over the listed
/// groups g = nnz[i] of `x[i] . w[g][j]`. `out.len()` is a multiple of 16.
#[inline]
pub fn layer2(k: Kernel, x: &[Four<u8>], nnz: &[u32], w: &[i8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
    let h = out.len();
    assert!(h % 16 == 0 && scale.len() == h && bias.len() == h && w.len() % (4 * h).max(1) == 0 && x.len() == nnz.len());
    debug_assert!(nnz.iter().all(|&g| (g as usize) < w.len() / 4 / h));
    match k {
        Kernel::Scalar => {
            for j in 0..h {
                let s: i32 = nnz.iter().zip(x).map(|(&g, x)| (0..4).map(|b| x[b] as i32 * w[(g as usize * h + j) * 4 + b] as i32).sum::<i32>()).sum();
                out[j] = (s as f32 * scale[j] + bias[j]).max(0.0);
            }
        }
        // SAFETY (all arms): features as in `nearest`; sizes checked above,
        // and `update` lists only groups there are weights for.
        #[cfg(target_arch = "aarch64")]
        Kernel::Neon => unsafe { neon::layer2(x, nnz, w, scale, bias, out) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2::layer2(x, nnz, w, scale, bias, out) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => unsafe { avx512::layer2(x, nnz, w, scale, bias, out) },
    }
}

/// `out[i] = bias[rows[i]] + h . w[rows[i]]` in f32. A sum is made of eight
/// partial sums, one per place modulo 8, added from the first to the last:
/// every kernel rounds alike. `h.len()` is a multiple of 8.
#[inline]
pub fn head(k: Kernel, h: &[f32], w: &[f32], bias: &[f32], rows: &[u16], out: &mut [f32]) {
    let n = h.len();
    assert!(n % 8 == 0 && out.len() == rows.len() && rows.iter().all(|&r| (r as usize) < bias.len()) && w.len() == bias.len() * n);
    for (rows, out) in rows.chunks(4).zip(out.chunks_mut(4)) {
        let r: [&[f32]; 4] = std::array::from_fn(|i| {
            let r = rows[i.min(rows.len() - 1)] as usize;
            // SAFETY: checked above.
            unsafe { w.get_unchecked(r * n..(r + 1) * n) }
        });
        // SAFETY (all arms): features as in `nearest`; the four rows are as long as `h`.
        let s = match k {
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { neon::dots(h, r) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 | Kernel::Avx512 => unsafe { avx2::dots(h, r) },
            Kernel::Scalar => r.map(|r| {
                let mut acc = [0f32; 8];
                for (i, (x, y)) in h.iter().zip(r).enumerate() {
                    acc[i % 8] += x * y;
                }
                acc.iter().fold(0.0, |s, a| s + a)
            }),
        };
        for (i, (o, &r)) in out.iter_mut().zip(rows).enumerate() {
            *o = bias[r as usize] + s[i];
        }
    }
}

/// `head` in integers: `out[i] = bias[rows[i]] + scale * (h . w[rows[i]])`, |h| at most `ROWS_H`, |w| at most `HEAD_W` (so that 256 products
/// fit in 32 bits). `h.len()` is a multiple of 16, at most 256.
pub const HEAD_W: i32 = 1023;
pub fn head16(k: Kernel, h: &[i16], w: &[i16], bias: &[f32], rows: &[u16], scale: f32, out: &mut [f32]) {
    let n = h.len();
    assert!(n % 16 == 0 && n <= 256 && out.len() == rows.len() && w.len() == bias.len() * n && rows.iter().all(|&r| (r as usize) < bias.len()));
    for (&r, o) in rows.iter().zip(out) {
        let row = &w[r as usize * n..][..n];
        let s: i32 = match k {
            // SAFETY: the feature as in `nearest`; both are `n` long.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 | Kernel::Avx512 => unsafe { avx2::dot16(h, row) },
            _ => h.iter().zip(row).map(|(h, w)| *h as i32 * *w as i32).sum(),
        };
        *o = bias[r as usize] + s as f32 * scale;
    }
}

/// The whole head in 8 bits: `out[i] = bias[own[i]] + scale * (h . (w[own[i]] + sum of the rows more[i][k] of m for k < parts))`, where the rows of m have
/// `cols` columns (a multiple of 16, 0 for none) and stand for the first ones. Both tables share the columns' steps, so a move takes one pass.
/// `h.len()` is a multiple of 16, at most 256; |h| at most `HEAD8_H`.
pub const HEAD8_H: i32 = 8191;
#[allow(clippy::too_many_arguments)]
pub fn head8(k: Kernel, h: &[i16], w: &[i8], bias: &[f32], own: &[u16], m: &[i8], cols: usize, more: &[[u16; 4]], parts: usize, scale: f32, out: &mut [f32]) {
    let n = h.len();
    assert!(n % 16 == 0 && n <= 256 && cols % 16 == 0 && cols <= n && parts <= 4 && out.len() == own.len() && (parts == 0 || more.len() == own.len()));
    assert!(w.len() == bias.len() * n && own.iter().all(|&r| (r as usize) < bias.len()));
    for (i, (o, &r)) in out.iter_mut().zip(own).enumerate() {
        let row = &w[r as usize * n..][..n];
        let mut add = [&[0i8; 0][..]; 4];
        for (a, &r) in add.iter_mut().zip(if parts > 0 { &more[i][..parts] } else { &[] }) {
            *a = &m[r as usize * cols..][..cols];
        }
        let s: i32 = match k {
            // SAFETY: the feature as in `nearest`; the slices have `n` and `cols` values.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 | Kernel::Avx512 => unsafe { avx2::head8(h, row, &add[..parts], cols) },
            _ => h.iter().enumerate().map(|(c, h)| *h as i32 * (row[c] as i32 + if c < cols { add[..parts].iter().map(|a| a[c] as i32).sum::<i32>() } else { 0 })).sum(),
        };
        *o = bias[r as usize] + s as f32 * scale;
    }
}

/// `out[i] += scale * (h . (sum of the rows rows[i][k] of w for k < parts))`, all in integers but the last step: every kernel gives the
/// same. `h.len()` is a multiple of 16, |h| at most `ROWS_H`, so that 512 products of a sum of four rows fit in 32 bits.
pub const ROWS_H: i32 = 8191;
pub fn rows8(k: Kernel, h: &[i16], w: &[i8], rows: &[[u16; 4]], parts: usize, scale: f32, out: &mut [f32]) {
    let n = h.len();
    assert!(n % 16 == 0 && n <= 512 && parts <= 4 && rows.len() == out.len());
    assert!(rows.iter().all(|r| r[..parts].iter().all(|&r| (r as usize + 1) * n <= w.len())));
    for (r, o) in rows.iter().zip(out) {
        let s: i32 = match k {
            // SAFETY: the feature as in `nearest`; the rows lie in `w`, checked above.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 | Kernel::Avx512 => unsafe { avx2::rows8(h, w, &r[..parts]) },
            _ => {
                let mut sum = [0i16; 512];
                for &r in &r[..parts] {
                    sum[..n].iter_mut().zip(&w[r as usize * n..][..n]).for_each(|(s, w)| *s += *w as i16);
                }
                sum[..n].iter().zip(h).map(|(s, h)| *s as i32 * *h as i32).sum()
            }
        };
        *o += s as f32 * scale;
    }
}

/// Start loading the first `n` values from `p`. A hint.
#[inline(always)]
pub fn prefetch<T>(p: *const T, n: usize) {
    for i in (0..n * std::mem::size_of::<T>()).step_by(if cfg!(target_arch = "aarch64") { 128 } else { 64 }) {
        let p = (p as *const u8).wrapping_add(i);
        // SAFETY: a prefetch reads nothing the program sees and faults on nothing.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p as *const i8)
        }
        // SAFETY: as above.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags))
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = p;
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::{Codes, Four};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512bw,popcnt")]
    pub unsafe fn nearest(q: &Codes, qo: u64, cache: &[Codes], occ: &[u64]) -> (usize, u64) {
        let v = _mm512_load_si512(q.0.as_ptr() as *const __m512i);
        super::nearest_with(qo, occ, |i| _mm512_cmpneq_epi8_mask(v, _mm512_load_si512(cache.get_unchecked(i).0.as_ptr() as *const __m512i)))
    }

    /// Blocks of 256 lanes (8 registers), so that each row is read in runs.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,popcnt")]
    pub unsafe fn update(dst: &mut [i16], src: &[i16], w: &[i16], adds: &[u16], subs: &[u16], quiet: i16, nnz: &mut [u32], sums: &mut [Four<i16>]) -> usize {
        let n = dst.len();
        let mut c = 0;
        let mut i = 0;
        while i + 256 <= n {
            c = block::<8>(i, n, dst.as_mut_ptr(), src.as_ptr(), w.as_ptr(), adds, subs, quiet, nnz.as_mut_ptr(), sums.as_mut_ptr(), c);
            i += 256;
        }
        while i < n {
            c = block::<2>(i, n, dst.as_mut_ptr(), src.as_ptr(), w.as_ptr(), adds, subs, quiet, nnz.as_mut_ptr(), sums.as_mut_ptr(), c);
            i += 64;
        }
        c
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,popcnt")]
    unsafe fn block<const R: usize>(i: usize, n: usize, dst: *mut i16, src: *const i16, w: *const i16, adds: &[u16], subs: &[u16], quiet: i16, nnz: *mut u32, sums: *mut Four<i16>, mut c: usize) -> usize {
        let mut v = [_mm512_setzero_si512(); R];
        for r in 0..R {
            v[r] = _mm512_loadu_si512(src.add(i + 32 * r) as *const __m512i);
        }
        for &f in adds {
            let p = w.add(f as usize * n + i);
            for r in 0..R {
                v[r] = _mm512_add_epi16(v[r], _mm512_loadu_si512(p.add(32 * r) as *const __m512i));
            }
        }
        for &f in subs {
            let p = w.add(f as usize * n + i);
            for r in 0..R {
                v[r] = _mm512_sub_epi16(v[r], _mm512_loadu_si512(p.add(32 * r) as *const __m512i));
            }
        }
        let q = _mm512_set1_epi16(quiet);
        for r in 0..R {
            let v = v[r];
            _mm512_storeu_si512(dst.add(i + 32 * r) as *mut __m512i, v);
            // eight groups of 64 bits
            let m = _mm512_test_epi64_mask(_mm512_movm_epi16(_mm512_cmpgt_epi16_mask(v, q)), _mm512_set1_epi64(-1));
            _mm512_storeu_si512(sums.add(c) as *mut __m512i, _mm512_maskz_compress_epi64(m, v));
            let ids = _mm512_add_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0), _mm512_set1_epi32(((i + 32 * r) / 4) as i32));
            _mm512_storeu_si512(nnz.add(c) as *mut __m512i, _mm512_maskz_compress_epi32(m as u16, ids));
            c += m.count_ones() as usize;
        }
        c
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn activate(sums: &[Four<i16>], scale: f32, x: &mut [Four<u8>]) {
        let (k, half, lo, hi) = (_mm512_set1_ps(scale), _mm512_set1_ps(0.5), _mm512_setzero_ps(), _mm512_set1_ps(127.0));
        for i in (0..x.len()).step_by(4) {
            let a = _mm256_loadu_si256(sums.as_ptr().add(i) as *const __m256i);
            let f = _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(a)), k), half);
            let y = _mm512_cvttps_epi32(_mm512_min_ps(_mm512_max_ps(f, lo), hi));
            _mm_storeu_si128(x.as_mut_ptr().add(i) as *mut __m128i, _mm512_cvtepi32_epi8(y));
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn layer2(x: &[Four<u8>], nnz: &[u32], w: &[i8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
        let mut j = 0;
        let h = out.len();
        let left = |j: usize| (h - j) / 16;
        // (registers, groups at a time): enough separate sums to hide the latency of dpbusd
        while left(j) >= 16 {
            sums::<16, 1>(j, x, nnz, w, scale, bias, out);
            j += 256;
        }
        if left(j) >= 8 {
            sums::<8, 2>(j, x, nnz, w, scale, bias, out);
            j += 128;
        }
        if left(j) >= 4 {
            sums::<4, 4>(j, x, nnz, w, scale, bias, out);
            j += 64;
        }
        if left(j) >= 2 {
            sums::<2, 4>(j, x, nnz, w, scale, bias, out);
            j += 32;
        }
        if left(j) >= 1 {
            sums::<1, 4>(j, x, nnz, w, scale, bias, out);
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn sums<const R: usize, const U: usize>(j: usize, x: &[Four<u8>], nnz: &[u32], w: &[i8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
        let out = out.as_mut_ptr();
        let h = scale.len();
        let mut acc = [[_mm512_setzero_si512(); R]; U];
        let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr().add(j * 4));
        let mut it = nnz.chunks_exact(U);
        let mut i = 0;
        for g in &mut it {
            for u in 0..U {
                let b = _mm512_set1_epi32(xp.add(i + u).read_unaligned());
                let p = wp.add(g[u] as usize * h * 4);
                for r in 0..R {
                    acc[u][r] = _mm512_dpbusd_epi32(acc[u][r], b, _mm512_loadu_si512(p.add(64 * r) as *const __m512i));
                }
            }
            i += U;
        }
        for (u, &g) in it.remainder().iter().enumerate() {
            let b = _mm512_set1_epi32(xp.add(i + u).read_unaligned());
            let p = wp.add(g as usize * h * 4);
            for r in 0..R {
                acc[0][r] = _mm512_dpbusd_epi32(acc[0][r], b, _mm512_loadu_si512(p.add(64 * r) as *const __m512i));
            }
        }
        for r in 0..R {
            let mut s = acc[0][r];
            for a in &acc[1..] {
                s = _mm512_add_epi32(s, a[r]);
            }
            let o = j + 16 * r;
            let f = _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(s), _mm512_loadu_ps(scale.as_ptr().add(o))), _mm512_loadu_ps(bias.as_ptr().add(o)));
            _mm512_storeu_ps(out.add(o), _mm512_max_ps(f, _mm512_setzero_ps()));
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Codes, Four};
    use std::arch::x86_64::*;

    /// By a mask of four 64-bit lanes: the numbers of its lanes from the low one on, a byte each.
    static GROUPS: [u32; 16] = {
        let mut t = [0u32; 16];
        let mut m = 0;
        while m < 16 {
            let (mut b, mut n) = (0, 0);
            while b < 4 {
                if m >> b & 1 != 0 {
                    t[m] |= b << (8 * n);
                    n += 1;
                }
                b += 1;
            }
            m += 1;
        }
        t
    };
    /// The same for `permutevar8x32`, which moves halves of such lanes.
    static FRONT: [[u8; 8]; 16] = {
        let mut t = [[0u8; 8]; 16];
        let mut m = 0;
        while m < 16 {
            let mut n = 0;
            while n < 4 {
                let g = (GROUPS[m] >> (8 * n) & 255) as u8;
                (t[m][2 * n], t[m][2 * n + 1]) = (2 * g, 2 * g + 1);
                n += 1;
            }
            m += 1;
        }
        t
    };

    #[target_feature(enable = "avx2,popcnt")]
    pub unsafe fn nearest(q: &Codes, qo: u64, cache: &[Codes], occ: &[u64]) -> (usize, u64) {
        let p = q.0.as_ptr() as *const __m256i;
        let (a, b) = (_mm256_load_si256(p), _mm256_load_si256(p.add(1)));
        super::nearest_with(qo, occ, |i| {
            let e = cache.get_unchecked(i).0.as_ptr() as *const __m256i;
            let lo = _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, _mm256_load_si256(e))) as u32 as u64;
            let hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(b, _mm256_load_si256(e.add(1)))) as u32 as u64;
            !(lo | hi << 32)
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,popcnt")]
    pub unsafe fn update(dst: &mut [i16], src: &[i16], w: &[i16], adds: &[u16], subs: &[u16], quiet: i16, nnz: &mut [u32], sums: &mut [Four<i16>]) -> usize {
        let n = dst.len();
        let mut c = 0;
        let mut i = 0;
        while i + 128 <= n {
            c = block::<8>(i, n, dst.as_mut_ptr(), src.as_ptr(), w.as_ptr(), adds, subs, quiet, nnz.as_mut_ptr(), sums.as_mut_ptr(), c);
            i += 128;
        }
        if i < n {
            c = block::<4>(i, n, dst.as_mut_ptr(), src.as_ptr(), w.as_ptr(), adds, subs, quiet, nnz.as_mut_ptr(), sums.as_mut_ptr(), c);
        }
        c
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn block<const R: usize>(i: usize, n: usize, dst: *mut i16, src: *const i16, w: *const i16, adds: &[u16], subs: &[u16], quiet: i16, nnz: *mut u32, sums: *mut Four<i16>, mut c: usize) -> usize {
        let mut v = [_mm256_setzero_si256(); R];
        for r in 0..R {
            v[r] = _mm256_loadu_si256(src.add(i + 16 * r) as *const __m256i);
        }
        for &f in adds {
            let p = w.add(f as usize * n + i);
            for r in 0..R {
                v[r] = _mm256_add_epi16(v[r], _mm256_loadu_si256(p.add(16 * r) as *const __m256i));
            }
        }
        for &f in subs {
            let p = w.add(f as usize * n + i);
            for r in 0..R {
                v[r] = _mm256_sub_epi16(v[r], _mm256_loadu_si256(p.add(16 * r) as *const __m256i));
            }
        }
        let q = _mm256_set1_epi16(quiet);
        for r in 0..R {
            let v = v[r];
            _mm256_storeu_si256(dst.add(i + 16 * r) as *mut __m256i, v);
            // four groups of 64 bits: a group's mask is 0 if none of its sums is larger
            let some = _mm256_cmpgt_epi16(v, q);
            let m = !_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(some, _mm256_setzero_si256()))) as usize & 15;
            let front = _mm256_cvtepu8_epi32(_mm_loadl_epi64(FRONT[m].as_ptr() as *const __m128i));
            _mm256_storeu_si256(sums.add(c) as *mut __m256i, _mm256_permutevar8x32_epi32(v, front));
            let ids = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(GROUPS[m] as i32));
            _mm_storeu_si128(nnz.add(c) as *mut __m128i, _mm_add_epi32(ids, _mm_set1_epi32(((i + 16 * r) / 4) as i32)));
            c += m.count_ones() as usize;
        }
        c
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn activate(sums: &[Four<i16>], scale: f32, x: &mut [Four<u8>]) {
        let (k, half, lo, hi) = (_mm256_set1_ps(scale), _mm256_set1_ps(0.5), _mm256_setzero_ps(), _mm256_set1_ps(127.0));
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for i in (0..x.len()).step_by(8) {
            let q = |g: usize| {
                let a = _mm256_cvtepi16_epi32(_mm_loadu_si128(sums.as_ptr().add(i + g) as *const __m128i));
                let f = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(a), k), half);
                _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(f, lo), hi))
            };
            let (ab, cd) = (_mm256_packs_epi32(q(0), q(2)), _mm256_packs_epi32(q(4), q(6)));
            let y = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(ab, cd), order);
            _mm256_storeu_si256(x.as_mut_ptr().add(i) as *mut __m256i, y);
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn sum32(all: __m256i) -> i32 {
        let x = _mm_add_epi32(_mm256_castsi256_si128(all), _mm256_extracti128_si256(all, 1));
        let x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0b01_00_11_10));
        _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_shuffle_epi32(x, 0b10_11_00_01)))
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot16(h: &[i16], w: &[i16]) -> i32 {
        // SAFETY: both have `h.len()` values, a multiple of 16.
        unsafe {
            let mut all = _mm256_setzero_si256();
            for i in (0..h.len()).step_by(16) {
                all = _mm256_add_epi32(all, _mm256_madd_epi16(_mm256_loadu_si256(w.as_ptr().add(i) as *const _), _mm256_loadu_si256(h.as_ptr().add(i) as *const _)));
            }
            sum32(all)
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn head8(h: &[i16], row: &[i8], add: &[&[i8]], cols: usize) -> i32 {
        // SAFETY: the caller's lengths: `h` and `row` alike, each of `add` `cols`, all multiples of 16.
        unsafe {
            let wide = |p: *const i8| _mm256_cvtepi8_epi16(_mm_loadu_si128(p as *const _));
            let mut all = _mm256_setzero_si256();
            for i in (0..cols).step_by(16) {
                let mut s = wide(row.as_ptr().add(i));
                for a in add {
                    s = _mm256_add_epi16(s, wide(a.as_ptr().add(i)));
                }
                all = _mm256_add_epi32(all, _mm256_madd_epi16(s, _mm256_loadu_si256(h.as_ptr().add(i) as *const _)));
            }
            for i in (cols..h.len()).step_by(16) {
                all = _mm256_add_epi32(all, _mm256_madd_epi16(wide(row.as_ptr().add(i)), _mm256_loadu_si256(h.as_ptr().add(i) as *const _)));
            }
            sum32(all)
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn rows8(h: &[i16], w: &[i8], rows: &[u16]) -> i32 {
        // SAFETY: the caller's rows of `h.len()` bytes lie in `w`; `h.len()` is a multiple of 16.
        unsafe {
            let mut all = _mm256_setzero_si256();
            for i in (0..h.len()).step_by(16) {
                let mut s = _mm256_setzero_si256();
                for &r in rows {
                    s = _mm256_add_epi16(s, _mm256_cvtepi8_epi16(_mm_loadu_si128(w.as_ptr().add(r as usize * h.len() + i) as *const _)));
                }
                all = _mm256_add_epi32(all, _mm256_madd_epi16(s, _mm256_loadu_si256(h.as_ptr().add(i) as *const _)));
            }
            sum32(all)
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dots(h: &[f32], rows: [&[f32]; 4]) -> [f32; 4] {
        let mut a = [_mm256_setzero_ps(); 4];
        for i in (0..h.len()).step_by(8) {
            let x = _mm256_loadu_ps(h.as_ptr().add(i));
            for k in 0..4 {
                a[k] = _mm256_add_ps(a[k], _mm256_mul_ps(x, _mm256_loadu_ps(rows[k].as_ptr().add(i))));
            }
        }
        let mut s = _mm_setzero_ps();
        for [mut p, mut q, mut r, mut t] in [a.map(|v| _mm256_castps256_ps128(v)), a.map(|v| _mm256_extractf128_ps::<1>(v))] {
            _MM_TRANSPOSE4_PS(&mut p, &mut q, &mut r, &mut t);
            s = _mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_add_ps(s, p), q), r), t);
        }
        let mut o = [0f32; 4];
        _mm_storeu_ps(o.as_mut_ptr(), s);
        o
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn layer2(x: &[Four<u8>], nnz: &[u32], w: &[i8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
        let mut j = 0;
        while out.len() - j >= 64 {
            sums::<8>(j, x, nnz, w, scale, bias, out);
            j += 64;
        }
        while j < out.len() {
            sums::<2>(j, x, nnz, w, scale, bias, out);
            j += 16;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sums<const R: usize>(j: usize, x: &[Four<u8>], nnz: &[u32], w: &[i8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
        let h = scale.len();
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_si256(); R];
        let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr().add(j * 4));
        for (i, &g) in nnz.iter().enumerate() {
            let b = _mm256_set1_epi32(xp.add(i).read_unaligned());
            let p = wp.add(g as usize * h * 4);
            for r in 0..R {
                let m = _mm256_maddubs_epi16(b, _mm256_loadu_si256(p.add(32 * r) as *const __m256i));
                acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(m, ones));
            }
        }
        for r in 0..R {
            let o = j + 8 * r;
            let f = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc[r]), _mm256_loadu_ps(scale.as_ptr().add(o))), _mm256_loadu_ps(bias.as_ptr().add(o)));
            _mm256_storeu_ps(out.as_mut_ptr().add(o), _mm256_max_ps(f, _mm256_setzero_ps()));
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Codes, Four};
    use std::arch::aarch64::*;
    use std::arch::asm;

    #[target_feature(enable = "neon")]
    pub unsafe fn nearest(q: &Codes, qo: u64, cache: &[Codes], occ: &[u64]) -> (usize, u64) {
        let bit = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        let v = vld1q_u8_x4(q.0.as_ptr());
        super::nearest_with(qo, occ, |i| {
            let e = vld1q_u8_x4(cache.get_unchecked(i).0.as_ptr());
            // equal squares as bits, gathered by three rounds of pairwise adds
            let a = vpaddq_u8(vandq_u8(vceqq_u8(v.0, e.0), bit), vandq_u8(vceqq_u8(v.1, e.1), bit));
            let b = vpaddq_u8(vandq_u8(vceqq_u8(v.2, e.2), bit), vandq_u8(vceqq_u8(v.3, e.3), bit));
            let c = vpaddq_u8(a, b);
            !vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(c, c)))
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub unsafe fn update(dst: &mut [i16], src: &[i16], w: &[i16], adds: &[u16], subs: &[u16], quiet: i16, nnz: &mut [u32], sums: &mut [Four<i16>]) -> usize {
        let n = dst.len();
        let mut c = 0;
        for i in (0..n).step_by(64) {
            let mut v = [vdupq_n_s16(0); 8];
            for r in 0..8 {
                v[r] = vld1q_s16(src.as_ptr().add(i + 8 * r));
            }
            for &f in adds {
                let p = w.as_ptr().add(f as usize * n + i);
                for r in 0..8 {
                    v[r] = vaddq_s16(v[r], vld1q_s16(p.add(8 * r)));
                }
            }
            for &f in subs {
                let p = w.as_ptr().add(f as usize * n + i);
                for r in 0..8 {
                    v[r] = vsubq_s16(v[r], vld1q_s16(p.add(8 * r)));
                }
            }
            for r in 0..8 {
                let v = v[r];
                vst1q_s16(dst.as_mut_ptr().add(i + 8 * r), v);
                // two groups of 64 bits, written always and counted if one of their sums is larger
                let some = vreinterpretq_u64_u32(vreinterpretq_u32_u16(vcgtq_s16(v, vdupq_n_s16(quiet))));
                let on = vtstq_u64(some, some);
                let first = ((i + 8 * r) / 4) as u32;
                vst1_s16(sums.as_mut_ptr().add(c) as *mut i16, vget_low_s16(v));
                *nnz.get_unchecked_mut(c) = first;
                c += (vgetq_lane_u64::<0>(on) & 1) as usize;
                vst1_s16(sums.as_mut_ptr().add(c) as *mut i16, vget_high_s16(v));
                *nnz.get_unchecked_mut(c) = first + 1;
                c += (vgetq_lane_u64::<1>(on) & 1) as usize;
            }
        }
        c
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn activate(sums: &[Four<i16>], scale: f32, x: &mut [Four<u8>]) {
        let q = |a: int16x4_t| {
            let f = vaddq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(a)), scale), vdupq_n_f32(0.5));
            // to u32 with saturation at 0 and truncation, then min 127
            vmovn_u32(vminq_u32(vcvtq_u32_f32(f), vdupq_n_u32(127)))
        };
        for i in (0..x.len()).step_by(4) {
            let s = vld1q_s16_x2(sums.as_ptr().add(i) as *const i16);
            let lo = vcombine_u16(q(vget_low_s16(s.0)), q(vget_high_s16(s.0)));
            let hi = vcombine_u16(q(vget_low_s16(s.1)), q(vget_high_s16(s.1)));
            vst1q_u8(x.as_mut_ptr().add(i) as *mut u8, vcombine_u8(vmovn_u16(lo), vmovn_u16(hi)));
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dots(h: &[f32], rows: [&[f32]; 4]) -> [f32; 4] {
        let mut a = [[vdupq_n_f32(0.0); 4]; 2];
        for i in (0..h.len()).step_by(8) {
            let x = vld1q_f32_x2(h.as_ptr().add(i));
            for k in 0..4 {
                let r = vld1q_f32_x2(rows[k].as_ptr().add(i));
                a[0][k] = vaddq_f32(a[0][k], vmulq_f32(x.0, r.0));
                a[1][k] = vaddq_f32(a[1][k], vmulq_f32(x.1, r.1));
            }
        }
        let mut s = vdupq_n_f32(0.0);
        for [p, q, r, t] in a {
            let (pq, rt) = (vtrnq_f32(p, q), vtrnq_f32(r, t));
            for (x, y) in [(pq.0, rt.0), (pq.1, rt.1)] {
                s = vaddq_f32(s, vcombine_f32(vget_low_f32(x), vget_low_f32(y)));
            }
            for (x, y) in [(pq.0, rt.0), (pq.1, rt.1)] {
                s = vaddq_f32(s, vcombine_f32(vget_high_f32(x), vget_high_f32(y)));
            }
        }
        let mut o = [0f32; 4];
        vst1q_f32(o.as_mut_ptr(), s);
        o
    }

    /// Four groups at a time over all outputs: the weights are read in four
    /// long runs, for they come from the second cache and their way from there
    /// takes most of the time.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn layer2(x: &[Four<u8>], nnz: &[u32], w: &[i8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
        const BLOCK: usize = 512;
        let h = out.len();
        for j in (0..h).step_by(BLOCK) {
            let n = (h - j).min(BLOCK) / 4;
            let mut acc = [vdupq_n_s32(0); BLOCK / 4];
            let row = |g: u32| w.as_ptr().add((g as usize * h + j) * 4);
            let four = |x: &Four<u8>| vreinterpretq_s8_s32(vdupq_n_s32(i32::from_ne_bytes(*x)));
            let dot = |mut a: int32x4_t, x: int8x16_t, w: int8x16_t| {
                asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) a, in(vreg) x, in(vreg) w, options(pure, nomem, nostack));
                a
            };
            let (mut gs, mut xs) = (nnz.chunks_exact(4), x.chunks_exact(4));
            for (g, x) in (&mut gs).zip(&mut xs) {
                let (p, q) = ([row(g[0]), row(g[1]), row(g[2]), row(g[3])], [four(&x[0]), four(&x[1]), four(&x[2]), four(&x[3])]);
                for (r, acc) in acc[..n].iter_mut().enumerate() {
                    let mut a = *acc;
                    for k in 0..4 {
                        a = dot(a, q[k], vld1q_s8(p[k].add(16 * r)));
                    }
                    *acc = a;
                }
            }
            for (&g, x) in gs.remainder().iter().zip(xs.remainder()) {
                let (p, q) = (row(g), four(x));
                for (r, a) in acc[..n].iter_mut().enumerate() {
                    *a = dot(*a, q, vld1q_s8(p.add(16 * r)));
                }
            }
            for r in 0..n {
                let o = j + 4 * r;
                let f = vaddq_f32(vmulq_f32(vcvtq_f32_s32(acc[r]), vld1q_f32(scale.as_ptr().add(o))), vld1q_f32(bias.as_ptr().add(o)));
                vst1q_f32(out.as_mut_ptr().add(o), vmaxq_f32(f, vdupq_n_f32(0.0)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng() -> impl FnMut() -> u64 {
        let mut s = 0x9E3779B97F4A7C15u64;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// Every kernel this CPU has matches the scalar one on random data,
    /// including the extremes, for all layer sizes in use.
    #[test]
    fn kernels_match_scalar() {
        let mut rnd = rng();
        let ks = available();
        println!("kernels {ks:?}");
        for &n in &[64usize, 192, 320, 512, 1024, 1536] {
            for t in 0..40 {
                let rows = 40;
                let full = t == 1;
                let w: Vec<i16> = (0..rows * n).map(|_| if full { rnd() as i16 } else { (rnd() % 801) as i16 - 400 }).collect();
                let src: Vec<i16> = (0..n).map(|_| (rnd() % 4001) as i16 - 2600).collect();
                let adds: Vec<u16> = (0..t % 23).map(|_| (rnd() % rows as u64) as u16).collect();
                let subs: Vec<u16> = (0..t % 7).map(|_| (rnd() % rows as u64) as u16).collect();
                let scale = [0.0620117, 0.01, 0.9][t % 3];
                let run = |k: Kernel| {
                    let (mut d, mut s, mut z) = (vec![0i16; n], vec![[0i16; 4]; n / 4 + 16], vec![0u32; n / 4 + 16]);
                    let c = update(k, &mut d, &src, &w, &adds, &subs, quiet(scale), &mut z, &mut s);
                    let mut x = vec![[0u8; 4]; c.next_multiple_of(16)];
                    activate(k, &s[..x.len()], scale, &mut x);
                    x.truncate(c);
                    z.truncate(c);
                    // the listed groups and no others have an activation
                    let mut all = vec![[0u8; 4]; n / 4];
                    z.iter().zip(&x).for_each(|(&g, x)| all[g as usize] = *x);
                    assert!(x.iter().all(|x| *x != [0; 4]) && all.iter().flatten().zip(&d).all(|(&x, &d)| x == act(d, scale)));
                    (d, x, z)
                };
                let want = run(Kernel::Scalar);
                for &k in &ks {
                    assert!(run(k) == want, "update n {n} t {t} {k:?}");
                }
                for &h in &[16usize, 32, 48, 128, 240, 256, 512, 528] {
                    let w2: Vec<i8> = (0..n * h).map(|_| if t == 0 { -127 } else { ((rnd() % 255) as i32 - 127) as i8 }).collect();
                    let x: Vec<Four<u8>> = if t == 0 { vec![[127; 4]; n / 4] } else { want.1.clone() };
                    let z: Vec<u32> = if t == 0 { (0..n as u32 / 4).collect() } else { want.2.clone() };
                    let s: Vec<f32> = (0..h).map(|_| (rnd() % 1000) as f32 * 1e-6).collect();
                    let b: Vec<f32> = (0..h).map(|_| (rnd() % 1000) as f32 * 1e-3 - 0.5).collect();
                    let run = |k: Kernel| {
                        let mut o = vec![0f32; h];
                        layer2(k, &x, &z, &w2, &s, &b, &mut o);
                        o
                    };
                    let want = run(Kernel::Scalar);
                    for &k in &ks {
                        assert!(run(k) == want, "layer2 n {n} h {h} t {t} {k:?}");
                    }
                    if t > 3 {
                        break;
                    }
                }
            }
        }
    }

    #[test]
    fn head8_matches_scalar() {
        let mut rnd = rng();
        for (n, cols) in [(16usize, 0usize), (64, 64), (256, 64), (256, 256)] {
            let h: Vec<i16> = (0..n).map(|i| if i % 3 == 0 { HEAD8_H as i16 } else { (rnd() % HEAD8_H as u64) as i16 }).collect();
            let mut v = |k: usize, top: usize| (0..k).map(|i| if i < top { 127 } else { (rnd() % 255) as i8 }).collect::<Vec<i8>>();
            let (w, m) = (v(n * 50, n), v(cols * 40, cols * 4));
            let b: Vec<f32> = (0..50).map(|i| i as f32 * 0.1).collect();
            let own: Vec<u16> = (0..37).map(|i| if i == 0 { 0 } else { (rnd() % 50) as u16 }).collect();
            let more: Vec<[u16; 4]> = (0..37).map(|i| if i == 0 { [0, 1, 2, 3] } else { std::array::from_fn(|_| (rnd() % 40) as u16) }).collect();
            for parts in if cols == 0 { 0..=0 } else { 0..=4 } {
                let run = |k| {
                    let mut o = vec![0f32; 37];
                    head8(k, &h, &w, &b, &own, &m, cols, &more, parts, 1e-6, &mut o);
                    o.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                };
                for k in available() {
                    assert_eq!(run(k), run(Kernel::Scalar), "{k:?}");
                }
                // the largest sum there is fits in 32 bits
                let most: i64 = h.iter().enumerate().map(|(c, &h)| h as i64 * 127 * (1 + if c < cols { parts as i64 } else { 0 })).sum();
                assert!(most < i32::MAX as i64 && (f32::from_bits(run(Kernel::Scalar)[0]) - most as f32 * 1e-6).abs() < 1e-3 * (1.0 + most as f32 * 1e-6));
            }
        }
    }

    #[test]
    fn head16_matches_scalar() {
        let mut rnd = rng();
        for n in [16usize, 64, 256] {
            let h: Vec<i16> = (0..n).map(|i| if i % 3 == 0 { ROWS_H as i16 } else { (rnd() % ROWS_H as u64) as i16 }).collect();
            let w: Vec<i16> = (0..n * 50).map(|i| if i < n { HEAD_W as i16 } else { (rnd() % (2 * HEAD_W as u64 + 1)) as i16 - HEAD_W as i16 }).collect();
            let b: Vec<f32> = (0..50).map(|i| i as f32 * 0.1).collect();
            let rows: Vec<u16> = (0..37).map(|i| if i == 0 { 0 } else { (rnd() % 50) as u16 }).collect();
            let run = |k| {
                let mut o = vec![0f32; 37];
                head16(k, &h, &w, &b, &rows, 1e-6, &mut o);
                o.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            };
            let most: i64 = n as i64 * ROWS_H as i64 * HEAD_W as i64;
            assert!(most < i32::MAX as i64);
            for k in available() {
                assert_eq!(run(k), run(Kernel::Scalar), "{k:?}");
            }
        }
    }

    #[test]
    fn rows8_matches_scalar() {
        let mut rnd = rng();
        for n in [16usize, 32, 256, 512] {
            let h: Vec<i16> = (0..n).map(|i| if i % 5 == 0 { ROWS_H as i16 } else { (rnd() % ROWS_H as u64) as i16 }).collect();
            let w: Vec<i8> = (0..n * 40).map(|i| if i < n * 4 { 127 } else { (rnd() % 255) as i8 }).collect();
            for parts in 1..=4 {
                let mut rows: Vec<[u16; 4]> = (0..30).map(|_| std::array::from_fn(|_| (rnd() % 40) as u16)).collect();
                rows[0] = [0, 1, 2, 3]; // the largest sum there is
                let run = |k| {
                    let mut o = vec![0.5f32; 30];
                    rows8(k, &h, &w, &rows, parts, 1e-4, &mut o);
                    o.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                };
                let sum: i64 = h.iter().map(|&h| h as i64 * 127 * parts as i64).sum();
                assert_eq!(f32::from_bits(run(Kernel::Scalar)[0]), 0.5 + sum as i32 as f32 * 1e-4);
                assert!(sum < i32::MAX as i64);
                for k in available() {
                    assert_eq!(run(k), run(Kernel::Scalar), "{k:?}");
                }
            }
        }
    }

    #[test]
    fn head_matches_scalar() {
        let mut rnd = rng();
        for n in [8usize, 32, 128, 256] {
            let mut v = |k: usize| (0..k).map(|_| (rnd() % 2001) as f32 * 1.3e-3 - 1.0).collect::<Vec<f32>>();
            let (h, w, b) = (v(n), v(n * 50), v(50));
            for m in 0..40 {
                let rows: Vec<u16> = (0..m).map(|_| (rnd() % 50) as u16).collect();
                let run = |k| {
                    let mut o = vec![0f32; m];
                    head(k, &h, &w, &b, &rows, &mut o);
                    o.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                };
                for k in available() {
                    assert_eq!(run(k), run(Kernel::Scalar), "{k:?}");
                }
            }
        }
    }

    #[test]
    fn nearest_matches_scalar() {
        let mut rnd = rng();
        for t in 0..300 {
            let mut code = |p: u64| Codes(std::array::from_fn(|_| if rnd() % 3 < p { (rnd() % 73) as u8 } else { 0 }));
            let q = code(1);
            let cache: Vec<Codes> = (0..1 + t % 70)
                .map(|i| {
                    let mut c = if i % 3 == 0 { code(2) } else { q };
                    c.0[(i * 7) % 64] ^= 1 + (i % 5) as u8;
                    c.0[(i * 11 + t) % 64] = 0;
                    c
                })
                .collect();
            let occ: Vec<u64> = cache.iter().map(|c| c.occupied()).collect();
            let want = nearest(Kernel::Scalar, &q, q.occupied(), &cache, &occ);
            assert_eq!(want.1, q.differ(&cache[want.0]));
            for k in available() {
                assert_eq!(nearest(k, &q, q.occupied(), &cache, &occ), want, "{k:?}");
            }
        }
    }
}
