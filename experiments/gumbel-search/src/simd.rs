//! Integer kernels for the McNet trunk (22 Dec 2026). Three steps, each with
//! an AVX-512 VNNI, an AVX2, a NEON (`sdot`) and a scalar version that give
//! identical results; the version is chosen at run time.
//!
//! * [`nearest`]: which cached position differs from this one in the fewest
//!   layer-1 inputs (positions as 64 piece codes, 0 = empty square);
//! * [`update`]: that position's layer-1 sums plus and minus the rows of the
//!   changed inputs, and in the same pass the u8 activations and the list of
//!   nonzero groups of four;
//! * [`layer2`]: u8 activations x i8 weights as i32 sums, visiting only the
//!   nonzero groups (weights stored per group: `[group][output][4]`).
//!
//! * [`dots`]: an i16 vector times chosen i16 rows (the policy head: one row
//!   per legal move).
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

/// `dst = src + rows of adds - rows of subs` (wrapping i16; a row is
/// `w[f * n..][..n]`), then `x = (dst * scale + 0.5)` clipped to 0..=127, and
/// the indices of the nonzero groups of four of `x` go to `nnz`. Returns how
/// many. `n = dst.len()` is a multiple of 64; `nnz` needs `n / 4 + 16` places.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn update(k: Kernel, dst: &mut [i16], src: &[i16], w: &[i16], adds: &[u16], subs: &[u16], scale: f32, x: &mut [u8], nnz: &mut [u32]) -> usize {
    let n = dst.len();
    assert!(n % 64 == 0 && src.len() == n && x.len() == n && nnz.len() >= n / 4 + 16);
    assert!(adds.iter().chain(subs).all(|&f| (f as usize + 1) * n <= w.len()));
    match k {
        Kernel::Scalar => update_scalar(dst, src, w, adds, subs, scale, x, nnz),
        // SAFETY (all arms): features as in `nearest`; the sizes are checked above.
        #[cfg(target_arch = "aarch64")]
        Kernel::Neon => unsafe { neon::update(dst, src, w, adds, subs, scale, x, nnz) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2::update(dst, src, w, adds, subs, scale, x, nnz) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => unsafe { avx512::update(dst, src, w, adds, subs, scale, x, nnz) },
    }
}

#[allow(clippy::too_many_arguments)]
fn update_scalar(dst: &mut [i16], src: &[i16], w: &[i16], adds: &[u16], subs: &[u16], scale: f32, x: &mut [u8], nnz: &mut [u32]) -> usize {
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
    for (q, &d) in x.iter_mut().zip(dst.iter()) {
        *q = (d as f32 * scale + 0.5).clamp(0.0, 127.0) as u8;
    }
    let mut c = 0;
    for (i, g) in x.chunks_exact(4).enumerate() {
        if g != [0; 4] {
            nnz[c] = i as u32;
            c += 1;
        }
    }
    c
}

/// `out[j] = max(0, scale[j] * sum + bias[j])`, where `sum` is over the listed
/// groups g of `x[4g..4g + 4] . w[g][j]`. `out.len()` is a multiple of 16.
#[inline]
pub fn layer2(k: Kernel, x: &[u8], nnz: &[u32], w: &[i8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
    let h = out.len();
    assert!(h % 16 == 0 && scale.len() == h && bias.len() == h && w.len() == x.len() * h);
    debug_assert!(nnz.iter().all(|&g| (g as usize) < x.len() / 4));
    match k {
        Kernel::Scalar => {
            for j in 0..h {
                let s: i32 = nnz
                    .iter()
                    .map(|&g| (0..4).map(|b| x[g as usize * 4 + b] as i32 * w[(g as usize * h + j) * 4 + b] as i32).sum::<i32>())
                    .sum();
                out[j] = (s as f32 * scale[j] + bias[j]).max(0.0);
            }
        }
        // SAFETY (all arms): features as in `nearest`; sizes checked above,
        // and `update` lists only groups inside `x`.
        #[cfg(target_arch = "aarch64")]
        Kernel::Neon => unsafe { neon::layer2(x, nnz, w, scale, bias, out) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2::layer2(x, nnz, w, scale, bias, out) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => unsafe { avx512::layer2(x, nnz, w, scale, bias, out) },
    }
}

/// `out[i] = x . row rows[i]` of `w` (rows of `x.len()`, a
/// multiple of 64). The caller keeps `sum |x| |w|` below 2^31.
#[inline]
pub fn dots(k: Kernel, x: &[i16], w: &[i16], rows: &[u16], out: &mut [i32]) {
    let n = x.len();
    assert!(n % 64 == 0 && out.len() == rows.len() && rows.iter().all(|&r| (r as usize + 1) * n <= w.len()));
    match k {
        Kernel::Scalar => {
            for (o, &r) in out.iter_mut().zip(rows) {
                *o = x.iter().zip(&w[r as usize * n..]).map(|(&a, &b)| a as i32 * b as i32).sum();
            }
        }
        // SAFETY (all arms): features as in `nearest`; the rows are checked above.
        #[cfg(target_arch = "aarch64")]
        Kernel::Neon => unsafe { neon::dots(x, w, rows, out) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2::dots(x, w, rows, out) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => unsafe { avx512::dots(x, w, rows, out) },
    }
}

/// How many rows ahead `dots` prefetches (moves pick rows all over the table).
#[cfg(target_arch = "x86_64")]
const AHEAD: usize = 4;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_ahead(w: &[i16], rows: &[u16], i: usize, n: usize) {
    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    if let Some(&r) = rows.get(i + AHEAD) {
        for o in (0..n).step_by(32) {
            _mm_prefetch::<_MM_HINT_T0>(w.as_ptr().add(r as usize * n + o) as *const i8);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::Codes;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512bw,popcnt")]
    pub unsafe fn nearest(q: &Codes, qo: u64, cache: &[Codes], occ: &[u64]) -> (usize, u64) {
        let v = _mm512_load_si512(q.0.as_ptr() as *const __m512i);
        super::nearest_with(qo, occ, |i| _mm512_cmpneq_epi8_mask(v, _mm512_load_si512(cache.get_unchecked(i).0.as_ptr() as *const __m512i)))
    }

    /// Blocks of 256 lanes (8 registers), so that each row is read in runs.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,popcnt")]
    pub unsafe fn update(dst: &mut [i16], src: &[i16], w: &[i16], adds: &[u16], subs: &[u16], scale: f32, x: &mut [u8], nnz: &mut [u32]) -> usize {
        let n = dst.len();
        let mut c = 0;
        let mut i = 0;
        while i + 256 <= n {
            c = block::<8>(i, n, dst.as_mut_ptr(), src.as_ptr(), w.as_ptr(), adds, subs, scale, x.as_mut_ptr(), nnz.as_mut_ptr(), c);
            i += 256;
        }
        while i < n {
            c = block::<2>(i, n, dst.as_mut_ptr(), src.as_ptr(), w.as_ptr(), adds, subs, scale, x.as_mut_ptr(), nnz.as_mut_ptr(), c);
            i += 64;
        }
        c
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,popcnt")]
    unsafe fn block<const R: usize>(i: usize, n: usize, dst: *mut i16, src: *const i16, w: *const i16, adds: &[u16], subs: &[u16], scale: f32, x: *mut u8, nnz: *mut u32, mut c: usize) -> usize {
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
        let (k, half, lo, hi) = (_mm512_set1_ps(scale), _mm512_set1_ps(0.5), _mm512_setzero_ps(), _mm512_set1_ps(127.0));
        let q = |a: __m256i| {
            let f = _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(a)), k), half);
            _mm512_cvttps_epi32(_mm512_min_ps(_mm512_max_ps(f, lo), hi))
        };
        let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        let ids = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        for r in 0..R / 2 {
            let (a, b) = (v[2 * r], v[2 * r + 1]);
            _mm512_storeu_si512(dst.add(i + 64 * r) as *mut __m512i, a);
            _mm512_storeu_si512(dst.add(i + 64 * r + 32) as *mut __m512i, b);
            let ab = _mm512_packs_epi32(q(_mm512_castsi512_si256(a)), q(_mm512_extracti64x4_epi64::<1>(a)));
            let cd = _mm512_packs_epi32(q(_mm512_castsi512_si256(b)), q(_mm512_extracti64x4_epi64::<1>(b)));
            let y = _mm512_permutexvar_epi32(order, _mm512_packus_epi16(ab, cd));
            _mm512_storeu_si512(x.add(i + 64 * r) as *mut __m512i, y);
            let m = _mm512_test_epi32_mask(y, y);
            let id = _mm512_add_epi32(ids, _mm512_set1_epi32(((i + 64 * r) / 4) as i32));
            _mm512_storeu_si512(nnz.add(c) as *mut __m512i, _mm512_maskz_compress_epi32(m, id));
            c += m.count_ones() as usize;
        }
        c
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn dots(x: &[i16], w: &[i16], rows: &[u16], out: &mut [i32]) {
        let n = x.len();
        let ld = |p: *const i16| _mm512_loadu_si512(p as *const __m512i);
        for (i, &r) in rows.iter().enumerate() {
            super::prefetch_ahead(w, rows, i, n);
            let p = w.as_ptr().add(r as usize * n);
            let mut a = [_mm512_setzero_si512(); 4];
            let mut o = 0;
            while o < n {
                let s = o / 32 % 4;
                a[s] = _mm512_dpwssd_epi32(a[s], ld(x.as_ptr().add(o)), ld(p.add(o)));
                o += 32;
            }
            out[i] = _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(a[0], a[1]), _mm512_add_epi32(a[2], a[3])));
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn layer2(x: &[u8], nnz: &[u32], w: &[i8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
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
    unsafe fn sums<const R: usize, const U: usize>(j: usize, x: &[u8], nnz: &[u32], w: &[i8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
        let out = out.as_mut_ptr();
        let h = scale.len();
        let mut acc = [[_mm512_setzero_si512(); R]; U];
        let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr().add(j * 4));
        let mut it = nnz.chunks_exact(U);
        for g in &mut it {
            for u in 0..U {
                let b = _mm512_set1_epi32(xp.add(g[u] as usize).read_unaligned());
                let p = wp.add(g[u] as usize * h * 4);
                for r in 0..R {
                    acc[u][r] = _mm512_dpbusd_epi32(acc[u][r], b, _mm512_loadu_si512(p.add(64 * r) as *const __m512i));
                }
            }
        }
        for &g in it.remainder() {
            let b = _mm512_set1_epi32(xp.add(g as usize).read_unaligned());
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
    use super::Codes;
    use std::arch::x86_64::*;

    /// Positions of the set bits of each byte value, first ones first.
    static BITS: [[u8; 8]; 256] = {
        let mut t = [[0u8; 8]; 256];
        let mut m = 0;
        while m < 256 {
            let (mut b, mut n) = (0, 0);
            while b < 8 {
                if m >> b & 1 != 0 {
                    t[m][n] = b as u8;
                    n += 1;
                }
                b += 1;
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
    pub unsafe fn update(dst: &mut [i16], src: &[i16], w: &[i16], adds: &[u16], subs: &[u16], scale: f32, x: &mut [u8], nnz: &mut [u32]) -> usize {
        let n = dst.len();
        let mut c = 0;
        let mut i = 0;
        while i + 128 <= n {
            c = block::<8>(i, n, dst.as_mut_ptr(), src.as_ptr(), w.as_ptr(), adds, subs, scale, x.as_mut_ptr(), nnz.as_mut_ptr(), c);
            i += 128;
        }
        if i < n {
            c = block::<4>(i, n, dst.as_mut_ptr(), src.as_ptr(), w.as_ptr(), adds, subs, scale, x.as_mut_ptr(), nnz.as_mut_ptr(), c);
        }
        c
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn block<const R: usize>(i: usize, n: usize, dst: *mut i16, src: *const i16, w: *const i16, adds: &[u16], subs: &[u16], scale: f32, x: *mut u8, nnz: *mut u32, mut c: usize) -> usize {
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
        for r in 0..R {
            _mm256_storeu_si256(dst.add(i + 16 * r) as *mut __m256i, v[r]);
        }
        let (k, half, lo, hi) = (_mm256_set1_ps(scale), _mm256_set1_ps(0.5), _mm256_setzero_ps(), _mm256_set1_ps(127.0));
        let q = |a: __m128i| {
            let f = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(a)), k), half);
            _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(f, lo), hi))
        };
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for r in 0..R / 2 {
            let (a, b) = (v[2 * r], v[2 * r + 1]);
            let ab = _mm256_packs_epi32(q(_mm256_castsi256_si128(a)), q(_mm256_extracti128_si256::<1>(a)));
            let cd = _mm256_packs_epi32(q(_mm256_castsi256_si128(b)), q(_mm256_extracti128_si256::<1>(b)));
            let y = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(ab, cd), order);
            _mm256_storeu_si256(x.add(i + 32 * r) as *mut __m256i, y);
            let m = !_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(y, _mm256_setzero_si256()))) as usize & 255;
            let ids = _mm256_cvtepu8_epi32(_mm_loadl_epi64(BITS[m].as_ptr() as *const __m128i));
            _mm256_storeu_si256(nnz.add(c) as *mut __m256i, _mm256_add_epi32(ids, _mm256_set1_epi32(((i + 32 * r) / 4) as i32)));
            c += m.count_ones() as usize;
        }
        c
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dots(x: &[i16], w: &[i16], rows: &[u16], out: &mut [i32]) {
        let n = x.len();
        for (i, &r) in rows.iter().enumerate() {
            super::prefetch_ahead(w, rows, i, n);
            let p = w.as_ptr().add(r as usize * n);
            let mut a = _mm256_setzero_si256();
            for o in (0..n).step_by(16) {
                let m = _mm256_madd_epi16(_mm256_loadu_si256(x.as_ptr().add(o) as *const __m256i), _mm256_loadu_si256(p.add(o) as *const __m256i));
                a = _mm256_add_epi32(a, m);
            }
            let s = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256::<1>(a));
            let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
            out[i] = _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s)));
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn layer2(x: &[u8], nnz: &[u32], w: &[i8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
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
    unsafe fn sums<const R: usize>(j: usize, x: &[u8], nnz: &[u32], w: &[i8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
        let h = scale.len();
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_si256(); R];
        let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr().add(j * 4));
        for &g in nnz {
            let b = _mm256_set1_epi32(xp.add(g as usize).read_unaligned());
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
    use super::Codes;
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
    pub unsafe fn update(dst: &mut [i16], src: &[i16], w: &[i16], adds: &[u16], subs: &[u16], scale: f32, x: &mut [u8], nnz: &mut [u32]) -> usize {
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
            let q = |a: int16x4_t| {
                let f = vaddq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(a)), scale), vdupq_n_f32(0.5));
                // to u32 with saturation at 0 and truncation, then min 127
                vmovn_u32(vminq_u32(vcvtq_u32_f32(f), vdupq_n_u32(127)))
            };
            for r in 0..8 {
                vst1q_s16(dst.as_mut_ptr().add(i + 8 * r), v[r]);
            }
            for r in 0..4 {
                let (a, b) = (v[2 * r], v[2 * r + 1]);
                let lo = vcombine_u16(q(vget_low_s16(a)), q(vget_high_s16(a)));
                let hi = vcombine_u16(q(vget_low_s16(b)), q(vget_high_s16(b)));
                let y = vcombine_u8(vmovn_u16(lo), vmovn_u16(hi));
                vst1q_u8(x.as_mut_ptr().add(i + 16 * r), y);
                let g = vreinterpretq_u32_u8(y);
                let nz = vandq_u32(vtstq_u32(g, g), vdupq_n_u32(1));
                let mut t = [0u32; 4];
                vst1q_u32(t.as_mut_ptr(), nz);
                for (l, &on) in t.iter().enumerate() {
                    *nnz.get_unchecked_mut(c) = ((i + 16 * r) / 4 + l) as u32;
                    c += on as usize;
                }
            }
        }
        c
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dots(x: &[i16], w: &[i16], rows: &[u16], out: &mut [i32]) {
        let n = x.len();
        for (i, &r) in rows.iter().enumerate() {
            let p = w.as_ptr().add(r as usize * n);
            let mut a = [vdupq_n_s32(0); 4];
            for o in (0..n).step_by(16) {
                for k in 0..2 {
                    let (xv, wv) = (vld1q_s16(x.as_ptr().add(o + 8 * k)), vld1q_s16(p.add(o + 8 * k)));
                    a[2 * k] = vmlal_s16(a[2 * k], vget_low_s16(xv), vget_low_s16(wv));
                    a[2 * k + 1] = vmlal_high_s16(a[2 * k + 1], xv, wv);
                }
            }
            out[i] = vaddvq_s32(vaddq_s32(vaddq_s32(a[0], a[1]), vaddq_s32(a[2], a[3])));
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn layer2(x: &[u8], nnz: &[u32], w: &[i8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
        let mut j = 0;
        while out.len() - j >= 64 {
            sums::<16>(j, x, nnz, w, scale, bias, out);
            j += 64;
        }
        while out.len() - j >= 32 {
            sums::<8>(j, x, nnz, w, scale, bias, out);
            j += 32;
        }
        if j < out.len() {
            sums::<4>(j, x, nnz, w, scale, bias, out);
        }
    }

    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn sums<const R: usize>(j: usize, x: &[u8], nnz: &[u32], w: &[i8], scale: &[f32], bias: &[f32], out: &mut [f32]) {
        let h = scale.len();
        let mut acc = [vdupq_n_s32(0); R];
        let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr().add(j * 4));
        for &g in nnz {
            let b = vreinterpretq_s8_s32(vdupq_n_s32(xp.add(g as usize).read_unaligned()));
            let p = wp.add(g as usize * h * 4);
            for r in 0..R {
                let wv = vld1q_s8(p.add(16 * r));
                let mut a = acc[r];
                asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) a, in(vreg) b, in(vreg) wv, options(pure, nomem, nostack));
                acc[r] = a;
            }
        }
        for r in 0..R {
            let o = j + 4 * r;
            let f = vaddq_f32(vmulq_f32(vcvtq_f32_s32(acc[r]), vld1q_f32(scale.as_ptr().add(o))), vld1q_f32(bias.as_ptr().add(o)));
            vst1q_f32(out.as_mut_ptr().add(o), vmaxq_f32(f, vdupq_n_f32(0.0)));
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
                    let (mut d, mut x, mut z) = (vec![0i16; n], vec![0u8; n], vec![0u32; n / 4 + 16]);
                    let c = update(k, &mut d, &src, &w, &adds, &subs, scale, &mut x, &mut z);
                    z.truncate(c);
                    (d, x, z)
                };
                let want = run(Kernel::Scalar);
                for &k in &ks {
                    assert!(run(k) == want, "update n {n} t {t} {k:?}");
                }
                for &h in &[16usize, 32, 48, 128, 240, 256, 512] {
                    let w2: Vec<i8> = (0..n * h).map(|_| if t == 0 { -127 } else { ((rnd() % 255) as i32 - 127) as i8 }).collect();
                    let x: Vec<u8> = if t == 0 { vec![127; n] } else { want.1.clone() };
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
    fn dots_match_scalar() {
        let mut rnd = rng();
        for &n in &[64usize, 128, 256, 320, 512] {
            for t in 0..30 {
                // the largest weights whose sum still fits
                let m = ((i32::MAX as u64 / (n as u64 * 2047)) as i16).min(i16::MAX);
                let w: Vec<i16> = (0..n * 50).map(|_| if t == 0 { -m } else { (rnd() % (2 * m as u64 + 1)) as i16 - m }).collect();
                let x: Vec<i16> = (0..n).map(|_| if t == 0 { 2047 } else { (rnd() % 2048) as i16 }).collect();
                let rows: Vec<u16> = (0..1 + t).map(|_| (rnd() % 50) as u16).collect();
                let run = |k: Kernel| {
                    let mut o = vec![0; rows.len()];
                    dots(k, &x, &w, &rows, &mut o);
                    o
                };
                for k in available() {
                    assert_eq!(run(k), run(Kernel::Scalar), "n {n} t {t} {k:?}");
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
