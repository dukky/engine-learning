//! Integer dot-product kernels for the McNet layer 2 (21 Dec 2026): unsigned
//! 8-bit activations (0..=127) times signed 8-bit weights, i32 sums. Kernels:
//! NEON `sdot` (aarch64 with dotprod), AVX-512 VNNI `dpbusd` and AVX2 `maddubs` (x86-64), and a scalar
//! fallback; all give identical results (sums cannot overflow: x <= 127,
//! |w| <= 127, so a maddubs pair is at most 32258 < 32767). Runtime dispatch.

/// Which kernel `dot` uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Scalar,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Vnni,
}

pub fn detect() -> Kernel {
    if std::env::var("MCTS_SIMD").map(|v| v == "0").unwrap_or(false) {
        return Kernel::Scalar;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        return Kernel::Neon;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vnni") && std::env::var("MCTS_SIMD").as_deref() != Ok("avx2") {
        return Kernel::Vnni;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return Kernel::Avx2;
    }
    Kernel::Scalar
}

/// 4 dot products of `x` with rows `w0..w3`; lengths are multiples of 32.
#[inline]
pub fn dot4(k: Kernel, x: &[u8], w: [&[i8]; 4]) -> [i32; 4] {
    debug_assert!(x.len() % 32 == 0 && w.iter().all(|r| r.len() == x.len()));
    match k {
        Kernel::Scalar => dot4_scalar(x, w),
        #[cfg(target_arch = "aarch64")]
        // SAFETY: Neon is only chosen when dotprod is detected; lengths checked by the caller.
        Kernel::Neon => unsafe { dot4_neon(x, w) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: Avx2 is only chosen when avx2 is detected.
        Kernel::Avx2 => unsafe { dot4_avx2(x, w) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: Vnni is only chosen when avx512f and avx512vnni are detected.
        Kernel::Vnni => unsafe { dot4_vnni(x, w) },
    }
}

pub fn dot4_scalar(x: &[u8], w: [&[i8]; 4]) -> [i32; 4] {
    let mut r = [0i32; 4];
    for (o, row) in w.iter().enumerate() {
        r[o] = x.iter().zip(row.iter()).map(|(&a, &b)| a as i32 * b as i32).sum();
    }
    r
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot4_neon(x: &[u8], w: [&[i8]; 4]) -> [i32; 4] {
    use std::arch::aarch64::*;
    use std::arch::asm;
    let mut acc = [vdupq_n_s32(0); 4];
    let n = x.len();
    let mut i = 0;
    while i < n {
        let xv = vld1q_s8(x.as_ptr().add(i) as *const i8);
        for o in 0..4 {
            let wv = vld1q_s8(w[o].as_ptr().add(i));
            let mut a = acc[o];
            asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) a, in(vreg) xv, in(vreg) wv, options(pure, nomem, nostack));
            acc[o] = a;
        }
        i += 16;
    }
    [vaddvq_s32(acc[0]), vaddvq_s32(acc[1]), vaddvq_s32(acc[2]), vaddvq_s32(acc[3])]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot4_avx2(x: &[u8], w: [&[i8]; 4]) -> [i32; 4] {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_si256(); 4];
    let n = x.len();
    let mut i = 0;
    while i < n {
        let xv = _mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i);
        for o in 0..4 {
            let wv = _mm256_loadu_si256(w[o].as_ptr().add(i) as *const __m256i);
            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(xv, wv), ones);
            acc[o] = _mm256_add_epi32(acc[o], p);
        }
        i += 32;
    }
    let mut r = [0i32; 4];
    for o in 0..4 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(acc[o]), _mm256_extracti128_si256(acc[o], 1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        r[o] = _mm_cvtsi128_si32(s);
    }
    r
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn dot4_vnni(x: &[u8], w: [&[i8]; 4]) -> [i32; 4] {
    use std::arch::x86_64::*;
    let mut acc = [_mm512_setzero_si512(); 4];
    let n = x.len();
    // lengths are multiples of 32: 64 at a time, then a masked half block
    let mut i = 0;
    while i < n {
        let m: __mmask16 = if n - i >= 64 { 0xffff } else { 0x00ff };
        let xv = _mm512_maskz_loadu_epi32(m, x.as_ptr().add(i) as *const i32);
        for o in 0..4 {
            let wv = _mm512_maskz_loadu_epi32(m, w[o].as_ptr().add(i) as *const i32);
            acc[o] = _mm512_dpbusd_epi32(acc[o], xv, wv);
        }
        i += 64;
    }
    [
        _mm512_reduce_add_epi32(acc[0]),
        _mm512_reduce_add_epi32(acc[1]),
        _mm512_reduce_add_epi32(acc[2]),
        _mm512_reduce_add_epi32(acc[3]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel matches the scalar one on random data, including the extremes.
    #[test]
    fn kernels_match_scalar() {
        let mut s = 0x9E3779B97F4A7C15u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for &n in &[32usize, 64, 96, 512, 1024] {
            for t in 0..50 {
                let x: Vec<u8> = (0..n).map(|_| if t == 0 { 127 } else { (rnd() % 128) as u8 }).collect();
                let rows: Vec<Vec<i8>> = (0..4)
                    .map(|_| (0..n).map(|_| if t == 0 { -127 } else { (rnd() % 255) as i64 as i8 }).map(|v| v.max(-127)).collect())
                    .collect();
                let w = [&rows[0][..], &rows[1][..], &rows[2][..], &rows[3][..]];
                assert_eq!(dot4(detect(), &x, w), dot4_scalar(&x, w), "n {n} t {t} kernel {:?}", detect());
            }
        }
    }
}
