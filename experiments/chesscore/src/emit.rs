//! Vector kernels that write one packed move per set bit of a target
//! bitboard. Each kernel writes the move `base + (sq << 6) + (with_sq ? sq : 0)`
//! (16-bit wrapping arithmetic) for every square `sq` of `targets`, in
//! ascending square order, exactly as the scalar loop in `movegen` does.
//! `base` carries the high marker bit, the move kind and either the origin
//! square (`with_sq = false`) or minus the square offset of the move
//! (`with_sq = true`, origin = `sq - delta`).
//!
//! Kernels may write past the moves they produce: callers guarantee
//! `MAX_EMIT_SLACK` writable `u16` slots beyond the last move.

/// Extra `u16` slots a kernel may write past its last move.
pub(crate) const MAX_EMIT_SLACK: usize = 32;

/// `sq << 6` per square, the destination field of a packed move.
#[allow(dead_code)]
static TO_FIELD: [u16; 64] = {
    let mut t = [0u16; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = (i as u16) << 6;
        i += 1;
    }
    t
};

/// The square index per square.
#[allow(dead_code)]
static SQ_FIELD: [u16; 64] = {
    let mut t = [0u16; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = i as u16;
        i += 1;
    }
    t
};

/// Scalar reference: the loop the vector kernels replace.
///
/// # Safety
/// `dst` must be valid for writes of `targets.count_ones()` `u16`s.
#[inline(always)]
pub(crate) unsafe fn write_scalar(dst: *mut u16, mut targets: u64, base: u16, with_sq: bool) -> usize {
    let mut n = 0;
    while targets != 0 {
        let sq = targets.trailing_zeros() as u16;
        targets &= targets - 1;
        let v = base.wrapping_add(sq << 6).wrapping_add(if with_sq { sq } else { 0 });
        // SAFETY: n < count_ones(targets), within the caller's guarantee.
        unsafe { dst.add(n).write(v) };
        n += 1;
    }
    n
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx512 {
    use std::arch::x86_64::*;

    /// AVX-512 with 16-bit compress (VBMI2): Ice Lake and later, Zen 4 and later.
    pub(crate) fn available() -> bool {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vbmi2")
    }

    /// VPCOMPRESSW over each 32-square half: all candidate moves of a half
    /// are built in one register and the selected lanes packed to the front,
    /// then stored with one unaligned 64-byte store.
    ///
    /// # Safety
    /// The CPU must support avx512f, avx512bw and avx512vbmi2 (`available()`),
    /// and `dst` must be valid for writes of `targets.count_ones() + 32` `u16`s.
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi2")]
    #[inline]
    pub(crate) unsafe fn write(dst: *mut u16, targets: u64, base: u16, with_sq: bool) -> usize {
        let lo = targets as u32;
        let hi = (targets >> 32) as u32;
        let n_lo = lo.count_ones() as usize;
        // SAFETY (all loads): TO_FIELD and SQ_FIELD hold 64 u16s = 128 bytes;
        // the loads read bytes 0..64 and 64..128.
        let add = _mm512_set1_epi16(base as i16);
        let (to_lo, to_hi) = unsafe {
            (
                _mm512_loadu_si512(super::TO_FIELD.as_ptr() as *const _),
                _mm512_loadu_si512(super::TO_FIELD.as_ptr().add(32) as *const _),
            )
        };
        let (mut v_lo, mut v_hi) = (_mm512_add_epi16(to_lo, add), _mm512_add_epi16(to_hi, add));
        if with_sq {
            let (sq_lo, sq_hi) = unsafe {
                (
                    _mm512_loadu_si512(super::SQ_FIELD.as_ptr() as *const _),
                    _mm512_loadu_si512(super::SQ_FIELD.as_ptr().add(32) as *const _),
                )
            };
            v_lo = _mm512_add_epi16(v_lo, sq_lo);
            v_hi = _mm512_add_epi16(v_hi, sq_hi);
        }
        if lo != 0 {
            // SAFETY: writes 32 u16s at dst; dst is valid for count + 32.
            unsafe { _mm512_storeu_si512(dst as *mut _, _mm512_maskz_compress_epi16(lo, v_lo)) };
        }
        if hi != 0 {
            // SAFETY: writes 32 u16s at dst + n_lo, n_lo <= count.
            unsafe { _mm512_storeu_si512(dst.add(n_lo) as *mut _, _mm512_maskz_compress_epi16(hi, v_hi)) };
        }
        n_lo + hi.count_ones() as usize
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon {
    use std::arch::aarch64::*;

    /// For each byte value, the positions of its set bits in ascending order,
    /// packed one per byte (unused bytes zero).
    static BYTE_BITS: [u64; 256] = {
        let mut t = [0u64; 256];
        let mut b = 0;
        while b < 256 {
            let mut packed = 0u64;
            let mut k = 0;
            let mut bit = 0;
            while bit < 8 {
                if b & (1 << bit) != 0 {
                    packed |= (bit as u64) << (8 * k);
                    k += 1;
                }
                bit += 1;
            }
            t[b] = packed;
            b += 1;
        }
        t
    };

    /// NEON has no compress instruction, so a table stands in for it: each
    /// non-empty rank byte of `targets` looks up its set-bit positions, which
    /// are widened to 16 bits, turned into 8 candidate moves and stored with
    /// one 16-byte store; the write pointer advances by the byte's popcount.
    ///
    /// # Safety
    /// `dst` must be valid for writes of `targets.count_ones() + 8` `u16`s.
    #[inline(always)]
    pub(crate) unsafe fn write(dst: *mut u16, mut targets: u64, base: u16, with_sq: bool) -> usize {
        let mut n = 0;
        // SAFETY (intrinsics): NEON is part of the aarch64 baseline.
        unsafe {
            let add = vdupq_n_u16(base);
            while targets != 0 {
                let shift = targets.trailing_zeros() & !7;
                let byte = ((targets >> shift) & 0xff) as usize;
                targets &= !(0xffu64 << shift);
                let sq = vaddq_u16(vmovl_u8(vcreate_u8(BYTE_BITS[byte])), vdupq_n_u16(shift as u16));
                let mut v = vaddq_u16(vshlq_n_u16::<6>(sq), add);
                if with_sq {
                    v = vaddq_u16(v, sq);
                }
                // SAFETY: writes 8 u16s at dst + n, n + 8 <= count + 8.
                vst1q_u16(dst.add(n), v);
                n += (byte as u32).count_ones() as usize;
            }
        }
        n
    }
}
