//! Pairwise NNUE head (docs/nnue-deeper-head.md, `nnue-trainer --head
//! pairwise` / `--head pairwise-skip`): per output bucket,
//! `H pairwise products -> H1 (16 or 32) -> 32 -> 1`, added to the SCReLU linear
//! output (or, with `SKIP`, replacing it). Compiled in with
//! `nnue::HEAD = true`; with the default (`false`) nothing here is reachable
//! and the net format is unchanged.
//!
//! Trainer semantics (all float, `a` = the accumulator in units of QA,
//! the trainer's forward is quantisation-aware, so it computes exactly the
//! integer function below up to float rounding):
//!
//! ```text
//! per perspective (stm first), i < H/2:
//!   x[i]  = round(clamp(a[i], 0, 1) * clamp(a[i + H/2], 0, 1) * QX)   0..=127, QX = 65025/512
//! z1 = b1 + (W1q · x) / (QX * 64)   (16)      W1q = round(64 W1) in -127..=127
//! z2 = b2 + W2 · sq(z1[..k])        (32)      sq(z) = clamp(z, 0, 1)^2, k = 16 (15 with SKIP)
//! out_head = b3 + W3 · sq(z2)  (+ z1[15] with SKIP)
//! eval_cp = 400 * (linear output + out_head)  (SKIP: the output bias only)
//! ```
//!
//! File: after the linear output biases, per bucket `W1 [16][H]`, b1 [16],
//! `W2 [32][16]`, b2 [32], W3 [32], b3, as i16 at `HEAD_Q` = 8192 (W1 is
//! a multiple of 1/64 there: `W1q * 128`).
//!
//! Inference:
//!
//! - L1 input: `x = (c[i] * c[i + H/2] + 256) >> 9`, `c` = the i16
//!   accumulator clamped to 0..=255 (u8, at most 127). SIMD: `mulhrs` /
//!   `sqrdmulh` of `c << 6` and `c`, which is that rounding exactly.
//! - Sparse L1 in i32: the input is scanned in 4-byte chunks and only
//!   nonzero chunks are multiplied: NEON `sdot`, AVX2 `maddubs` + `madd`
//!   (pair sums <= 2 * 127 * 127 fit i16: no saturation), AVX-VNNI /
//!   AVX512-VNNI `vpdpbusd` (runtime detected). All exact, so every target
//!   computes the same z1 bit for bit.
//! - L2 / L3 in f32 (like the trainer), fixed operation order (no fma
//!   contraction in Rust): the same on every target.
//! - Final: `round(400 * (linear + head))` to the nearest centipawn.

use super::{FtRow, BUCKETS, H, QA, QB, SCALE};
use crate::rel::{Extra, LANES};

/// Nets from `--head pairwise-skip` (no linear output; L1 neuron 15 is
/// the skip). Must match the net: the file sizes are the same.
pub(crate) const SKIP: bool = true;

/// L1 width: 16 (every net so far) or 32 (`nnue-trainer --features h1-32`
/// nets; a different file size). Every kernel handles both.
pub(crate) const H1: usize = 16;
pub(crate) const H2: usize = 32;
const _: () = assert!(H1 == 16 || H1 == 32);
/// i32 vectors of 8 L1 sums (x86 kernels).
#[allow(dead_code)]
const NV: usize = H1 / 8;
/// Export scale of every head parameter in the trainer's net file.
const HEAD_Q: f32 = 8192.0;
/// Pairwise inputs per perspective, and in all.
const HALF: usize = H / 2;
const N_IN: usize = H;

/// Where the two inputs of a pair product sit in a feature row, an
/// accumulator and the linear output weights: lane `lane(i)` holds neuron
/// `i` of the file. The products pair neurons `i` and `i + HALF`; on x86 the
/// two halves alternate in blocks of 32 lanes, so a kernel that walks both
/// reads every array front to back (one stream each, a whole cache line of
/// an 8-bit row per step) instead of at two places 768 lanes apart.
#[inline(always)]
pub(crate) const fn lane(i: usize) -> usize {
    if cfg!(target_arch = "x86_64") {
        let (half, j) = (i / HALF, i % HALF);
        j / 32 * 64 + half * 32 + j % 32
    } else {
        i
    }
}
/// 4-byte chunks of the L1 input.
pub(crate) const CHUNKS: usize = N_IN / 4;
/// i16 words per bucket in the file.
const BUCKET_WORDS: usize = H1 * N_IN + H1 + H2 * H1 + H2 + H2 + 1;
/// i16 words the head adds to the net file.
pub(crate) const HEAD_WORDS: usize = BUCKET_WORDS * BUCKETS;
/// z1 = Σ x w / Z1_DIV (x at 65025/512, w at 64).
const Z1_DIV: f32 = 65025.0 / 512.0 * 64.0;
/// L1 neurons that feed L2.
const KA: usize = if SKIP { H1 - 1 } else { H1 };

/// Storage position of L1 input byte `i` (and of its W1 column). On x86
/// the AVX2 kernels store `packus` output without the lane-fixing
/// permute, so within every 32 bytes the 4-byte chunks sit in the order
/// 0, 1, 4, 5, 2, 3, 6, 7 (an involution); W1 is laid out to match and the
/// scalar twins use the same layout. The L1 sums are integer, so the order
/// of the chunks changes nothing. Identity elsewhere.
#[inline(always)]
pub(crate) const fn slot(i: usize) -> usize {
    if cfg!(target_arch = "x86_64") {
        const P: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];
        i / 32 * 32 + P[i / 4 % 8] * 4 + i % 4
    } else {
        i
    }
}

/// W1 of one bucket, chunk-major: `.0[c*H1*4 + k*4 + j]` = W1q[k][4c + j],
/// so a chunk's weights are one 64-byte line (two with H1 = 32).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct W1Bucket(W1);

/// `n` zeroed elements of a table every evaluation reads. The buffer is
/// 2 MB even if the table is smaller, as only then it gets a huge page
/// (`HugeBuf`). On 4 KB pages the head's tables took ~15 TLB entries per
/// evaluation, which cost 1-2% on a virtual server.
///
/// # Safety
/// The all-zero bit pattern must be a valid `T`.
pub(crate) unsafe fn hot_table<T>(n: usize) -> chesscore::hugemem::HugeBuf<T> {
    // SAFETY: passed on to the caller.
    unsafe { chesscore::hugemem::HugeBuf::zeroed(n.max((2usize << 20).div_ceil(std::mem::size_of::<T>()))) }
}

/// ... and one chunk of zeros, which pads the list of nonzero chunks
/// (`padded`) so the x86 kernels need no remainder loop.
type W1 = [i8; (CHUNKS + 1) * H1 * 4];

/// W1 of one bucket split as `w + fix` (`w` is `HeadNet::w1[BUCKETS + b]`) for the AVX2 kernel that adds the
/// products of `k` chunks in i16 before widening them (`l1_avx2_merged`).
///
/// Invariant (`Merged::split`): for any `k` different chunks of `w`, the
/// adjacent weights `(w[0], w[1])` that `maddubs` sums into one i16 lane have
/// positive parts summing to at most `PAIR_MAX` over these chunks, and
/// negative parts likewise. With inputs in 0..=127 every partial sum of such
/// a lane is then within +-127 * 258 = +-32766: no saturation, no overflow.
/// Few weights are too large for that; they are in `fix`, added on its own.
#[cfg(target_arch = "x86_64")]
#[derive(Clone)]
struct Merged {
    k: usize,
    /// The weights taken out for neurons `8q..8q + 8`, per `q`.
    fix: [Vec<Fix>; NV],
}

/// The weights taken out of chunk `c`, for 8 neurons.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Clone)]
struct Fix {
    w: [i8; 32],
    c: usize,
}

#[cfg(target_arch = "x86_64")]
impl Merged {
    const PAIR_MAX: i32 = i16::MAX as i32 / 127;
    /// More fixes than this cost more than merging saves. With 105 nonzero
    /// chunks, four at a time instead of two save `NV * 26` multiply-adds, and
    /// two instead of one `NV * 52`; a fix costs two and a broadcast. (The
    /// December 2026 net: 0-10 fixes in the buckets merged by four.)
    const MAX_FIX: usize = 6 * NV;

    /// The split to use for `w1` (its `w` part goes to `w`), if any pays.
    fn new(w1: &W1Bucket, w: &mut W1Bucket) -> Option<Self> {
        // By four only where it pays (`fewer_lines`; tests build both).
        let by: &[usize] = if cfg!(test) || kernels::fewer_lines() { &[4, 2] } else { &[2] };
        by.iter().map(|&k| Self::split(k, w1, w)).find(|m| m.fix.iter().map(Vec::len).sum::<usize>() <= Self::MAX_FIX)
    }

    /// The split of `w1` for `k` chunks at a time; its `w` part goes to `w`.
    fn split(k: usize, w1: &W1Bucket, w: &mut W1Bucket) -> Self {
        const ROW: usize = H1 * 4;
        *w = *w1;
        let mut fix: [std::collections::BTreeMap<usize, [i8; 32]>; NV] = Default::default();
        for i in (0..ROW).step_by(2) {
            for neg in [false, true] {
                let part = |w: i8| if neg { -(w as i32) } else { w as i32 }.max(0);
                let mut by_size: Vec<(i32, usize)> =
                    w1.0.chunks_exact(ROW).enumerate().map(|(c, row)| (part(row[i]) + part(row[i + 1]), c)).collect();
                by_size.sort_unstable_by(|a, b| b.cmp(a));
                // Take out the fewest: the largest, until the next `k` fit.
                let fits = |n: &usize| by_size[*n..].iter().take(k).map(|v| v.0).sum::<i32>() <= Self::PAIR_MAX;
                let n = (0..).find(fits).unwrap();
                for &(_, c) in &by_size[..n] {
                    for j in i..i + 2 {
                        let v = &mut w.0[c * ROW + j];
                        if part(*v) > 0 {
                            fix[j / 32].entry(c).or_insert([0; 32])[j % 32] = std::mem::take(v);
                        }
                    }
                }
            }
        }
        Self { k, fix: fix.map(|f| f.into_iter().map(|(c, w)| Fix { w, c }).collect()) }
    }
}

/// Where a refresh stores its result: the finny entry it started from (`acc`),
/// the ply's accumulator (`out`), or both.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)] // AArch64: always both
pub(crate) enum Dest {
    Both,
    Entry,
    Ply,
}

/// The L1 input, and after it the padding chunk `CHUNKS`: always zero (only
/// `.0` is ever written), so listing it adds nothing to any sum.
#[repr(C, align(64))]
pub(crate) struct Input(pub(crate) [u8; N_IN], [u8; 64]);

impl Input {
    pub(crate) const fn new(x: [u8; N_IN]) -> Self {
        Input(x, [0; 64])
    }
}

/// The linear output weights of one bucket for one perspective.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct OutW {
    pub(crate) w: [i16; H],
    /// `w` in bytes for the 256-bit kernels, which read half the cache lines
    /// (exact for |w| <= 127, all they are used for). In `lane` order, the
    /// vectors `b0` (second half, pairs i..i + 16) and `a0` (first half)
    /// share 32 bytes, `b0` in the even ones, then so do `b1` and `a1`.
    /// On AArch64 (`neon`) plainly `w + 128`, to be read as u8.
    b: [i8; H],
    /// `w` in bytes, for CPUs with `usdot`.
    #[cfg(target_arch = "aarch64")]
    signed: [i8; H],
}

impl OutW {
    pub(crate) const ZERO: Self = Self {
        w: [0; H],
        b: [0; H],
        #[cfg(target_arch = "aarch64")]
        signed: [0; H],
    };

    pub(crate) fn new(w: &[i16]) -> Self {
        let mut o = Self { w: w.try_into().expect("H output weights"), ..Self::ZERO };
        #[cfg(target_arch = "aarch64")]
        for (i, &w) in w.iter().enumerate() {
            (o.b[i], o.signed[i]) = ((w as u8 ^ 0x80) as i8, w as i8);
        }
        #[cfg(not(target_arch = "aarch64"))]
        for (block, b) in w.chunks_exact(64).zip(o.b.chunks_exact_mut(64)) {
            for l in 0..32 {
                b[2 * l] = block[32 + l] as i8;
                b[2 * l + 1] = block[l] as i8;
            }
        }
        o
    }
}

/// The L1 input and its nonzero-chunk list (not zeroed per eval).
pub(crate) struct Scratch {
    pub(crate) x: Input,
    pub(crate) nnz: [u16; NNZ_BUF],
    pub(crate) n: usize,
    /// What the update adds to the accumulators' lanes before their activation, side to move first (`crate::rel`).
    pub(crate) rel: [*const Extra; 2],
}

impl Scratch {
    pub(crate) const fn new() -> Self {
        Scratch { x: Input::new([0; N_IN]), nnz: [0; NNZ_BUF], n: 0, rel: [&Extra::ZERO; 2] }
    }
}

thread_local! {
    // Boxed: `Input` needs 64-byte alignment, which macOS thread-local
    // storage does not honour (a debug build panicked on the misaligned
    // deref); the heap allocation does.
    static SCRATCH: Box<std::cell::UnsafeCell<Scratch>> = Box::new(std::cell::UnsafeCell::new(Scratch::new()));
}

/// The f32 tables come first and every row of them is a whole number of
/// cache lines, so no vector load of a row straddles two lines (in a plain
/// struct every 512-bit load did, and half of the 256-bit ones).
#[repr(C, align(64))]
#[derive(Clone)]
pub(crate) struct HeadNet {
    b1: [[f32; H1]; BUCKETS],
    /// Transposed, `w2[b][k][m]` = W2[m][k], so L2 is 16 broadcast-multiply-adds.
    w2: [[[f32; H2]; H1]; BUCKETS],
    b2: [[f32; H2]; BUCKETS],
    w3: [[f32; H2]; BUCKETS],
    b3: [f32; BUCKETS],
    /// Bucket `b`'s weights, then from `BUCKETS` on the `w` parts of `merged`.
    w1: chesscore::hugemem::HugeBuf<W1Bucket>,
    /// Per bucket, on CPUs whose L1 kernel is `l1_avx2::<0>` (else empty).
    #[cfg(target_arch = "x86_64")]
    merged: Vec<Option<Merged>>,
    /// The file words, for `to_bytes`.
    raw: Vec<i16>,
}
// The f32 tables are read as whole vectors: each starts on a cache line.
const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(HeadNet, b1) % 64 == 0 && offset_of!(HeadNet, w2) % 64 == 0);
    assert!(offset_of!(HeadNet, b2) % 64 == 0 && offset_of!(HeadNet, w3) % 64 == 0);
};

impl HeadNet {
    /// From the trainer's `HEAD_WORDS` i16 words (at `HEAD_Q`).
    pub(crate) fn from_words(raw: Vec<i16>) -> Self {
        assert_eq!(raw.len(), HEAD_WORDS);
        let mut h = Self {
            // SAFETY: all-zero is a valid array of i8.
            w1: unsafe { hot_table(2 * BUCKETS) },
            #[cfg(target_arch = "x86_64")]
            merged: Vec::new(),
            b1: [[0.0; H1]; BUCKETS],
            w2: [[[0.0; H2]; H1]; BUCKETS],
            b2: [[0.0; H2]; BUCKETS],
            w3: [[0.0; H2]; BUCKETS],
            b3: [0.0; BUCKETS],
            raw: Vec::new(),
        };
        let f = |v: i16| v as f32 / HEAD_Q;
        for b in 0..BUCKETS {
            let mut it = raw[b * BUCKET_WORDS..(b + 1) * BUCKET_WORDS].iter().copied();
            for k in 0..H1 {
                for i in 0..N_IN {
                    // W1q * 128 in the file (the trainer exports quantised W1);
                    // round anyway, so a non-QAT net still loads.
                    let v = it.next().unwrap() as i32;
                    let w = ((v + if v >= 0 { 64 } else { -64 }) / 128).clamp(-127, 127);
                    let p = slot(i);
                    h.w1[b].0[(p / 4) * H1 * 4 + k * 4 + p % 4] = w as i8;
                }
            }
            for k in 0..H1 {
                h.b1[b][k] = f(it.next().unwrap());
            }
            for m in 0..H2 {
                for k in 0..H1 {
                    h.w2[b][k][m] = f(it.next().unwrap());
                }
            }
            for m in 0..H2 {
                h.b2[b][m] = f(it.next().unwrap());
            }
            for m in 0..H2 {
                h.w3[b][m] = f(it.next().unwrap());
            }
            h.b3[b] = f(it.next().unwrap());
            debug_assert!(it.next().is_none());
        }
        #[cfg(target_arch = "x86_64")]
        if kernels::merges() {
            let (w1, w) = h.w1.split_at_mut(BUCKETS);
            h.merged = w1.iter().zip(w).map(|(w1, w)| Merged::new(w1, w)).collect();
        }
        h.raw = raw;
        h
    }

    #[allow(dead_code)] // to_bytes (tests)
    pub(crate) fn words(&self) -> &[i16] {
        &self.raw
    }

    /// The head's output for bucket `b`, in trainer units (1.0 = 400 cp).
    #[inline]
    pub(crate) fn forward(&self, b: usize, us: &[i16; H], them: &[i16; H]) -> f32 {
        SCRATCH.with(|s| {
            // SAFETY: the only borrow of this thread's scratch; forward
            // does not re-enter.
            let s = unsafe { &mut *s.get() };
            let n = kernels::activate(us, &mut s.x.0[..HALF], 0, &mut s.nnz, 0);
            let n = kernels::activate(them, &mut s.x.0[HALF..], HALF / 4, &mut s.nnz, n);
            self.l1_rest(b, &s.x, &mut s.nnz, n)
        })
    }

    /// `forward` on an input already in `s` (the fused update's output).
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn forward_scratch(&self, b: usize, s: &mut Scratch) -> f32 {
        self.l1_rest(b, &s.x, &mut s.nnz, s.n)
    }

    /// L1 on `x` (nonzero chunks `nnz[..n]`), then `rest`. On x86 one kernel
    /// per L1 flavour does both, so z1 stays in registers.
    #[inline(always)]
    fn l1_rest(&self, b: usize, x: &Input, nnz: &mut [u16; NNZ_BUF], n: usize) -> f32 {
        #[cfg(target_arch = "x86_64")]
        return kernels::l1_rest(self, b, x, nnz, n);
        #[cfg(not(target_arch = "x86_64"))]
        {
            let z1 = kernels::l1(self, b, x, &nnz[..n]);
            self.rest_fast(b, &z1)
        }
    }

    /// Scalar twin of `forward` (tests).
    #[cfg(test)]
    fn forward_scalar(&self, b: usize, us: &[i16; H], them: &[i16; H]) -> f32 {
        let mut x = Input::new([0; N_IN]);
        let mut nnz = [0u16; NNZ_BUF];
        let n = scalar::activate(us, &mut x.0[..HALF], 0, &mut nnz, 0);
        let n = scalar::activate(them, &mut x.0[HALF..], HALF / 4, &mut nnz, n);
        let z1 = scalar::l1(self, b, &x, &nnz[..n]);
        self.rest(b, &z1)
    }

    /// `rest`, explicitly vectorised where available (bit-identical; the
    /// fixture test checks `forward` against `forward_scalar`).
    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    fn rest_fast(&self, b: usize, z1: &[i32; H1]) -> f32 {
        #[cfg(target_arch = "aarch64")]
        return self.rest_neon(b, z1);
        #[cfg(not(target_arch = "aarch64"))]
        return self.rest(b, z1);
    }

    /// `rest` with explicit AVX2: the same f32 operations in the same
    /// order (separate mul and add, never fused), so bit-identical.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(dead_code)] // tests
    unsafe fn rest_avx2(&self, b: usize, z1: &[i32; H1]) -> f32 {
        use std::arch::x86_64::*;
        // SAFETY: AVX2 is enabled; in-bounds unaligned loads.
        unsafe {
            let p = z1.as_ptr() as *const __m256i;
            self.rest_avx2_v::<false>(b, std::array::from_fn(|q| _mm256_loadu_si256(p.add(q))))
        }
    }

    /// Callers enable AVX2 and, for WIDE, AVX-512F.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn rest_avx2_v<const WIDE: bool>(&self, b: usize, z1: [std::arch::x86_64::__m256i; NV]) -> f32 {
        use std::arch::x86_64::*;
        // SAFETY: fixed-size arrays, all accesses in bounds (unaligned loads).
        unsafe {
            let (zero, one) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
            let inv = _mm256_set1_ps(1.0 / Z1_DIV);
            let mut u = [zero; H1 / 8];
            for (q, u) in u.iter_mut().enumerate() {
                let zi = z1[q];
                let z = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(zi), inv), _mm256_loadu_ps(self.b1[b].as_ptr().add(8 * q)));
                let c = _mm256_min_ps(_mm256_max_ps(z, zero), one);
                *u = _mm256_mul_ps(c, c);
            }
            let z2: [__m256; H2 / 8] = if WIDE {
                // Each lane keeps its original accumulation order. Only the
                // output width changes. The caller enables AVX-512F.
                let mut accum = [
                    _mm512_loadu_ps(self.b2[b].as_ptr()),
                    _mm512_loadu_ps(self.b2[b].as_ptr().add(16)),
                ];
                let inputs = u.as_ptr().cast::<f32>();
                let weights = self.w2[b].as_ptr().cast::<f32>();
                let mut k = 0;
                while k < KA {
                    let x = _mm512_set1_ps(*inputs.add(k));
                    for (r, z) in accum.iter_mut().enumerate() {
                        *z = _mm512_add_ps(*z, _mm512_mul_ps(_mm512_loadu_ps(weights.add(H2 * k + 16 * r)), x));
                    }
                    k += 1;
                }
                [
                    _mm512_castps512_ps256(accum[0]),
                    _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(accum[0]))),
                    _mm512_castps512_ps256(accum[1]),
                    _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(accum[1]))),
                ]
            } else {
                // Broadcast each squared activation directly from its stored
                // lane (as the wide branch does), instead of first building
                // 32 shuffled copies on the stack.
                let inputs = u.as_ptr().cast::<f32>();
                let weights = self.w2[b].as_ptr().cast::<f32>();
                let mut z2 = [zero; H2 / 8];
                for (r, z) in z2.iter_mut().enumerate() {
                    *z = _mm256_loadu_ps(self.b2[b].as_ptr().add(8 * r));
                }
                // A plain counter: `for k in 0..KA` was compiled to ten
                // scalar instructions of loop control per two steps.
                let mut k = 0;
                while k < KA {
                    let uk = _mm256_set1_ps(*inputs.add(k));
                    for (r, z) in z2.iter_mut().enumerate() {
                        *z = _mm256_add_ps(*z, _mm256_mul_ps(_mm256_loadu_ps(weights.add(H2 * k + 8 * r)), uk));
                    }
                    k += 1;
                }
                z2
            };
            let mut t = [zero; H2 / 8];
            for r in 0..H2 / 8 {
                let c = _mm256_min_ps(_mm256_max_ps(z2[r], zero), one);
                t[r] = _mm256_mul_ps(_mm256_loadu_ps(self.w3[b].as_ptr().add(8 * r)), _mm256_mul_ps(c, c));
            }
            // The scalar tree: t[m] += t[m + w] for w = 16, 8 (whole
            // vectors), then 4, 2, 1 inside the first vector.
            let v = _mm256_add_ps(_mm256_add_ps(t[0], t[2]), _mm256_add_ps(t[1], t[3]));
            let q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            let h = _mm_add_ps(q, _mm_movehl_ps(q, q));
            let s = _mm_cvtss_f32(h) + _mm_cvtss_f32(_mm_shuffle_ps::<1>(h, h));
            let mut out = self.b3[b] + s;
            if SKIP {
                out += _mm256_extract_epi32::<7>(z1[NV - 1]) as f32 * (1.0 / Z1_DIV) + self.b1[b][H1 - 1];
            }
            out
        }
    }

    /// `rest` with explicit NEON: the same f32 operations in the same
    /// order (no fma), so bit-identical.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn rest_neon(&self, b: usize, z1: &[i32; H1]) -> f32 {
        use std::arch::aarch64::*;
        // SAFETY: fixed-size arrays, all accesses in bounds.
        unsafe {
            let (zero, one) = (vdupq_n_f32(0.0), vdupq_n_f32(1.0));
            let mut u = [0.0f32; H1];
            // Bit k: u[k] > 0. Lane l of vector q is bit 4 (q % 4) + l of m[q / 4].
            let mut m = [vdupq_n_u32(0); H1 / 16];
            let bits = vld1q_u32([1u32 << 28, 2 << 28, 4 << 28, 8 << 28].as_ptr());
            let inv = vdupq_n_f32(1.0 / Z1_DIV);
            for q in 0..H1 / 4 {
                let z = vaddq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(z1.as_ptr().add(4 * q))), inv), vld1q_f32(self.b1[b].as_ptr().add(4 * q)));
                let c = vminq_f32(vmaxq_f32(z, zero), one);
                vst1q_f32(u.as_mut_ptr().add(4 * q), vmulq_f32(c, c));
                m[q / 4] = vsriq_n_u32::<4>(vandq_u32(vcgtq_f32(c, zero), bits), m[q / 4]);
            }
            let w2 = &self.w2[b];
            let mut z2 = [vdupq_n_f32(0.0); H2 / 4];
            for (r, z) in z2.iter_mut().enumerate() {
                *z = vld1q_f32(self.b2[b].as_ptr().add(4 * r));
            }
            // The neurons that are off (12 of 32 on average) add w * 0 to every
            // z2, which changes no value; it can turn a -0 into +0, and the
            // clamp below does that anyway.
            let mut on = 0u32;
            for (q, &m) in m.iter().enumerate() {
                on |= (vaddvq_u32(m) >> 16) << (16 * q);
            }
            if SKIP {
                on &= !(1 << (H1 - 1));
            }
            while on != 0 {
                let k = on.trailing_zeros() as usize;
                on &= on - 1;
                let uk = vdupq_n_f32(u[k]);
                for (r, z) in z2.iter_mut().enumerate() {
                    *z = vaddq_f32(*z, vmulq_f32(vld1q_f32(w2[k].as_ptr().add(4 * r)), uk));
                }
            }
            let mut t = [vdupq_n_f32(0.0); H2 / 4];
            for r in 0..H2 / 4 {
                let c = vminq_f32(vmaxq_f32(z2[r], zero), one);
                t[r] = vmulq_f32(vld1q_f32(self.w3[b].as_ptr().add(4 * r)), vmulq_f32(c, c));
            }
            // The scalar tree: t[m] += t[m + w] for w = 16, 8, 4 (whole
            // vectors), then 2 and 1 inside the first vector.
            for r in 0..4 {
                t[r] = vaddq_f32(t[r], t[r + 4]);
            }
            for r in 0..2 {
                t[r] = vaddq_f32(t[r], t[r + 2]);
            }
            let v = vaddq_f32(t[0], t[1]);
            let v2 = vadd_f32(vget_low_f32(v), vget_high_f32(v));
            let s = vget_lane_f32::<0>(v2) + vget_lane_f32::<1>(v2);
            let mut out = self.b3[b] + s;
            if SKIP {
                out += z1[H1 - 1] as f32 * (1.0 / Z1_DIV) + self.b1[b][H1 - 1];
            }
            out
        }
    }

    /// b1, the L1 activation, L2 and L3 in f32 (fixed operation order).
    #[inline(always)]
    #[allow(dead_code)] // the reference on aarch64 (forward_scalar)
    fn rest(&self, b: usize, z1: &[i32; H1]) -> f32 {
        let mut z = [0.0f32; H1];
        for k in 0..H1 {
            z[k] = z1[k] as f32 * (1.0 / Z1_DIV) + self.b1[b][k];
        }
        let w2 = &self.w2[b];
        let mut z2 = self.b2[b];
        // (Skipping inactive neurons, ~8 of 16 on trained nets, measured no
        // faster: the dense loop vectorises.)
        for k in 0..KA {
            let c = z[k].clamp(0.0, 1.0);
            let u = c * c;
            for m in 0..H2 {
                z2[m] += w2[k][m] * u;
            }
        }
        let mut t = [0.0f32; H2];
        for m in 0..H2 {
            let c = z2[m].clamp(0.0, 1.0);
            t[m] = self.w3[b][m] * (c * c);
        }
        // Fixed pairwise tree (vectorises; same result everywhere).
        let mut w = H2 / 2;
        while w > 0 {
            for m in 0..w {
                t[m] += t[m + w];
            }
            w /= 2;
        }
        let mut out = self.b3[b] + t[0];
        if SKIP {
            out += z[H1 - 1];
        }
        out
    }
}

/// The nonzero-chunk index list, with room for an 8-index store past the end.
pub(crate) const NNZ_BUF: usize = CHUNKS + 8;

/// For an 8-bit mask of nonzero chunks, their positions (0..8) packed
/// first (unused slots 0), and how many there are.
#[cfg_attr(target_arch = "x86_64", allow(dead_code))] // x86 uses kernels::push8z
static NNZ_LUT8: [[u16; 8]; 256] = {
    let mut t = [[0u16; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut j, mut n) = (0, 0);
        while j < 8 {
            if m >> j & 1 == 1 {
                t[m][n] = j as u16;
                n += 1;
            }
            j += 1;
        }
        m += 1;
    }
    t
};
#[cfg_attr(target_arch = "x86_64", allow(dead_code))] // x86 uses kernels::push8z
static POP8: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut m = 0;
    while m < 256 {
        t[m] = (m as u32).count_ones() as u8;
        m += 1;
    }
    t
};

/// Append the nonzero chunks among `mask` (8 bits, chunks `c0..c0 + 8`):
/// one table load, one 8-lane add and one 16-byte store, no branches.
#[cfg_attr(target_arch = "x86_64", allow(dead_code))] // x86 uses kernels::push8z
#[inline(always)]
pub(crate) fn push8(nnz: &mut [u16; NNZ_BUF], n: usize, c0: usize, mask: u32) -> usize {
    let m = (mask & 0xFF) as usize;
    let mut v = NNZ_LUT8[m];
    for x in v.iter_mut() {
        *x += c0 as u16;
    }
    debug_assert!(n + 8 <= NNZ_BUF);
    // SAFETY: n <= CHUNKS, so n + 8 <= NNZ_BUF.
    unsafe { (nnz.as_mut_ptr().add(n) as *mut [u16; 8]).write_unaligned(v) };
    n + POP8[m] as usize
}

/// Linear output sum (`output_sum`, 0 with `SKIP`) + head output ->
/// clamped centipawns, replacing `nnue::finish` when the head is on,
/// rounded to the nearest centipawn like the trainer's float eval.
/// `lin_scale` is a power of two (`Network::out_scale`), so the products
/// and sums before the division are exact.
#[inline(always)]
pub(crate) fn finish(lin_b: i16, lin_scale: f64, sum: i64, head: f32, limit: i32) -> i32 {
    let lin = ((sum / QA as i64) as f64 * lin_scale + lin_b as f64) / (QA as i64 * QB as i64) as f64;
    let y = (lin + head as f64) * SCALE as f64;
    // y.round() (half away from zero) as trunc(y + copysign(0.5 - 2^-54, y)),
    // truncated by the conversion itself, then clamped in integers: the
    // same integer as round + f64 clamp + convert (this is how x86 lowers
    // `round` anyway; `finish_matches_reference` checks ties and near-ties),
    // with a shorter dependency chain from the head output to the score.
    let t = y + (0.5f64 - f64::EPSILON / 4.0).copysign(y);
    debug_assert!(t.is_finite() && t.abs() < 1e15);
    // SAFETY: y is finite and small (|lin| < 2^47, |head| is bounded by
    // the L3 weights), so t is in i64 range.
    let r = unsafe { t.to_int_unchecked::<i64>() };
    r.clamp(-limit as i64, limit as i64) as i32
}

/// The original `finish` (tests).
#[cfg(test)]
fn finish_reference(lin_b: i16, lin_scale: f64, sum: i64, head: f32, limit: i32) -> i32 {
    let lin = ((sum / QA as i64) as f64 * lin_scale + lin_b as f64) / (QA as i64 * QB as i64) as f64;
    let raw = ((lin + head as f64) * SCALE as f64).round();
    raw.clamp(-limit as f64, limit as f64) as i32
}

/// Scalar twins (the reference; the only kernels on other targets).
#[allow(dead_code)]
pub(crate) mod scalar {
    use super::*;

    /// One perspective's pairwise input into `out` (H/2 bytes), and its
    /// nonzero 4-byte chunks (numbered from `base`) appended to `nnz[n..]`;
    /// returns the new count.
    #[inline(always)]
    pub(crate) fn activate(acc: &[i16; H], out: &mut [u8], base: usize, nnz: &mut [u16; NNZ_BUF], mut n: usize) -> usize {
        for i in 0..HALF {
            let a = (acc[lane(i)] as i32).clamp(0, 255);
            let b = (acc[lane(i + HALF)] as i32).clamp(0, 255);
            out[slot(i)] = ((a * b + 256) >> 9) as u8;
        }
        for c in 0..HALF / 4 {
            if out[4 * c..4 * c + 4] != [0; 4] {
                nnz[n] = (base + c) as u16;
                n += 1;
            }
        }
        n
    }

    /// The incremental update `out = src + Σ adds - Σ subs` (wrapping), with
    /// `DOT` its SCReLU output sum against `w` (|w| <= 127, as
    /// `nnue::simd::update_dot`), and the pairwise input of `out` (as
    /// `activate`) in the same pass; returns the sum (0 without `DOT`) and
    /// the new nonzero-chunk count.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn update_pw<const DOT: bool>(
        out: &mut [i16; H],
        src: &[i16; H],
        adds: &[&[i16; H]],
        subs: &[&[i16; H]],
        w: &OutW,
        rel: &Extra,
        x: &mut [u8],
        base: usize,
        nnz: &mut [u16; NNZ_BUF],
        n: usize,
    ) -> (i64, usize) {
        update_pw_t::<DOT, [i16; H]>(out, src, adds, subs, w, rel, x, base, nnz, n)
    }

    /// `update_pw` for feature rows of type `T` (see `nnue::FtRow`).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn update_pw_t<const DOT: bool, T: FtRow>(
        out: &mut [i16; H],
        src: &[i16; H],
        adds: &[&T],
        subs: &[&T],
        w: &OutW,
        rel: &Extra,
        x: &mut [u8],
        base: usize,
        nnz: &mut [u16; NNZ_BUF],
        n: usize,
    ) -> (i64, usize) {
        let mut sum = 0i64;
        for i in 0..H {
            let mut v = src[i];
            for a in adds {
                v = v.wrapping_add(a.val(i));
            }
            for s in subs {
                v = v.wrapping_sub(s.val(i));
            }
            out[i] = v;
        }
        let all = rel.plus(out);
        if DOT {
            for (&v, &w) in all.iter().zip(&w.w) {
                let c = (v as i32).clamp(0, 255);
                sum += (c * w as i32 * c) as i64;
            }
        }
        (sum, activate(&all, x, base, nnz, n))
    }

    #[inline(always)]
    pub(crate) fn l1(net: &HeadNet, b: usize, x: &Input, nnz: &[u16]) -> [i32; H1] {
        let w = &net.w1[b].0;
        let mut z = [0i32; H1];
        for &c in nnz {
            let c = c as usize;
            for k in 0..H1 {
                let mut s = 0i32;
                for j in 0..4 {
                    s += x.0[4 * c + j] as i32 * w[c * H1 * 4 + k * 4 + j] as i32;
                }
                z[k] += s;
            }
        }
        z
    }
}

/// The byte kernels for AArch64 with `dotprod`.
#[cfg(target_arch = "aarch64")]
#[path = "nnue_head_neon.rs"]
mod neon;

#[cfg(target_arch = "aarch64")]
pub(crate) mod kernels {
    use super::*;
    use std::arch::aarch64::*;

    #[inline(always)]
    pub(crate) fn activate(acc: &[i16; H], out: &mut [u8], base: usize, nnz: &mut [u16; NNZ_BUF], mut n: usize) -> usize {
        assert!(out.len() == HALF && HALF % 64 == 0);
        // SAFETY: HALF % 64 == 0, all loads/stores in bounds.
        unsafe {
            let p = acc.as_ptr();
            // u8 clamp of 16 lanes (saturating narrow = clamp(0, 255)).
            let c = |o: usize| vqmovun_high_s16(vqmovun_s16(vld1q_s16(p.add(o))), vld1q_s16(p.add(o + 8)));
            // Chunk-nonzero bits enter at the top (lane l: bit 28 + l) and
            // move down 4 per group (sri), so 4 groups end at bit 16 + 4g + l.
            let bits = vld1q_u32([1u32 << 28, 2 << 28, 4 << 28, 8 << 28].as_ptr());
            // 64 inputs (16 chunks) per step; one horizontal add for the mask.
            for i in (0..HALF).step_by(64) {
                let mut m = vdupq_n_u32(0);
                for g in 0..4 {
                    let at = i + 16 * g;
                    let (a, b) = (c(at), c(at + HALF));
                    // (ab + 256) >> 9 = rounding ((ab >> 1) >> 8): ab + 256 is odd when ab is.
                    let lo = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vget_low_u8(a), vget_low_u8(b))));
                    let v = vrshrn_high_n_u16::<8>(lo, vshrq_n_u16::<1>(vmull_high_u8(a, b)));
                    vst1q_u8(out.as_mut_ptr().add(at), v);
                    let v32 = vreinterpretq_u32_u8(v);
                    m = vsriq_n_u32::<4>(vandq_u32(vtstq_u32(v32, v32), bits), m);
                }
                let mask = vaddvq_u32(m) >> 16;
                n = push8(nnz, n, base + i / 4, mask);
                n = push8(nnz, n, base + i / 4 + 8, mask >> 8);
            }
        }
        n
    }

    /// `scalar::update_pw` in one pass over lanes `i` and `i + H/2` (the
    /// pairs), with the update's values still in registers.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn update_pw<const DOT: bool>(
        out: &mut [i16; H],
        src: &[i16; H],
        adds: &[&[i16; H]],
        subs: &[&[i16; H]],
        w: &OutW,
        rel: &Extra,
        x: &mut [u8],
        base: usize,
        nnz: &mut [u16; NNZ_BUF],
        n: usize,
    ) -> (i64, usize) {
        update_pw_t::<DOT, [i16; H]>(out, src, adds, subs, w, rel, x, base, nnz, n)
    }

    /// `update_pw` for feature rows of type `T` (see `nnue::FtRow`).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn update_pw_t<const DOT: bool, T: FtRow>(
        out: &mut [i16; H],
        src: &[i16; H],
        adds: &[&T],
        subs: &[&T],
        w: &OutW,
        rel: &Extra,
        x: &mut [u8],
        base: usize,
        nnz: &mut [u16; NNZ_BUF],
        n: usize,
    ) -> (i64, usize) {
        if T::PAIR != 0 {
            // An x86 layout; never picked here (tests only).
            return scalar::update_pw_t::<DOT, T>(out, src, adds, subs, w, rel, x, base, nnz, n);
        }
        // Fixed row counts, so the row loops unroll.
        if T::NARROW && !T::LO2 && dotprod() {
            // SAFETY: the CPU features were checked.
            unsafe {
                match (adds.len(), subs.len(), DOT && i8mm()) {
                    (1, 1, true) => return neon::update_pw_mm::<DOT, 1, 1, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
                    (1, 2, true) => return neon::update_pw_mm::<DOT, 1, 2, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
                    (2, 2, true) => return neon::update_pw_mm::<DOT, 2, 2, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
                    (1, 1, _) => return neon::update_pw::<DOT, 1, 1, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
                    (1, 2, _) => return neon::update_pw::<DOT, 1, 2, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
                    (2, 2, _) => return neon::update_pw::<DOT, 2, 2, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
                    _ => {}
                }
            }
        }
        match (adds.len(), subs.len()) {
            (1, 1) => update_pw_n::<DOT, 1, 1, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
            (1, 2) => update_pw_n::<DOT, 1, 2, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
            (2, 2) => update_pw_n::<DOT, 2, 2, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
            _ => scalar::update_pw_t::<DOT, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn update_pw_n<const DOT: bool, const NA: usize, const NS: usize, T: FtRow>(
        out: &mut [i16; H],
        src: &[i16; H],
        adds: &[&T],
        subs: &[&T],
        w: &OutW,
        rel: &Extra,
        x: &mut [u8],
        base: usize,
        nnz: &mut [u16; NNZ_BUF],
        mut n: usize,
    ) -> (i64, usize) {
        assert!(x.len() == HALF && HALF % 64 == 0 && adds.len() == NA && subs.len() == NS);
        let (adds, subs) = (&adds[..NA], &subs[..NS]);
        // SAFETY: every offset is < H - 32 (lanes) or < HALF - 16 (bytes).
        unsafe {
            let (zero, qa) = (vdupq_n_s16(0), vdupq_n_s16(255));
            // Chunk-nonzero bits enter at the top (lane l: bit 28 + l) and
            // move down 4 per group (sri), so 4 groups end at bit 16 + 4g + l.
            let bits = vld1q_u32([1u32 << 28, 2 << 28, 4 << 28, 8 << 28].as_ptr());
            let mut s = [vdupq_n_s32(0); 8];
            let (o, sp) = (out.as_mut_ptr(), src.as_ptr());
            let mut masks = [vdupq_n_u32(0); HALF / 64];
            // 16 pairs per step (two vectors of each half: few live registers).
            // Single-register loads/stores, not the `_x2` forms: `ld1 {a, b}`
            // has no immediate offset, so the unrolled loop computed every
            // address separately; these become `ldp`/`stp` off one base.
            let ld2 = |p: *const i16| [vld1q_s16(p), vld1q_s16(p.add(8))];
            let row = |r: &T| r as *const T as *const i16;
            let delta2 = |at: usize| {
                let mut v = ld2(sp.add(at));
                if T::NARROW {
                    let d = super::super::ftp::neon::delta16(adds, subs, at);
                    v = [vaddq_s16(v[0], d[0]), vaddq_s16(v[1], d[1])];
                } else {
                    for a in adds {
                        let x = ld2(row(a).add(at));
                        v = [vaddq_s16(v[0], x[0]), vaddq_s16(v[1], x[1])];
                    }
                    for r in subs {
                        let x = ld2(row(r).add(at));
                        v = [vsubq_s16(v[0], x[0]), vsubq_s16(v[1], x[1])];
                    }
                }
                vst1q_s16(o.add(at), v[0]);
                vst1q_s16(o.add(at + 8), v[1]);
                if let Some(r) = Extra::at(at) {
                    let x = ld2(rel.0.as_ptr().add(r));
                    v = [vaddq_s16(v[0], x[0]), vaddq_s16(v[1], x[1])];
                }
                v
            };
            for i in (0..HALF).step_by(64) {
                let mut m = vdupq_n_u32(0);
                for g in 0..4 {
                    let at = i + 16 * g;
                    let lo = delta2(at);
                    let hi = delta2(at + HALF);
                    let v = if DOT {
                        let (wl, wh) = (ld2(w.w.as_ptr().add(at)), ld2(w.w.as_ptr().add(at + HALF)));
                        let mut cs = [zero; 4];
                        for (j, (v, wv)) in [(lo[0], wl[0]), (lo[1], wl[1]), (hi[0], wh[0]), (hi[1], wh[1])].into_iter().enumerate() {
                            let c = vminq_s16(vmaxq_s16(v, zero), qa);
                            cs[j] = c;
                            let cw = vmulq_s16(c, wv);
                            s[2 * j] = vmlal_s16(s[2 * j], vget_low_s16(cw), vget_low_s16(c));
                            s[2 * j + 1] = vmlal_high_s16(s[2 * j + 1], cw, c);
                        }
                        // The pairwise input from the same clamped lanes:
                        // sqrdmulh(c << 6, c') = (128 c c' + 2^15) >> 16
                        // = (c c' + 256) >> 9, no saturation (c, c' <= 255).
                        let p0 = vqrdmulhq_s16(vshlq_n_s16::<6>(cs[0]), cs[2]);
                        let p1 = vqrdmulhq_s16(vshlq_n_s16::<6>(cs[1]), cs[3]);
                        vuzp1q_u8(vreinterpretq_u8_s16(p0), vreinterpretq_u8_s16(p1))
                    } else {
                        let a = vqmovun_high_s16(vqmovun_s16(lo[0]), lo[1]);
                        let b = vqmovun_high_s16(vqmovun_s16(hi[0]), hi[1]);
                        let l = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vget_low_u8(a), vget_low_u8(b))));
                        vrshrn_high_n_u16::<8>(l, vshrq_n_u16::<1>(vmull_high_u8(a, b)))
                    };
                    vst1q_u8(x.as_mut_ptr().add(at), v);
                    let v32 = vreinterpretq_u32_u8(v);
                    m = vsriq_n_u32::<4>(vandq_u32(vtstq_u32(v32, v32), bits), m);
                }
                masks[i / 64] = m;
            }
            // The chunk list after the lane loop, off its critical path.
            for (j, &m) in masks.iter().enumerate() {
                let mask = vaddvq_u32(m) >> 16;
                n = push8(nnz, n, base + 16 * j, mask);
                n = push8(nnz, n, base + 16 * j + 8, mask >> 8);
            }
            let sum = if DOT { s.iter().map(|&v| vaddlvq_s32(v)).sum() } else { 0 };
            (sum, n)
        }
    }

    /// `neon::refresh_pw`; `None` (and nothing done) for rows that are not
    /// 8-bit and CPUs without the dot product.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn refresh_pw_t<const DOT: bool, const ACT: bool, T: FtRow>(
        acc: &mut [i16; H],
        out: &mut [i16; H],
        to: Dest,
        adds: &[&T],
        subs: &[&T],
        w: &OutW,
        rel: &Extra,
        x: &mut [u8],
        base: usize,
        nnz: &mut [u16; NNZ_BUF],
        n: usize,
    ) -> Option<(i64, usize)> {
        debug_assert!(to == Dest::Both, "these kernels always store to both");
        if !(T::NARROW && !T::LO2 && T::PAIR == 0 && dotprod()) {
            return None;
        }
        // SAFETY: the CPU features were checked.
        Some(unsafe {
            if DOT && i8mm() {
                neon::refresh_pw_mm::<DOT, ACT, T>(acc, out, adds, subs, w, rel, x, base, nnz, n)
            } else {
                neon::refresh_pw::<DOT, ACT, T>(acc, out, adds, subs, w, rel, x, base, nnz, n)
            }
        })
    }

    /// Every refresh kernel this CPU can run, by name (tests).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn refresh_pw_all<const DOT: bool, const ACT: bool, T: FtRow>(
        acc: &[i16; H],
        adds: &[&T],
        subs: &[&T],
        w: &OutW,
        rel: &Extra,
        base: usize,
        n: usize,
    ) -> Vec<(&'static str, Box<[i16; H]>, Box<[i16; H]>, Vec<u8>, i64, Vec<u16>)> {
        let (mut a, mut o) = (Box::new(*acc), Box::new([0i16; H]));
        let (mut x, mut nnz) = (vec![0u8; if ACT { HALF } else { 0 }], [0u16; NNZ_BUF]);
        match refresh_pw_t::<DOT, ACT, T>(&mut a, &mut o, Dest::Both, adds, subs, w, rel, &mut x, base, &mut nnz, n) {
            Some((sum, m)) => vec![("neon", a, o, x, sum, nnz[n..m].to_vec())],
            None => Vec::new(),
        }
    }

    #[inline(always)]
    fn dotprod() -> bool {
        if cfg!(target_feature = "dotprod") {
            return true;
        }
        static HAVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAVE.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
    }

    /// Not on the M1, which released Mac builds must run on: asked at run
    /// time. `RUSTDUCK_NO_I8MM=1` turns it off, to test the M1's kernels.
    #[inline(always)]
    fn i8mm() -> bool {
        static HAVE: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::arch::is_aarch64_feature_detected!("i8mm") && crate::env_var("NO_I8MM").is_err());
        *HAVE
    }

    #[inline(always)]
    pub(crate) fn l1(net: &HeadNet, b: usize, x: &Input, nnz: &[u16]) -> [i32; H1] {
        if dotprod() {
            // SAFETY: FEAT_DotProd is available.
            unsafe { l1_sdot(&net.w1[b].0, &x.0, nnz) }
        } else {
            scalar::l1(net, b, x, nnz)
        }
    }

    /// `acc += Σ_j x[4l+j] * w[4l+j]` per i32 lane (x <= 127, so signed).
    #[inline(always)]
    unsafe fn sdot(mut acc: int32x4_t, x: int8x16_t, w: int8x16_t) -> int32x4_t {
        // SAFETY: register-only instruction; callers enable dotprod.
        unsafe {
            std::arch::asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) acc, in(vreg) x, in(vreg) w, options(pure, nomem, nostack));
        }
        acc
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn l1_sdot(w: &W1, x: &[u8; N_IN], nnz: &[u16]) -> [i32; H1] {
        // SAFETY: every chunk index is < CHUNKS, so all loads are in bounds.
        unsafe {
            // Two chunks in flight: 2 * H1 / 4 accumulators hide the sdot latency.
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
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod kernels {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    pub(crate) fn avx2() -> bool {
        if cfg!(target_feature = "avx2") {
            return true;
        }
        static HAVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAVE.get_or_init(|| is_x86_feature_detected!("avx2"))
    }

    /// 0 = AVX2 maddubs, 1 = AVX-VNNI, 2 = AVX512-VNNI (+VL).
    /// `RUSTDUCK_NO_AVXVNNI` picks 2 on CPUs with both, so one CPU can train
    /// every path in scripts/build-pgo.sh.
    #[inline(always)]
    fn vnni() -> u8 {
        static HAVE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *HAVE.get_or_init(|| {
            if crate::env_var("NO_VNNI").is_ok() {
                0
            } else if is_x86_feature_detected!("avxvnni") && crate::env_var("NO_AVXVNNI").is_err() {
                1
            } else if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") {
                2
            } else {
                0
            }
        })
    }

    /// Whether `l1_rest` uses the AVX2 kernel without VNNI.
    pub(crate) fn merges() -> bool {
        avx2() && pw512() != 2 && vnni() == 0
    }

    #[inline(always)]
    pub(crate) fn activate(acc: &[i16; H], out: &mut [u8], base: usize, nnz: &mut [u16; NNZ_BUF], n: usize) -> usize {
        if avx2() {
            // SAFETY: AVX2 is available.
            unsafe { activate_avx2(acc, out, base, nnz, n) }
        } else {
            scalar::activate(acc, out, base, nnz, n)
        }
    }

    #[allow(dead_code)] // tests (the engine uses l1_rest)
    #[inline(always)]
    pub(crate) fn l1(net: &HeadNet, b: usize, x: &Input, nnz: &[u16]) -> [i32; H1] {
        if !avx2() {
            return scalar::l1(net, b, x, nnz);
        }
        let w = &net.w1[b].0;
        let mut list = [0; NNZ_BUF];
        list[..nnz.len()].copy_from_slice(nnz);
        let nnz = padded::<8>(&mut list, nnz.len());
        // SAFETY: AVX2 (and, per branch, the VNNI flavour) is available.
        unsafe {
            match vnni() {
                1 => l1_v1(w, x, nnz),
                2 => l1_v2(w, x, nnz),
                _ => l1_v0(w, x, nnz),
            }
        }
    }

    /// `nnz[..n]` padded with the zero chunk to a multiple of `K` (2, 4 or 8)
    /// entries, the number of chunks a kernel takes per step: no remainder
    /// loop, whose branches depend on `n % K` and are mispredicted.
    #[inline(always)]
    fn padded<const K: usize>(nnz: &mut [u16; NNZ_BUF], n: usize) -> &[u16] {
        const { assert!(K == 2 || K == 4 || K == 8) };
        nnz[n..n + 8].fill(CHUNKS as u16);
        &nnz[..n.next_multiple_of(K)]
    }

    /// `net.rest(b, &l1(net, b, x, &nnz[..n]))`, one kernel per L1 flavour.
    #[inline(always)]
    pub(crate) fn l1_rest(net: &HeadNet, b: usize, x: &Input, nnz: &mut [u16; NNZ_BUF], n: usize) -> f32 {
        if !avx2() {
            return net.rest(b, &scalar::l1(net, b, x, &nnz[..n]));
        }
        // SAFETY: AVX2 (and, per branch, the VNNI flavour) is available;
        // pw512() == 2 implies AVX512-F, BW and VNNI.
        unsafe {
            if pw512() == 2 {
                return l1_rest_v3(net, b, x, padded::<F512>(nnz, n));
            }
            match vnni() {
                1 => l1_rest_v1(net, b, x, padded::<{ in_flight(1) }>(nnz, n)),
                2 => l1_rest_v2(net, b, x, padded::<{ in_flight(2) }>(nnz, n)),
                _ => l1_rest_v0(net, b, x, nnz, n),
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn l1_rest_v0(net: &HeadNet, b: usize, x: &Input, nnz: &mut [u16; NNZ_BUF], n: usize) -> f32 {
        // SAFETY: AVX2 is enabled.
        unsafe {
            let z1 = match net.merged.get(b) {
                Some(Some(m)) if m.k == 4 => l1_avx2_merged::<4>(&net.w1[BUCKETS + b].0, m, x, padded::<4>(nnz, n)),
                Some(Some(m)) => l1_avx2_merged::<2>(&net.w1[BUCKETS + b].0, m, x, padded::<2>(nnz, n)),
                _ => l1_avx2::<0, 2>(&net.w1[b].0, x, padded::<2>(nnz, n)),
            };
            net.rest_avx2_v::<false>(b, z1)
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn l1_rest_v1(net: &HeadNet, b: usize, x: &Input, nnz: &[u16]) -> f32 {
        // SAFETY: AVX-VNNI is enabled.
        unsafe { net.rest_avx2_v::<false>(b, l1_avx2::<1, { in_flight(1) }>(&net.w1[b].0, x, nnz)) }
    }

    #[target_feature(enable = "avx2,avx512f,avx512vnni,avx512vl")]
    unsafe fn l1_rest_v2(net: &HeadNet, b: usize, x: &Input, nnz: &[u16]) -> f32 {
        // SAFETY: AVX512-VNNI + VL are enabled.
        unsafe { net.rest_avx2_v::<false>(b, l1_avx2::<2, { in_flight(2) }>(&net.w1[b].0, x, nnz)) }
    }

    /// `l1_rest` with 512-bit AVX512-VNNI: used where the 512-bit fused
    /// update is (`pw512() == 2`, Zen 5), so the same CPUs.
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    unsafe fn l1_rest_v3(net: &HeadNet, b: usize, x: &Input, nnz: &[u16]) -> f32 {
        // SAFETY: AVX512-VNNI (+F, BW) is enabled.
        unsafe { net.rest_avx2_v::<true>(b, l1_avx512(&net.w1[b].0, x, nnz)) }
    }

    /// zmm vectors of a chunk's weights, and chunks per step in `l1_avx512`:
    /// 8 sums in all. At one chunk a cycle, which is what two vector loads a
    /// cycle allow, `vpdpbusd` (4 cycles) keeps 4 sums busy without any slack.
    const NZ: usize = NV / 2;
    const F512: usize = 8 / NZ;

    /// `l1_avx2` with zmm registers: a chunk's H1 * 4 weight bytes are
    /// H1 / 16 zmm vectors (zmm q = the ymm vectors 2q and 2q + 1), `F512`
    /// chunks in flight. The i32 sums are exact, so the result equals
    /// `l1_avx2`'s in any order of the additions.
    #[inline(always)]
    unsafe fn l1_avx512(w: &W1, x: &Input, nnz: &[u16]) -> [__m256i; NV] {
        debug_assert!(nnz.len() % F512 == 0);
        // SAFETY: the list comes from `padded::<F512>`: its length is a
        // multiple of F512 and every index is <= CHUNKS, the padding chunk of
        // `x` and `w`, so all loads are in bounds; callers enable AVX512-VNNI
        // (+F, BW).
        unsafe {
            let mut a = [[_mm512_setzero_si512(); NZ]; F512];
            let xp = x as *const Input as *const i32;
            let wp = w.as_ptr() as *const __m512i;
            // Pointers, not an index: that was compiled to four instructions
            // of loop control per step.
            let (mut p, end) = (nnz.as_ptr(), nnz.as_ptr().add(nnz.len()));
            while p != end {
                for (k, ak) in a.iter_mut().enumerate() {
                    let c = *p.add(k) as usize;
                    let xv = _mm512_set1_epi32(xp.add(c).read_unaligned());
                    for (q, aq) in ak.iter_mut().enumerate() {
                        *aq = _mm512_dpbusd_epi32(*aq, xv, _mm512_loadu_si512(wp.add(NZ * c + q)));
                    }
                }
                // Its origin hidden, the loop cannot be unrolled: the compiler
                // would put half of the lists through an extra step first, on a
                // branch as hard to predict as the one `padded` is there to avoid.
                p = own_pointer(p.add(F512));
            }
            // Pairwise: log2(F512) additions deep.
            let mut n = F512;
            while n > 1 {
                n /= 2;
                for k in 0..n {
                    for q in 0..NZ {
                        a[k][q] = _mm512_add_epi32(a[k][q], a[k + n][q]);
                    }
                }
            }
            std::array::from_fn(|q| {
                let z = a[0][q / 2];
                if q % 2 == 0 {
                    _mm512_castsi512_si256(z)
                } else {
                    _mm512_extracti64x4_epi64::<1>(z)
                }
            })
        }
    }

    #[allow(dead_code)] // tests (the engine uses l1_rest)
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    unsafe fn l1_v3(w: &W1, x: &Input, nnz: &[u16]) -> [i32; H1] {
        // SAFETY: AVX512-VNNI (+F, BW) is enabled.
        unsafe { store_z1(l1_avx512(w, x, nnz)) }
    }

    /// The activation step of the 256-bit kernels: the updated lanes `a0`, `a1`
    /// (first half) and `b0`, `b1` (second half) of the pairs `i..i + 32`.
    /// Stores the pair products `(a * b + 256) >> 9` of the lanes clamped to
    /// 0..=255, and with `DOT` adds the output sum `c * c * w` of the clamped
    /// lanes to `sum`. The nonzero chunks are listed later (`list_chunks`).
    ///
    /// Clamping by `packus` and unpacking gives a lane `c` both as is and as
    /// `c << 8`, so nothing is shifted, and one vector of byte weights serves
    /// two vectors of lanes: `maddubs` of `c` takes the even bytes, of
    /// `c << 8` the odd ones, each times 0 for the other. |c * w| <= 255 * 127
    /// fits i16.
    macro_rules! activate256 {
        ($dot:expr, $v:expr, $a0:expr, $a1:expr, $b0:expr, $b1:expr, $w:expr, $x:expr, $i:expr, $sum:ident) => {{
            let z = _mm256_setzero_si256();
            let i: usize = $i;
            let (pa, pb) = (_mm256_packus_epi16($a0, $a1), _mm256_packus_epi16($b0, $b1));
            let (a0h, a1h) = (_mm256_unpacklo_epi8(z, pa), _mm256_unpackhi_epi8(z, pa));
            let (b0, b1) = (_mm256_unpacklo_epi8(pb, z), _mm256_unpackhi_epi8(pb, z));
            if $dot {
                let (a0, a1) = (_mm256_unpacklo_epi8(pa, z), _mm256_unpackhi_epi8(pa, z));
                let w0 = _mm256_load_si256($w.b.as_ptr().add(2 * i) as *const __m256i);
                let w1 = _mm256_load_si256($w.b.as_ptr().add(2 * i + 32) as *const __m256i);
                if $v == 0 {
                    // Two sums: more would only take registers the update needs.
                    $sum[0] = _mm256_add_epi32($sum[0], _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(a0h, w0), a0), _mm256_madd_epi16(_mm256_maddubs_epi16(b0, w0), b0)));
                    $sum[1] = _mm256_add_epi32($sum[1], _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(a1h, w1), a1), _mm256_madd_epi16(_mm256_maddubs_epi16(b1, w1), b1)));
                } else {
                    // Four sums: with VNNI each is a dependent vpdpwssd chain.
                    $sum[0] = dpwssd::<$v>($sum[0], _mm256_maddubs_epi16(a0h, w0), a0);
                    $sum[1] = dpwssd::<$v>($sum[1], _mm256_maddubs_epi16(a1h, w1), a1);
                    $sum[2] = dpwssd::<$v>($sum[2], _mm256_maddubs_epi16(b0, w0), b0);
                    $sum[3] = dpwssd::<$v>($sum[3], _mm256_maddubs_epi16(b1, w1), b1);
                }
            }
            // (a << 8) * b >> 16 = ab >> 8 <= 254, and the rounding average
            // with 0 is (y + 1) >> 1: together (ab + 256) >> 9.
            let y = _mm256_packus_epi16(_mm256_mulhi_epu16(a0h, b0), _mm256_mulhi_epu16(a1h, b1));
            let v = _mm256_avg_epu8(y, z); // chunks in `slot` order
            _mm256_storeu_si256($x.as_mut_ptr().add(i) as *mut __m256i, v);
        }};
    }

    #[target_feature(enable = "avx2")]
    unsafe fn activate_avx2(acc: &[i16; H], out: &mut [u8], base: usize, nnz: &mut [u16; NNZ_BUF], mut n: usize) -> usize {
        assert!(out.len() == HALF && HALF % 32 == 0);
        // SAFETY: HALF % 32 == 0, all loads/stores in bounds.
        unsafe {
            let p = acc.as_ptr() as *const __m256i;
            let mut sum = [_mm256_setzero_si256(); 4];
            for i in (0..HALF).step_by(32) {
                let q = p.add(i / 8); // lanes 2i..2i + 64
                let (a0, a1, b0, b1) = (_mm256_loadu_si256(q), _mm256_loadu_si256(q.add(1)), _mm256_loadu_si256(q.add(2)), _mm256_loadu_si256(q.add(3)));
                activate256!(false, 0, a0, a1, b0, b1, OutW::ZERO, out, i, sum);
            }
            n = list_chunks(out, base, nnz, n);
        }
        n
    }

    /// `scalar::update_pw` in one pass over lanes `i` and `i + H/2`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn update_pw<const DOT: bool>(
        out: &mut [i16; H],
        src: &[i16; H],
        adds: &[&[i16; H]],
        subs: &[&[i16; H]],
        w: &OutW,
        rel: &Extra,
        x: &mut [u8],
        base: usize,
        nnz: &mut [u16; NNZ_BUF],
        n: usize,
    ) -> (i64, usize) {
        update_pw_t::<DOT, [i16; H]>(out, src, adds, subs, w, rel, x, base, nnz, n)
    }

    /// `update_pw` for feature rows of type `T` (see `nnue::FtRow`).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn update_pw_t<const DOT: bool, T: FtRow>(
        out: &mut [i16; H],
        src: &[i16; H],
        adds: &[&T],
        subs: &[&T],
        w: &OutW,
        rel: &Extra,
        x: &mut [u8],
        base: usize,
        nnz: &mut [u16; NNZ_BUF],
        n: usize,
    ) -> (i64, usize) {
        if !avx2() {
            return scalar::update_pw_t::<DOT, T>(out, src, adds, subs, w, rel, x, base, nnz, n);
        }
        match if T::PAIR == 0 { pw512() } else { 0 } {
            // SAFETY: pw512() checked AVX-512F/BW (and VNNI for flavour 2).
            // (Paired rows are laid out for the 256-bit kernels.)
            1 | 2 if HALF % 64 == 0 => unsafe {
                macro_rules! go512 {
                    ($f:ident) => {
                        match (adds.len(), subs.len()) {
                            (1, 1) => return $f::<DOT, 1, 1, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
                            (1, 2) => return $f::<DOT, 1, 2, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
                            (2, 2) => return $f::<DOT, 2, 2, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
                            _ => {}
                        }
                    };
                }
                if pw512() == 2 && nnz_compress() {
                    go512!(update_pw512_vnni_c)
                } else if pw512() == 2 {
                    go512!(update_pw512_vnni)
                } else {
                    go512!(update_pw512)
                }
            },
            _ => {}
        }
        // SAFETY: AVX2 is available.
        unsafe {
            macro_rules! go {
                ($f:ident) => {
                    match (adds.len(), subs.len()) {
                        (1, 1) => $f::<DOT, 1, 1, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
                        (1, 2) => $f::<DOT, 1, 2, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
                        (2, 2) => $f::<DOT, 2, 2, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
                        _ => scalar::update_pw_t::<DOT, T>(out, src, adds, subs, w, rel, x, base, nnz, n),
                    }
                };
            }
            // The output sum's multiply-accumulate is one vpdpwssd with VNNI.
            match if DOT { vnni() } else { 0 } {
                1 => go!(update_pw_v1),
                2 => go!(update_pw_v2),
                _ => go!(update_pw_avx2),
            }
        }
    }

    /// `p`, with its origin hidden from the compiler. A loop that steps such a
    /// pointer addresses memory by it alone. LLVM would fold it into the
    /// loop's index register instead, and Intel cores split an arithmetic
    /// instruction with an indexed memory operand into two micro-ops.
    #[inline(always)]
    fn own_pointer<T>(mut p: *const T) -> *const T {
        // SAFETY: no instructions; `p` is unchanged.
        unsafe { std::arch::asm!("/* {0} */", inout(reg) p, options(pure, nomem, nostack, preserves_flags)) };
        p
    }

    macro_rules! update_pw_flavour {
        ($name:ident, $feat:literal, $v:literal) => {
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = $feat)]
            unsafe fn $name<const DOT: bool, const NA: usize, const NS: usize, T: FtRow>(
                out: &mut [i16; H],
                src: &[i16; H],
                adds: &[&T],
                subs: &[&T],
                w: &OutW,
                rel: &Extra,
                x: &mut [u8],
                base: usize,
                nnz: &mut [u16; NNZ_BUF],
                n: usize,
            ) -> (i64, usize) {
                // SAFETY: the features of flavour $v are enabled.
                unsafe { update_pw_body::<DOT, true, NA, NS, $v, T>(out.as_mut_ptr(), src, adds, subs, w, rel, x, base, nnz, n) }
            }
        };
    }
    update_pw_flavour!(update_pw_avx2, "avx2", 0);
    update_pw_flavour!(update_pw_v1, "avx2,avxvnni", 1);
    update_pw_flavour!(update_pw_v2, "avx2,avx512f,avx512vnni,avx512vl", 2);

    /// Whether `update_unstored` can run for rows of type `T`.
    #[inline(always)]
    pub(crate) fn has_unstored<T: FtRow>() -> bool {
        T::PAIR == 32 && avx2()
    }

    /// `update_pw_t::<false, T>` without storing the new accumulator: only
    /// the L1 input and the list of its nonzero chunks. `has_unstored::<T>()`
    /// must hold.
    #[inline(always)]
    pub(crate) fn update_unstored<T: FtRow>(src: &[i16; H], adds: &[&T], subs: &[&T], rel: &Extra, x: &mut [u8], base: usize, nnz: &mut [u16; NNZ_BUF], n: usize) -> usize {
        assert!(has_unstored::<T>());
        // SAFETY: AVX2 is available.
        unsafe {
            match (adds.len(), subs.len()) {
                (1, 1) => unstored::<1, 1, T>(src, adds, subs, rel, x, base, nnz, n),
                (1, 2) => unstored::<1, 2, T>(src, adds, subs, rel, x, base, nnz, n),
                (2, 2) => unstored::<2, 2, T>(src, adds, subs, rel, x, base, nnz, n),
                _ => unreachable!("a move changes two to four features"),
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn unstored<const NA: usize, const NS: usize, T: FtRow>(
        src: &[i16; H],
        adds: &[&T],
        subs: &[&T],
        rel: &Extra,
        x: &mut [u8],
        base: usize,
        nnz: &mut [u16; NNZ_BUF],
        n: usize,
    ) -> usize {
        // SAFETY: AVX2 is enabled; without STORE `out` is not used.
        unsafe { update_pw_body::<false, false, NA, NS, 0, T>(std::ptr::null_mut(), src, adds, subs, &OutW::ZERO, rel, x, base, nnz, n).1 }
    }

    /// Whether to spare multiplications and cache lines at the price of more
    /// bookkeeping: input chunks merged by four, finny entries and
    /// accumulators written only when they look needed, finny entries
    /// requested early. All of it plays the same. Time per node, 25 December
    /// 2026: -2.6 +-0.2% on a Broadwell server, but on Zen 5 +1.7 +-0.2% with
    /// the 256-bit kernels and +0.4 +-0.1% with the 512-bit ones. So: with the
    /// 256-bit kernels, on CPUs not made by AMD.
    /// `RUSTDUCK_FEWER_LINES=0` / `=1` overrides the CPU choice (tests).
    #[inline(always)]
    pub(crate) fn fewer_lines() -> bool {
        static HAVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAVE.get_or_init(|| {
            pw512() == 0
                && match crate::env_var("FEWER_LINES").ok().as_deref() {
                    Some("0") => false,
                    Some("1") => true,
                    _ => amd_family() == 0,
                }
        })
    }

    /// Which 512-bit fused update to use: 0 = none (the 256-bit kernels),
    /// 1 = AVX-512BW, 2 = AVX-512BW + VNNI. On only where 512-bit vectors
    /// are full width and measured faster: AMD Zen 5 and later (family
    /// >= 0x1A; Zen 4 splits them in two and measured -2.9%). Intel is
    /// left on the 256-bit kernels (+0.4% on Granite Rapids, and older
    /// AVX-512 Xeons lower the clock for 512-bit work).
    /// `RUSTDUCK_PW512=0` / `=1` overrides the CPU choice (A/B tests);
    /// `RUSTDUCK_NO_AVX512` turns it off with the other AVX-512 kernels.
    #[inline(always)]
    pub(crate) fn pw512() -> u8 {
        static HAVE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *HAVE.get_or_init(|| {
            if !crate::nnue::avx512::enabled() {
                return 0;
            }
            let on = match crate::env_var("PW512").ok().as_deref() {
                Some("0") => false,
                Some("1") => true,
                _ => amd_family() >= 0x1A,
            };
            if !on {
                0
            } else if is_x86_feature_detected!("avx512vnni") && crate::env_var("NO_VNNI").is_err() {
                2
            } else {
                1
            }
        })
    }

    /// The CPU family on AMD (0x19 = Zen 3/4, 0x1A = Zen 5), else 0.
    fn amd_family() -> u32 {
        // SAFETY: cpuid is available on every x86-64 CPU.
        let (v, f) = unsafe { (__cpuid(0), __cpuid(1)) };
        let amd = (v.ebx, v.edx, v.ecx) == (0x6874_7541, 0x6974_6e65, 0x444d_4163); // "AuthenticAMD"
        let base = (f.eax >> 8) & 0xF;
        let fam = if base == 0xF { base + ((f.eax >> 20) & 0xFF) } else { base };
        if amd {
            fam
        } else {
            0
        }
    }

    /// `sum += madd(a, b)` (exact i32 pair sums): AVX2, AVX-VNNI or AVX512-VNNI vpdpwssd.
    #[inline(always)]
    unsafe fn dpwssd<const V: u8>(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: the update_pw flavour of V enables its features.
        unsafe {
            match V {
                1 => dw1(acc, a, b),
                2 => dw2(acc, a, b),
                _ => _mm256_add_epi32(acc, _mm256_madd_epi16(a, b)),
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn dw1(mut acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: register-only instruction; AVX-VNNI is enabled.
        unsafe { std::arch::asm!("{{vex}} vpdpwssd {0}, {1}, {2}", inout(ymm_reg) acc, in(ymm_reg) a, in(ymm_reg) b, options(pure, nomem, nostack)) };
        acc
    }

    #[inline]
    #[target_feature(enable = "avx2,avx512f,avx512vnni,avx512vl")]
    unsafe fn dw2(mut acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: register-only instruction; AVX512-VNNI + VL are enabled.
        unsafe { std::arch::asm!("{{evex}} vpdpwssd {0}, {1}, {2}", inout(ymm_reg) acc, in(ymm_reg) a, in(ymm_reg) b, options(pure, nomem, nostack)) };
        acc
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn update_pw_body<const DOT: bool, const STORE: bool, const NA: usize, const NS: usize, const V: u8, T: FtRow>(
        out: *mut i16,
        src: &[i16; H],
        adds: &[&T],
        subs: &[&T],
        w: &OutW,
        rel: &Extra,
        x: &mut [u8],
        base: usize,
        nnz: &mut [u16; NNZ_BUF],
        mut n: usize,
    ) -> (i64, usize) {
        assert!(x.len() == HALF && HALF % 32 == 0 && adds.len() == NA && subs.len() == NS);
        // SAFETY: AVX2 per caller; offsets are < H - 16 (lanes) / HALF - 32
        // (bytes); with STORE `out` covers H i16s.
        unsafe {
            // Macros, not closures: this body is inlined into #[target_feature]
            // wrappers, but a closure here is compiled without AVX2, so in
            // builds without compile-time AVX2 (x86-64-v2, plain cargo build)
            // it and every intrinsic in it became out-of-line calls (~7x
            // slower NPS on a Zen 4 runner).
            macro_rules! ld {
                ($p:expr) => {
                    _mm256_loadu_si256($p as *const __m256i)
                };
            }
            macro_rules! row {
                ($r:expr) => {
                    (*$r as *const T as *const i16)
                };
            }
            // Store the new lanes (with STORE), and return them.
            macro_rules! store {
                ($v:expr, $o:expr) => {{
                    let v = $v;
                    if STORE {
                        _mm256_storeu_si256(out.add($o) as *mut __m256i, v);
                    }
                    v
                }};
            }
            // Lanes `o..o + 16` as the activation sees them: with the relations' part.
            macro_rules! plus {
                ($v:expr, $o:expr) => {{
                    let (v, o): (__m256i, usize) = ($v, $o);
                    if o < LANES { _mm256_add_epi16(v, ld!(rel.0.as_ptr().add(o))) } else { v }
                }};
            }
            macro_rules! delta {
                ($o:expr, $s:expr) => {{
                    let o: usize = $o;
                    let mut v = ld!($s);
                    if T::NARROW {
                        v = _mm256_add_epi16(v, super::super::ftp::x86::delta256(&adds[..NA], &subs[..NS], o));
                    } else {
                        for a in &adds[..NA] {
                            v = _mm256_add_epi16(v, ld!(row!(a).add(o)));
                        }
                        for s in &subs[..NS] {
                            v = _mm256_sub_epi16(v, ld!(row!(s).add(o)));
                        }
                    }
                    plus!(store!(v, o), o)
                }};
            }
            // Lanes o..o + 32, updated and stored.
            macro_rules! delta2 {
                ($o:expr, $s:expr) => {{
                    let o: usize = $o;
                    if T::PAIR == 32 {
                        let d = super::super::ftp::x86::pairs256(&adds[..NA], &subs[..NS], o);
                        let v0 = _mm256_add_epi16(ld!($s), d[0]);
                        let v1 = _mm256_add_epi16(ld!($s.add(16)), d[1]);
                        (plus!(store!(v0, o), o), plus!(store!(v1, o + 16), o + 16))
                    } else {
                        (delta!(o, $s), delta!(o + 16, $s.add(16)))
                    }
                }};
            }
            let mut sum = [_mm256_setzero_si256(); 4];
            let mut sp = own_pointer(src.as_ptr());
            macro_rules! step {
                ($i:expr) => {{
                    let i: usize = $i;
                    let (a0, a1) = delta2!(2 * i, sp);
                    let (b0, b1) = delta2!(2 * i + 32, sp.add(32));
                    sp = own_pointer(sp.add(64));
                    [a0, a1, b0, b1]
                }};
            }
            // The next lanes are updated before the last ones are activated: two
            // independent pieces of work side by side. One step after the other,
            // its chain of ~25 cycles filled the scheduler (60 entries on Haswell
            // and Broadwell) and little of the next step could start.
            let mut v = step!(0);
            for i in (32..HALF).step_by(32) {
                let u = step!(i);
                activate256!(DOT, V, v[0], v[1], v[2], v[3], w, x, i - 32, sum);
                v = u;
            }
            activate256!(DOT, V, v[0], v[1], v[2], v[3], w, x, HALF - 32, sum);
            n = list_chunks(x, base, nnz, n);
            let sum = [_mm256_add_epi32(sum[0], sum[2]), _mm256_add_epi32(sum[1], sum[3])];
            let total = if DOT {
                // i32 lanes -> i64 (each lane sums at most 2 * H / 16 products of <= 255^2 * 127).
                let s = _mm256_add_epi64(
                    _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum[0])),
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(sum[0])),
                );
                let t = _mm256_add_epi64(
                    _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum[1])),
                    _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(sum[1])),
                );
                let mut l = [0i64; 4];
                _mm256_storeu_si256(l.as_mut_ptr() as *mut __m256i, _mm256_add_epi64(s, t));
                l.iter().sum()
            } else {
                0
            };
            (total, n)
        }
    }

    /// `update_pw_body` with 512-bit vectors: the same integer operations
    /// lane for lane (wrapping i16 update, exact i32 products, the `mulhrs`
    /// pairwise rounding), 64 lanes and 16 chunks per step, stored in the
    /// same `slot` order, so the output, the nonzero-chunk list (same
    /// order) and the sum are identical to the 256-bit kernels.
    macro_rules! update_pw512_flavour {
        ($name:ident, $feat:literal, $vnni:literal, $compress:literal) => {
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = $feat)]
            unsafe fn $name<const DOT: bool, const NA: usize, const NS: usize, T: FtRow>(
                out: &mut [i16; H],
                src: &[i16; H],
                adds: &[&T],
                subs: &[&T],
                w: &OutW,
                rel: &Extra,
                x: &mut [u8],
                base: usize,
                nnz: &mut [u16; NNZ_BUF],
                mut n: usize,
            ) -> (i64, usize) {
                assert!(x.len() == HALF && HALF % 64 == 0 && adds.len() == NA && subs.len() == NS);
                // SAFETY: the flavour's features are enabled; offsets are
                // <= H - 32 (lanes) / HALF - 64 (bytes).
                unsafe {
                    let (lo, hi) = (_mm512_setzero_si512(), _mm512_set1_epi16(255));
                    let ld = |p: *const i16| _mm512_loadu_si512(p as *const __m512i);
                    let row = |r: &T| r as *const T as *const i16;
                    // The lanes `o..o + 32`, updated, stored and clamped to
                    // 0..=255; `second` lanes (a pair's `b`) from above only,
                    // unless the output sum needs them: `a >= 0`, so with
                    // `b < 0` the rounded product is <= 0 and `packus` below
                    // makes it 0 all the same.
                    let mut delta = |o: usize, second: bool| {
                        let mut v = ld(src.as_ptr().add(o));
                        if T::NARROW {
                            v = _mm512_add_epi16(v, super::super::ftp::x86::delta512(&adds[..NA], &subs[..NS], o));
                        } else {
                            for a in &adds[..NA] {
                                v = _mm512_add_epi16(v, ld(row(a).add(o)));
                            }
                            for s in &subs[..NS] {
                                v = _mm512_sub_epi16(v, ld(row(s).add(o)));
                            }
                        }

                        _mm512_storeu_si512(out.as_mut_ptr().add(o) as *mut __m512i, v);
                        if o < LANES {
                            v = _mm512_add_epi16(v, ld(rel.0.as_ptr().add(o)));
                        }
                        let top = _mm512_min_epi16(v, hi);
                        if second && !DOT { top } else { _mm512_max_epi16(top, lo) }
                    };
                    // packus interleaves its two sources per 128-bit lane (8
                    // bytes each): qwords x0.0 x1.0 x0.1 x1.1 ... This order
                    // gives x0's 32 bytes, then x1's, each in the 256-bit
                    // kernels' `slot` order (qwords 0, 2, 1, 3 of a source).
                    let order = _mm512_set_epi64(7, 3, 5, 1, 6, 2, 4, 0);
                    let mut sum = [_mm512_setzero_si512(); 4];
                    let mut bv = _mm_set1_epi16(base as i16);
                    // Chunk numbers of a 16-chunk step, for the compress path.
                    let mut bw = _mm256_add_epi16(
                        _mm256_set1_epi16(base as i16),
                        _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                    );
                    // The next lanes are updated before the last ones are
                    // activated, as in `update_pw_body`.
                    macro_rules! step {
                        ($i:expr) => {{
                            let o = 2 * $i;
                            [delta(o, false), delta(o + 32, true), delta(o + 64, false), delta(o + 96, true)]
                        }};
                    }
                    macro_rules! activate {
                        ($at:expr, $of:expr) => {{
                            let (i, [a0, b0, a1, b1]) = ($at, $of);
                                if DOT {
                                    // c in [0, 255], |w| <= 127: c * w fits i16, madd
                                    // sums two exact i32 products; each i32 lane sums
                                    // at most 2 * HALF / 64 products of <= 255^2 * 127.
                                    for (k, (c, o)) in [(a0, 2 * i), (a1, 2 * i + 64), (b0, 2 * i + 32), (b1, 2 * i + 96)].into_iter().enumerate() {
                                        let cw = _mm512_mullo_epi16(c, ld(w.w.as_ptr().add(o)));
                                        sum[k] = if $vnni {
                                            _mm512_dpwssd_epi32(sum[k], cw, c)
                                        } else {
                                            _mm512_add_epi32(sum[k], _mm512_madd_epi16(cw, c))
                                        };
                                    }
                                }
                                // mulhrs(a << 6, b) = (64ab + 2^14) >> 15 = (ab + 256) >> 9.
                                let x0 = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(a0), b0);
                                let x1 = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(a1), b1);
                                let v = _mm512_permutexvar_epi64(order, _mm512_packus_epi16(x0, x1));
                                _mm512_storeu_si512(x.as_mut_ptr().add(i) as *mut __m512i, v);
                                // Bit j: chunk j of these 16 is all zero.
                                if $compress {
                                    // The nonzero chunks' numbers, packed in order by
                                    // one VPCOMPRESSW (the same list push8z builds).
                                    let keep = _mm512_test_epi32_mask(v, v);
                                    debug_assert!(n + 16 <= NNZ_BUF);
                                    _mm256_storeu_si256(
                                        nnz.as_mut_ptr().add(n) as *mut __m256i,
                                        _mm256_maskz_compress_epi16(keep, bw),
                                    );
                                    n += keep.count_ones() as usize;
                                } else {
                                    let z = _mm512_cmpeq_epi32_mask(v, lo) as usize;
                                    n = push8z(nnz, n, bv, z & 0xFF);
                                    n = push8z(nnz, n, _mm_add_epi16(bv, _mm_set1_epi16(8)), z >> 8);
                                }
                        }};
                    }
                    let mut v = step!(0);
                    for i in (64..HALF).step_by(64) {
                        let u = step!(i);
                        activate!(i - 64, v);
                        // 16 chunks a step, in whichever form the flavour uses.
                        bv = _mm_add_epi16(bv, _mm_set1_epi16(16));
                        bw = _mm256_add_epi16(bw, _mm256_set1_epi16(16));
                        v = u;
                    }
                    activate!(HALF - 64, v);
                    let total = if DOT {
                        let wide = |v: __m512i| {
                            _mm512_add_epi64(
                                _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v)),
                                _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(v)),
                            )
                        };
                        let s = _mm512_add_epi64(
                            _mm512_add_epi64(wide(sum[0]), wide(sum[1])),
                            _mm512_add_epi64(wide(sum[2]), wide(sum[3])),
                        );
                        _mm512_reduce_add_epi64(s)
                    } else {
                        0
                    };
                    (total, n)
                }
            }
        };
    }

    update_pw512_flavour!(update_pw512, "avx2,avx512f,avx512bw", false, false);
    update_pw512_flavour!(update_pw512_vnni, "avx2,avx512f,avx512bw,avx512vnni", true, false);
    update_pw512_flavour!(update_pw512_vnni_c, "avx2,avx512f,avx512bw,avx512vnni,avx512vbmi2,avx512vl", true, true);

    /// A finny-table refresh in one pass over the lanes:
    /// `acc += Σ adds - Σ subs` in place, the result also to `out`, and with
    /// `ACT` the head's pairwise input, nonzero-chunk list and (`DOT`)
    /// output sum of the result, exactly as `update_pw_t` would give them.
    /// Any number of rows; `T` must be an 8-bit row (`[i8; H]`, `I8x4` or, for
    /// the 256-bit kernel, `I8x4Pair<32>`).
    /// `None` (and nothing done) for other rows and CPUs without AVX2.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn refresh_pw_t<const DOT: bool, const ACT: bool, T: FtRow>(
        acc: &mut [i16; H],
        out: &mut [i16; H],
        to: Dest,
        adds: &[&T],
        subs: &[&T],
        w: &OutW,
        rel: &Extra,
        x: &mut [u8],
        base: usize,
        nnz: &mut [u16; NNZ_BUF],
        n: usize,
    ) -> Option<(i64, usize)> {
        if !(T::NARROW && !T::LO2 && HALF % 64 == 0 && avx2()) {
            return None;
        }
        assert!(!ACT || x.len() == HALF);
        // SAFETY: AVX2 is available; pw512() == 2 with nnz_compress()
        // implies the features of the 512-bit kernel. (Paired rows are laid
        // out for the 256-bit one.)
        Some(unsafe {
            if T::PAIR == 0 && pw512() == 2 && nnz_compress() {
                refresh_pw512::<DOT, ACT, T>(acc, out, to, adds, subs, w, rel, x, base, nnz, n)
            } else {
                refresh_pw256::<DOT, ACT, T>(acc, out, to, adds, subs, w, rel, x, base, nnz, n)
            }
        })
    }

    /// Every refresh kernel this CPU can run, by name (tests).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn refresh_pw_all<const DOT: bool, const ACT: bool, T: FtRow>(
        acc: &[i16; H],
        adds: &[&T],
        subs: &[&T],
        w: &OutW,
        rel: &Extra,
        base: usize,
        n: usize,
    ) -> Vec<(&'static str, Box<[i16; H]>, Box<[i16; H]>, Vec<u8>, i64, Vec<u16>)> {
        assert!(T::NARROW && !T::LO2);
        let have512 = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512vbmi2") && is_x86_feature_detected!("avx512vl");
        let mut res = Vec::new();
        for (name, on) in [("avx2", is_x86_feature_detected!("avx2")), ("avx512", have512 && T::PAIR == 0)] {
            if !on {
                continue;
            }
            for to in [Dest::Both, Dest::Entry, Dest::Ply] {
                let (mut a, mut o) = (Box::new(*acc), Box::new([0i16; H]));
                let (mut x, mut nnz) = (vec![0u8; if ACT { HALF } else { 0 }], [0u16; NNZ_BUF]);
                // SAFETY: the kernel's CPU features were checked above.
                let (sum, m) = unsafe {
                    if name == "avx2" {
                        refresh_pw256::<DOT, ACT, T>(&mut a, &mut o, to, adds, subs, w, rel, &mut x, base, &mut nnz, n)
                    } else {
                        refresh_pw512::<DOT, ACT, T>(&mut a, &mut o, to, adds, subs, w, rel, &mut x, base, &mut nnz, n)
                    }
                };
                match to {
                    Dest::Both => {}
                    Dest::Entry => {
                        assert!(*o == [0; H], "{name}: out changed");
                        o = a.clone();
                    }
                    Dest::Ply => {
                        assert!(*a == *acc, "{name}: acc changed");
                        a = o.clone();
                    }
                }
                res.push((name, a, o, x, sum, nnz[n..m].to_vec()));
            }
        }
        res
    }

    /// `refresh_pw_t` with 256-bit vectors, 128 lanes per walk over the rows.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    unsafe fn refresh_pw256<const DOT: bool, const ACT: bool, T: FtRow>(
        acc: &mut [i16; H],
        out: &mut [i16; H],
        to: Dest,
        adds: &[&T],
        subs: &[&T],
        w: &OutW,
        rel: &Extra,
        x: &mut [u8],
        base: usize,
        nnz: &mut [u16; NNZ_BUF],
        mut n: usize,
    ) -> (i64, usize) {
        // SAFETY: AVX2 is enabled; lane offsets are <= H - 16, a row holds
        // H bytes, and x (when ACT) holds HALF bytes.
        unsafe {
            let lo = _mm256_setzero_si256();
            let (acc, out) = (acc.as_mut_ptr(), out.as_mut_ptr());
            // For one destination the same lines are stored to twice: no
            // second copy of the loop, and that costs next to nothing.
            let (kept, out) = match to {
                Dest::Both => (acc, out),
                Dest::Entry => (acc, acc),
                Dest::Ply => (out, out),
            };
            let mut sum = [lo; 4];
            macro_rules! wide {
                ($r:expr, $o:expr) => {
                    _mm256_cvtepi8_epi16(_mm_loadu_si128((*$r as *const T as *const u8).add($o) as *const __m128i))
                };
            }
            const LOOK_AHEAD: usize = 256;
            // Paired rows (`I8x4Pair`): one list of (added, subtracted) rows, the
            // shorter side filled up with the zero row, so each walk is one loop.
            let mut pairs = [std::mem::MaybeUninit::<[*const u8; 2]>::uninit(); 64];
            let m = if T::PAIR != 0 { adds.len().max(subs.len()) } else { 0 };
            assert!(m <= pairs.len());
            for (k, p) in pairs[..m].iter_mut().enumerate() {
                let row = |r: &[&T]| r.get(k).map_or_else(|| T::zero_row() as *const T, |&r| r as *const T) as *const u8;
                for &r in p.write([row(adds), row(subs)]).iter() {
                    // The lines the look-ahead below is too late for.
                    for o in (0..LOOK_AHEAD).step_by(64) {
                        _mm_prefetch::<_MM_HINT_T0>(r.wrapping_add(o) as *const i8);
                    }
                }
            }
            let pairs = std::slice::from_raw_parts(pairs.as_ptr().cast::<[*const u8; 2]>(), m);
            let by4 = _mm256_set1_epi16(i16::from_le_bytes([4, -4i8 as u8]));
            // The `$q`-th 32 bytes of a pair of rows, as `ftp::x86::pairs256`.
            // Written out for each `$q`: as a loop it was unrolled in some
            // builds and kept the sums in memory in others.
            macro_rules! pair {
                ($d:ident, $a:ident, $s:ident, $($q:literal)*) => {$(
                    let a = _mm256_load_si256($a.add(32 * $q) as *const __m256i);
                    let s = _mm256_load_si256($s.add(32 * $q) as *const __m256i);
                    $d[2 * $q] = _mm256_add_epi16($d[2 * $q], _mm256_maddubs_epi16(_mm256_unpacklo_epi8(a, s), by4));
                    $d[2 * $q + 1] = _mm256_add_epi16($d[2 * $q + 1], _mm256_maddubs_epi16(_mm256_unpackhi_epi8(a, s), by4));
                )*};
            }
            // 128 lanes (64 pairs) per walk over the rows: as many sums as fit
            // the registers, so the row loops run as few times as possible.
            for i in (0..HALF).step_by(64) {
                let mut d = [lo; 8];
                if T::PAIR != 0 {
                    for &[a, s] in pairs {
                        // Ask for each row's lines two steps ahead: with a dozen
                        // rows at once the hardware prefetcher keeps up on Zen 5
                        // but not on Intel servers. Not past the row's end:
                        // that would fetch lines of a row nobody asked for.
                        if 2 * i + LOOK_AHEAD < H {
                            for r in [a, s] {
                                _mm_prefetch::<_MM_HINT_T0>(r.wrapping_add(2 * i + LOOK_AHEAD) as *const i8);
                                _mm_prefetch::<_MM_HINT_T0>(r.wrapping_add(2 * i + LOOK_AHEAD + 64) as *const i8);
                            }
                        }
                        let (a, s) = (a.add(2 * i), s.add(2 * i));
                        pair!(d, a, s, 0 1 2 3);
                    }
                } else {
                    for r in adds {
                        for (k, d) in d.iter_mut().enumerate() {
                            *d = _mm256_add_epi16(*d, wide!(r, 2 * i + 16 * k));
                        }
                    }
                    for r in subs {
                        for (k, d) in d.iter_mut().enumerate() {
                            *d = _mm256_sub_epi16(*d, wide!(r, 2 * i + 16 * k));
                        }
                    }
                }
                for j in 0..2 {
                    let v: [__m256i; 4] = {
                        let mut v = [lo; 4];
                        for (k, v) in v.iter_mut().enumerate() {
                            let (o, mut x) = (2 * i + 64 * j + 16 * k, d[4 * j + k]);
                            if T::SHL2 {
                                x = _mm256_slli_epi16::<2>(x);
                            }
                            *v = _mm256_add_epi16(x, _mm256_loadu_si256(acc.add(o) as *const __m256i));
                            _mm256_storeu_si256(kept.add(o) as *mut __m256i, *v);
                            _mm256_storeu_si256(out.add(o) as *mut __m256i, *v);
                            if ACT && o < LANES {
                                *v = _mm256_add_epi16(*v, _mm256_loadu_si256(rel.0.as_ptr().add(o) as *const __m256i));
                            }
                        }
                        v
                    };
                    if ACT {
                        activate256!(DOT, 0, v[0], v[1], v[2], v[3], w, x, i + 32 * j, sum);
                    }
                }
            }
            if ACT {
                n = list_chunks(x, base, nnz, n);
            }
            let mut total = 0i64;
            if ACT && DOT {
                // Each i32 lane sums at most 4 * HALF / 32 products of <= 255^2 * 127.
                for s in sum {
                    let mut l = [0i32; 8];
                    _mm256_storeu_si256(l.as_mut_ptr() as *mut __m256i, s);
                    total += l.iter().map(|&v| v as i64).sum::<i64>();
                }
            }
            (total, n)
        }
    }

    /// `refresh_pw_t` with 512-bit vectors (the CPUs of `update_pw512_vnni_c`,
    /// whose activation steps it repeats).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni,avx512vbmi2,avx512vl")]
    unsafe fn refresh_pw512<const DOT: bool, const ACT: bool, T: FtRow>(
        acc: &mut [i16; H],
        out: &mut [i16; H],
        to: Dest,
        adds: &[&T],
        subs: &[&T],
        w: &OutW,
        rel: &Extra,
        x: &mut [u8],
        base: usize,
        nnz: &mut [u16; NNZ_BUF],
        mut n: usize,
    ) -> (i64, usize) {
        // SAFETY: the features are enabled; lane offsets are <= H - 32, a
        // row holds H bytes, and x (when ACT) holds HALF bytes.
        unsafe {
            let (lo, hi) = (_mm512_setzero_si512(), _mm512_set1_epi16(255));
            let (acc, out) = (acc.as_mut_ptr(), out.as_mut_ptr());
            let (kept, out) = match to {
                Dest::Both => (acc, out),
                Dest::Entry => (acc, acc),
                Dest::Ply => (out, out),
            };
            let order = _mm512_set_epi64(7, 3, 5, 1, 6, 2, 4, 0);
            let mut sum = [lo; 4];
            let mut bw = _mm256_add_epi16(
                _mm256_set1_epi16(base as i16),
                _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
            );
            macro_rules! wide {
                ($r:expr, $o:expr) => {
                    _mm512_cvtepi8_epi16(_mm256_loadu_si256((*$r as *const T as *const u8).add($o) as *const __m256i))
                };
            }
            // Every row of a list: loops of a few rounds, 12 times each, which
            // the compiler would unroll behind a branch on their length.
            macro_rules! each {
                ($rows:expr, $r:ident, $body:block) => {
                    let (mut p, end) = ($rows.as_ptr(), $rows.as_ptr().add($rows.len()));
                    while p != end {
                        let $r = &*p;
                        $body
                        p = own_pointer(p.add(1));
                    }
                };
            }
            for i in (0..HALF).step_by(64) {
                let o = [2 * i, 2 * i + 64, 2 * i + 32, 2 * i + 96]; // `lane` order
                let mut d = [lo; 4];
                each!(adds, r, {
                    d[0] = _mm512_add_epi16(d[0], wide!(r, o[0]));
                    d[1] = _mm512_add_epi16(d[1], wide!(r, o[1]));
                    d[2] = _mm512_add_epi16(d[2], wide!(r, o[2]));
                    d[3] = _mm512_add_epi16(d[3], wide!(r, o[3]));
                });
                each!(subs, r, {
                    d[0] = _mm512_sub_epi16(d[0], wide!(r, o[0]));
                    d[1] = _mm512_sub_epi16(d[1], wide!(r, o[1]));
                    d[2] = _mm512_sub_epi16(d[2], wide!(r, o[2]));
                    d[3] = _mm512_sub_epi16(d[3], wide!(r, o[3]));
                });
                for k in 0..4 {
                    if T::SHL2 {
                        d[k] = _mm512_slli_epi16::<2>(d[k]);
                    }
                    let mut v = _mm512_add_epi16(d[k], _mm512_loadu_si512(acc.add(o[k]) as *const __m512i));
                    _mm512_storeu_si512(kept.add(o[k]) as *mut __m512i, v);
                    _mm512_storeu_si512(out.add(o[k]) as *mut __m512i, v);
                    if ACT {
                        if o[k] < LANES {
                            v = _mm512_add_epi16(v, _mm512_loadu_si512(rel.0.as_ptr().add(o[k]) as *const __m512i));
                        }
                        // As in `update_pw512`: no lower clamp for the second lanes.
                        d[k] = _mm512_min_epi16(v, hi);
                        if DOT || k < 2 {
                            d[k] = _mm512_max_epi16(d[k], lo);
                        }
                        if DOT {
                            let cw = _mm512_mullo_epi16(d[k], _mm512_loadu_si512(w.w.as_ptr().add(o[k]) as *const __m512i));
                            sum[k] = _mm512_dpwssd_epi32(sum[k], cw, d[k]);
                        }
                    }
                }
                if ACT {
                    let x0 = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(d[0]), d[2]);
                    let x1 = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(d[1]), d[3]);
                    let v = _mm512_permutexvar_epi64(order, _mm512_packus_epi16(x0, x1));
                    _mm512_storeu_si512(x.as_mut_ptr().add(i) as *mut __m512i, v);
                    let keep = _mm512_test_epi32_mask(v, v);
                    debug_assert!(n + 16 <= NNZ_BUF);
                    _mm256_storeu_si256(nnz.as_mut_ptr().add(n) as *mut __m256i, _mm256_maskz_compress_epi16(keep, bw));
                    n += keep.count_ones() as usize;
                    bw = _mm256_add_epi16(bw, _mm256_set1_epi16(16));
                }
            }
            let mut total = 0i64;
            if ACT && DOT {
                for s in sum {
                    total += _mm512_reduce_add_epi64(_mm512_add_epi64(
                        _mm512_cvtepi32_epi64(_mm512_castsi512_si256(s)),
                        _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(s)),
                    ));
                }
            }
            (total, n)
        }
    }

    /// AVX-512 VBMI2 (+VL) for the compressed nonzero-chunk list; every CPU
    /// that takes the 512-bit fused update (Zen 5) has it.
    /// `RUSTDUCK_NO_NNZ_COMPRESS` keeps the table path (A/B tests).
    #[inline(always)]
    fn nnz_compress() -> bool {
        static HAVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAVE.get_or_init(|| {
            is_x86_feature_detected!("avx512vbmi2")
                && is_x86_feature_detected!("avx512vl")
                && crate::env_var("NO_NNZ_COMPRESS").is_err()
        })
    }

    /// For an 8-bit mask of ZERO chunks, the positions (0..8) of the
    /// nonzero ones packed first (as u8, so one `pmovzxbw` loads them), and
    /// how many there are. Indexing by the zero mask saves the inversion.
    static ZLUT8: [[u8; 8]; 256] = {
        let mut t = [[0u8; 8]; 256];
        let mut m = 0;
        while m < 256 {
            let (mut j, mut n) = (0, 0);
            while j < 8 {
                if m >> j & 1 == 0 {
                    t[m][n] = j as u8;
                    n += 1;
                }
                j += 1;
            }
            m += 1;
        }
        t
    };

    /// The zero-chunk mask of 32 input bytes (bit j: chunk j all zero).
    #[inline(always)]
    unsafe fn zero_mask(v: __m256i) -> usize {
        // SAFETY: register-only AVX2; callers enable it.
        unsafe { _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, _mm256_setzero_si256()))) as usize }
    }

    /// `push8` for a zero mask (< 256), with the 8 chunk numbers of this
    /// group already broadcast in `base` (kept in a register by the caller,
    /// instead of rebuilding it from a scalar every group).
    #[inline(always)]
    unsafe fn push8z(nnz: &mut [u16; NNZ_BUF], n: usize, base: __m128i, zmask: usize) -> usize {
        debug_assert!(zmask < 256 && n + 8 <= NNZ_BUF);
        // SAFETY: zmask < 256 (an 8-lane movemask); n <= CHUNKS - 8 before
        // the last group, so the 16-byte store stays inside NNZ_BUF.
        unsafe {
            let idx = _mm_cvtepu8_epi16(_mm_loadl_epi64(ZLUT8.get_unchecked(zmask).as_ptr() as *const __m128i));
            _mm_storeu_si128(nnz.as_mut_ptr().add(n) as *mut __m128i, _mm_add_epi16(idx, base));
            // popcnt (x86-64-v2+) instead of a table load: fewer load-port uops.
            n + 8 - (zmask as u32).count_ones() as usize
        }
    }

    /// Append the nonzero chunks of the `HALF` input bytes `x` (`x.len()` is
    /// checked), numbered from `base`, to `nnz[n..]`; returns the new count.
    /// In a loop of its own: inside the update it made every step wait for
    /// the mask at the end of its longest dependency chain.
    ///
    /// # Safety
    /// AVX2; `nnz[n..]` has room for the chunks of `x` and 8 more.
    #[inline(always)]
    unsafe fn list_chunks(x: &[u8], base: usize, nnz: &mut [u16; NNZ_BUF], mut n: usize) -> usize {
        assert!(x.len() == HALF);
        // SAFETY: loads of 32 bytes at i <= HALF - 32; `push8z` per the caller.
        unsafe {
            let mut bv = _mm_set1_epi16(base as i16);
            for i in (0..HALF).step_by(32) {
                n = push8z(nnz, n, bv, zero_mask(_mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i)));
                bv = _mm_add_epi16(bv, _mm_set1_epi16(8));
            }
        }
        n
    }

    /// `acc += Σ_j x[4l+j] * w[4l+j]` per i32 lane (x u8 <= 127, w i8):
    /// AVX2 (pair sums <= 2 * 127 * 127 < 2^15, so maddubs never saturates),
    /// AVX-VNNI, or AVX512-VNNI + VL. All exact.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dp0(acc: __m256i, x: __m256i, w: __m256i) -> __m256i {
        _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), _mm256_set1_epi16(1)))
    }

    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn dp1(mut acc: __m256i, x: __m256i, w: __m256i) -> __m256i {
        // SAFETY: register-only instruction; AVX-VNNI is enabled.
        unsafe { std::arch::asm!("{{vex}} vpdpbusd {0}, {1}, {2}", inout(ymm_reg) acc, in(ymm_reg) x, in(ymm_reg) w, options(pure, nomem, nostack)) };
        acc
    }

    #[inline]
    #[target_feature(enable = "avx2,avx512f,avx512vnni,avx512vl")]
    unsafe fn dp2(mut acc: __m256i, x: __m256i, w: __m256i) -> __m256i {
        // SAFETY: register-only instruction; AVX512-VNNI + VL are enabled.
        unsafe { std::arch::asm!("{{evex}} vpdpbusd {0}, {1}, {2}", inout(ymm_reg) acc, in(ymm_reg) x, in(ymm_reg) w, options(pure, nomem, nostack)) };
        acc
    }

    #[inline(always)]
    unsafe fn dpbusd<const V: u8>(acc: __m256i, x: __m256i, w: __m256i) -> __m256i {
        // SAFETY: the l1_v* wrapper of flavour V enables its features.
        unsafe {
            match V {
                1 => dp1(acc, x, w),
                2 => dp2(acc, x, w),
                _ => dp0(acc, x, w),
            }
        }
    }

    #[allow(dead_code)] // tests (the engine uses l1_rest)
    #[target_feature(enable = "avx2")]
    unsafe fn l1_v0(w: &W1, x: &Input, nnz: &[u16]) -> [i32; H1] {
        // SAFETY: AVX2 is enabled.
        unsafe { store_z1(l1_avx2::<0, 2>(w, x, nnz)) }
    }

    #[allow(dead_code)] // tests (the engine uses l1_rest)
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn l1_v1(w: &W1, x: &Input, nnz: &[u16]) -> [i32; H1] {
        // SAFETY: AVX-VNNI is enabled.
        unsafe { store_z1(l1_avx2::<1, { in_flight(1) }>(w, x, nnz)) }
    }

    #[allow(dead_code)] // tests (the engine uses l1_rest)
    #[target_feature(enable = "avx2,avx512f,avx512vnni,avx512vl")]
    unsafe fn l1_v2(w: &W1, x: &Input, nnz: &[u16]) -> [i32; H1] {
        // SAFETY: AVX512-VNNI + VL are enabled.
        unsafe { store_z1(l1_avx2::<2, { in_flight(2) }>(w, x, nnz)) }
    }

    #[allow(dead_code)] // tests (the engine uses l1_rest)
    #[inline(always)]
    unsafe fn store_z1(z: [__m256i; NV]) -> [i32; H1] {
        let mut out = [0i32; H1];
        // SAFETY: NV in-bounds unaligned stores; callers enable AVX2.
        unsafe {
            for (q, &v) in z.iter().enumerate() {
                _mm256_storeu_si256(out.as_mut_ptr().add(8 * q) as *mut __m256i, v);
            }
        }
        out
    }

    /// Chunks in flight in `l1_avx2::<V>`: `vpdpbusd` adds into its sum with a
    /// latency of 4-5 cycles and two can start per cycle, so 8 sums keep both
    /// units busy. Without VNNI the last step is a plain addition (1 cycle).
    const fn in_flight(v: u8) -> usize {
        if v != 0 && NV == 2 {
            4
        } else {
            2
        }
    }

    /// z1 of neurons 8q..8q + 8 in vector q. `F` = `in_flight(V)`.
    #[inline(always)]
    unsafe fn l1_avx2<const V: u8, const F: usize>(w: &W1, x: &Input, nnz: &[u16]) -> [__m256i; NV] {
        const { assert!(F == in_flight(V)) };
        debug_assert!(nnz.len() % F == 0);
        // SAFETY: the list comes from `padded`: its length is a multiple of F
        // and every index is <= CHUNKS, the padding chunk of `x` and `w`, so
        // all loads are in bounds.
        // A chunk's 4 input bytes repeat in every i32 lane; its H1 * 4
        // weight bytes are neurons 0..8 (first vector), 8..16 (second), ...
        // Chunk k of a step adds to the sums a[k].
        unsafe {
            let mut a = [[_mm256_setzero_si256(); NV]; F];
            let xp = x as *const Input as *const i32;
            let wp = w.as_ptr() as *const __m256i;
            // Pointers, not an index: that was compiled to four instructions
            // of loop control per step.
            let (mut p, end) = (nnz.as_ptr(), nnz.as_ptr().add(nnz.len()));
            while p != end {
                for (k, a) in a.iter_mut().enumerate() {
                    let c = *p.add(k) as usize;
                    let xv = _mm256_set1_epi32(xp.add(c).read_unaligned());
                    let w = own_pointer(wp.add(NV * c));
                    for (q, a) in a.iter_mut().enumerate() {
                        *a = dpbusd::<V>(*a, xv, _mm256_load_si256(w.add(q)));
                    }
                }
                p = p.add(F);
            }
            let mut z = a[0];
            for a in &a[1..] {
                for (z, &a) in z.iter_mut().zip(a) {
                    *z = _mm256_add_epi32(*z, a);
                }
            }
            z
        }
    }

    /// `l1_avx2::<0>` with the i16 products of `K` chunks (2 or 4) added
    /// before the widening multiply: `K + 1` multiplies instead of `2 * K`,
    /// all on one port of Intel cores before Skylake. Exact by the invariant
    /// of `Merged`.
    #[inline(always)]
    unsafe fn l1_avx2_merged<const K: usize>(w: &W1, m: &Merged, x: &Input, nnz: &[u16]) -> [__m256i; NV] {
        debug_assert!(nnz.len() % K == 0 && m.k == K);
        // SAFETY: the list comes from `padded::<K>`: its length is a multiple
        // of K and every index is <= CHUNKS, the padding chunk of `x` and `w`
        // (a fix's is < CHUNKS by `Merged::split`), so all loads are in bounds;
        // callers enable AVX2. The chunks of `nnz` are all different (the
        // padding one adds zero).
        unsafe {
            let ones = _mm256_set1_epi16(1);
            let mut a = [_mm256_setzero_si256(); NV];
            let xp = x as *const Input as *const i32;
            let wp = w.as_ptr() as *const __m256i;
            // Pointers, not an index: that was compiled to four instructions
            // of loop control per step.
            let (mut p, end) = (nnz.as_ptr(), nnz.as_ptr().add(nnz.len()));
            while p != end {
                let mut s = [_mm256_setzero_si256(); NV];
                for k in 0..K {
                    let c = *p.add(k) as usize;
                    let xv = _mm256_set1_epi32(xp.add(c).read_unaligned());
                    let w = own_pointer(wp.add(NV * c));
                    for (q, s) in s.iter_mut().enumerate() {
                        let y = _mm256_maddubs_epi16(xv, _mm256_load_si256(w.add(q)));
                        *s = if k == 0 { y } else { _mm256_add_epi16(*s, y) };
                    }
                }
                for (a, s) in a.iter_mut().zip(s) {
                    *a = _mm256_add_epi32(*a, _mm256_madd_epi16(s, ones));
                }
                p = p.add(K);
            }
            for (a, fix) in a.iter_mut().zip(&m.fix) {
                for f in fix {
                    let xv = _mm256_set1_epi32(xp.add(f.c).read_unaligned());
                    *a = dp0(*a, xv, _mm256_load_si256(f.w.as_ptr() as *const __m256i));
                }
            }
            a
        }
    }

    /// The merging kernel on W1 split for 4 and for 2 chunks (tests).
    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    unsafe fn l1_merged(w: &W1, m: &Merged, x: &Input, nnz: &mut [u16; NNZ_BUF], n: usize) -> [i32; H1] {
        // SAFETY: AVX2 is enabled.
        unsafe {
            store_z1(match m.k {
                4 => l1_avx2_merged::<4>(w, m, x, padded::<4>(nnz, n)),
                _ => l1_avx2_merged::<2>(w, m, x, padded::<2>(nnz, n)),
            })
        }
    }

    /// Every fused-update flavour this machine can run, as
    /// (out, x, sum, nonzero list) (tests).
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn update_pw_all<const DOT: bool>(
        src: &[i16; H],
        adds: &[&[i16; H]],
        subs: &[&[i16; H]],
        w: &OutW,
        rel: &Extra,
        base: usize,
        n0: usize,
    ) -> Vec<(&'static str, Vec<i16>, Vec<u8>, i64, Vec<u16>)> {
        macro_rules! pick {
            ($f:ident) => {
                match (adds.len(), subs.len()) {
                    (1, 1) => $f::<DOT, 1, 1, [i16; H]> as K2,
                    (1, 2) => $f::<DOT, 1, 2, [i16; H]> as K2,
                    _ => $f::<DOT, 2, 2, [i16; H]> as K2,
                }
            };
        }
        type K2 = unsafe fn(&mut [i16; H], &[i16; H], &[&[i16; H]], &[&[i16; H]], &OutW, &Extra, &mut [u8], usize, &mut [u16; NNZ_BUF], usize) -> (i64, usize);
        let mut ks: Vec<(&'static str, K2)> = Vec::new();
        if avx2() {
            ks.push(("avx2", pick!(update_pw_avx2)));
        }
        if is_x86_feature_detected!("avxvnni") {
            ks.push(("avxvnni", pick!(update_pw_v1)));
        }
        let f = |s: &str| is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && (s != "vnni" || is_x86_feature_detected!("avx512vnni"));
        if f("vnni") && is_x86_feature_detected!("avx512vl") {
            ks.push(("avx512vnni-256", pick!(update_pw_v2)));
        }
        if f("") {
            ks.push(("avx512bw-512", pick!(update_pw512)));
        }
        if f("vnni") {
            ks.push(("avx512vnni-512", pick!(update_pw512_vnni)));
        }
        ks.into_iter()
            .map(|(name, k)| {
                let mut o = [0i16; H];
                let mut x = [0u8; HALF];
                let mut nz = [0u16; NNZ_BUF];
                // SAFETY: each kernel's features were detected above.
                let (sum, n) = unsafe { k(&mut o, src, adds, subs, w, rel, &mut x, base, &mut nz, n0) };
                (name, o.to_vec(), x.to_vec(), sum, nz[n0..n].to_vec())
            })
            .collect()
    }

    /// The L1 kernel flavours on this machine (tests).
    #[cfg(test)]
    pub(super) fn l1_all(net: &HeadNet, b: usize, splits: &[(Box<W1Bucket>, Merged)], x: &Input, nnz: &[u16]) -> Vec<[i32; H1]> {
        let w = &net.w1[b].0;
        let mut v = vec![scalar::l1(net, b, x, nnz)];
        let mut list = [0; NNZ_BUF];
        list[..nnz.len()].copy_from_slice(nnz);
        if avx2() {
            for (w, m) in splits {
                // SAFETY: as in `l1`.
                v.push(unsafe { l1_merged(&w.0, m, x, &mut list, nnz.len()) });
            }
        }
        let nnz = padded::<8>(&mut list, nnz.len());
        if avx2() {
            // SAFETY: as in `l1`.
            unsafe {
                v.push(l1_v0(w, x, nnz));
                if is_x86_feature_detected!("avxvnni") {
                    v.push(l1_v1(w, x, nnz));
                }
                if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") {
                    v.push(l1_v2(w, x, nnz));
                }
                if crate::nnue::avx512::supported() && is_x86_feature_detected!("avx512vnni") {
                    v.push(l1_v3(w, x, nnz));
                }
            }
        }
        v
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) mod kernels {
    pub(crate) use super::scalar::{activate, l1, update_pw, update_pw_t};
}

/// This thread's head scratch (the fused update writes the L1 input there).
#[inline(always)]
pub(crate) fn with_scratch<R>(f: impl FnOnce(&mut Scratch) -> R) -> R {
    SCRATCH.with(|s| {
        // SAFETY: the only live borrow of this thread's scratch (`forward`
        // and `with_scratch` do not nest).
        f(unsafe { &mut *s.get() })
    })
}

#[cfg(test)]
#[test]
fn scratch_is_aligned_on_every_thread() {
    let check = || with_scratch(|s| assert_eq!(&s.x as *const Input as usize % 64, 0));
    check();
    std::thread::spawn(check).join().unwrap();
}

#[cfg(test)]
/// Head words drawn like trained nets, at HEAD_Q (W1 on the 1/64 grid).
pub(crate) fn random_words(seed: u64) -> Vec<i16> {
    let mut s = seed | 1;
    let mut r = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut u = move |range: f64| -> f64 { ((r() % 20001) as f64 / 10000.0 - 1.0) * range };
    let mut v = Vec::with_capacity(HEAD_WORDS);
    for _ in 0..BUCKETS {
        (0..H1 * N_IN).for_each(|_| v.push(((u(0.5) * 64.0).round() * 128.0) as i16));
        (0..H1).for_each(|_| v.push((u(0.3) * 8192.0).round() as i16));
        (0..H2 * H1).for_each(|_| v.push((u(0.5) * 8192.0).round() as i16));
        (0..H2).for_each(|_| v.push((u(0.3) * 8192.0).round() as i16));
        (0..H2).for_each(|_| v.push((u(0.5) * 8192.0).round() as i16));
        v.push((u(0.1) * 8192.0).round() as i16);
    }
    v
}
